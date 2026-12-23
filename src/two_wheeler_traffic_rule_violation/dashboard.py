from __future__ import annotations

import json
import csv
import io
import math
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from dotenv import load_dotenv
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import UUID, uuid4


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "Violations" / "runs"
ASSET = Path(__file__).with_name("dashboard.html")
LOCK = threading.RLock()
PROCESSES: dict[str, subprocess.Popen] = {}
FAILED_JOBS: dict[str, dict] = {}


def identifier(value: str) -> str:
    parsed = UUID(value)
    if parsed.hex != value:
        raise ValueError("Invalid identifier")
    return value


def video_files() -> list[str]:
    files = [ROOT / "input.mp4"]
    directory = ROOT / "videos"
    if directory.is_dir():
        files.extend(sorted(directory.glob("*.mp4")))
    return [path.relative_to(ROOT).as_posix() for path in files if path.is_file()]


def video_path(value: str) -> Path:
    if value not in video_files():
        raise ValueError("Select an available video")
    path = (ROOT / value).resolve()
    allowed = path == (ROOT / "input.mp4").resolve() or path.parent == (ROOT / "videos").resolve()
    if not allowed or not path.is_file():
        raise ValueError("Video is unavailable")
    return path


def processing_settings() -> dict:
    load_dotenv()
    try:
        mode = int(os.environ.get("TRAFFIC_PROCESSING_MODE", "0"))
    except ValueError as error:
        raise RuntimeError("Invalid TRAFFIC_PROCESSING_MODE; use 0, 1, or 2") from error
    if mode == 0:
        try:
            interval = float(os.environ.get("TRAFFIC_FRAME_INTERVAL_SECONDS", "2"))
        except ValueError as error:
            raise RuntimeError("Invalid TRAFFIC_FRAME_INTERVAL_SECONDS; use a positive number") from error
        if not math.isfinite(interval) or interval <= 0:
            raise RuntimeError("Invalid TRAFFIC_FRAME_INTERVAL_SECONDS; use a positive finite number")
        return {"mode": mode, "frames": 0, "frame_interval_seconds": interval, "roboflow_limit": None, "ocr_limit": None}
    if mode not in {1, 2}:
        raise RuntimeError("Invalid TRAFFIC_PROCESSING_MODE; use 0, 1, or 2")

    values = {"mode": mode}
    for name, default, minimum in (
        ("TRAFFIC_FRAME_COUNT", 1 if mode == 1 else 10, 1),
        ("TRAFFIC_ROBOFLOW_LIMIT", 3 if mode == 1 else 100, 1),
        ("TRAFFIC_OCR_LIMIT", 1 if mode == 1 else 10, 0),
    ):
        try:
            value = int(os.environ.get(name, str(default)))
        except ValueError as error:
            raise RuntimeError(f"Invalid {name}; use a whole number") from error
        if value < minimum:
            raise RuntimeError(f"Invalid {name}; value must be at least {minimum}")
        key = {"TRAFFIC_FRAME_COUNT": "frames", "TRAFFIC_ROBOFLOW_LIMIT": "roboflow_limit", "TRAFFIC_OCR_LIMIT": "ocr_limit"}[name]
        values[key] = value
    return values


def run_dir(job_id: str) -> Path:
    return RUNS / identifier(job_id)


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def write_json(path: Path, value: dict):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    created = False
    try:
        with temporary.open("x", encoding="utf-8") as file:
            created = True
            json.dump(value, file, indent=2)
        for attempt in range(5):
            try:
                temporary.replace(path)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 4:
                    raise
                time.sleep(0.05 * (2 ** attempt))
    finally:
        if created:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def load_job(job_id: str) -> dict:
    job = read_json(run_dir(job_id) / "job.json")
    failure = FAILED_JOBS.get(job_id)
    if failure:
        job = {**job, **failure}
    if not job:
        raise FileNotFoundError
    if job.get("status") == "running" and job_id not in PROCESSES:
        job["status"] = "interrupted"
    return job


def list_events(job_id: str) -> list[dict]:
    directory = run_dir(job_id) / "events"
    if not directory.is_dir():
        return []
    events = []
    for metadata_file in directory.glob("*/metadata.json"):
        event = read_json(metadata_file)
        if event.get("id") == metadata_file.parent.name:
            events.append(event)
    return sorted(events, key=lambda event: event.get("video_time_seconds") or 0)


def export_events(job_id: str) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=["id", "video_time_seconds", "frame", "violations", "review_status", "plate_text", "corrected_plate_text", "ocr_status"])
    writer.writeheader()
    for event in list_events(job_id):
        if event.get("review_status") == "unreviewed":
            continue
        row = {key: event.get(key, "") for key in writer.fieldnames}
        row["violations"] = ", ".join(event.get("violations", []))
        for key, value in row.items():
            if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                row[key] = "'" + value
        writer.writerow(row)
    return output.getvalue().encode("utf-8-sig")


def list_jobs() -> list[dict]:
    if not RUNS.is_dir():
        return []
    jobs = []
    for path in RUNS.glob("*/job.json"):
        try:
            jobs.append(load_job(path.parent.name))
        except (ValueError, FileNotFoundError):
            continue
    return sorted(jobs, key=lambda job: job.get("created_at", ""), reverse=True)


def run_job(job_id: str, process: subprocess.Popen):
    summary = None
    job = None
    try:
        for line in process.stdout:
            kind, _, payload = line.partition(" ")
            if kind not in {"PROGRESS", "SUMMARY", "EVENT"}:
                continue
            try:
                data = json.loads(payload)
            except ValueError:
                continue
            with LOCK:
                job = load_job(job_id)
                if kind == "PROGRESS":
                    job["progress"] = data
                elif kind == "SUMMARY":
                    summary = data
                write_json(run_dir(job_id) / "job.json", job)
        return_code = process.wait()
        with LOCK:
            job = load_job(job_id)
            if job.get("status") != "cancelled":
                job["status"] = summary.get("status", "failed") if summary else ("completed" if return_code == 0 else "failed")
                job["message"] = summary.get("reason", "") if summary else ("Analysis could not finish. Check configuration and network." if return_code else "")
                if summary and "requests" in summary:
                    job.setdefault("progress", {})["requests"] = summary["requests"]
            write_json(run_dir(job_id) / "job.json", job)
    except OSError:
        with LOCK:
            failed_job = job or read_json(run_dir(job_id) / "job.json") or {
                "id": job_id, "video": "Unknown video", "created_at": datetime.now().astimezone().isoformat(),
                "settings": {"frames": 0},
            }
            FAILED_JOBS[job_id] = {**failed_job, "status": "failed", "message": "Unable to save job metadata. Check folder permissions and file locks."}
        try:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    finally:
        if process.stdout:
            process.stdout.close()
        with LOCK:
            PROCESSES.pop(job_id, None)


def start_job(data: dict) -> dict:
    path = video_path(data.get("video", ""))
    expected_direction = data.get("expected_direction", "rear")
    if expected_direction not in {"front", "rear"}:
        raise ValueError("Choose the normal front or rear view for this camera")
    values = processing_settings()
    values["expected_direction"] = expected_direction
    mode = values["mode"]
    with LOCK:
        if PROCESSES:
            raise RuntimeError("Another analysis is running")
        job_id = uuid4().hex
        directory = run_dir(job_id)
        directory.mkdir(parents=True, exist_ok=False)
        job = {"id": job_id, "video": path.relative_to(ROOT).as_posix(), "status": "running",
               "created_at": datetime.now().astimezone().isoformat(), "settings": values,
               "progress": {"processed": 0, "total": values["frames"], "requests": {"roboflow": 0, "ocr": 0}}}
        write_json(directory / "job.json", job)
        command = [sys.executable, "-m", "two_wheeler_traffic_rule_violation.pipeline", "--video", str(path),
                   "--frames", str(values["frames"]), "--output", str(directory / "events"),
                   "--expected-direction", expected_direction]
        if mode == 0:
            command.extend(["--unlimited-requests", "--frame-interval", str(values["frame_interval_seconds"])])
        else:
            command.extend(["--roboflow-limit", str(values["roboflow_limit"]), "--ocr-limit", str(values["ocr_limit"])])
        try:
            process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                       stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
        except OSError:
            job["status"] = "failed"
            job["message"] = "Unable to start analysis."
            write_json(directory / "job.json", job)
            return job
        PROCESSES[job_id] = process
        threading.Thread(target=run_job, args=(job_id, process), daemon=True).start()
        return job


def stop_jobs():
    with LOCK:
        running = list(PROCESSES.items())
        for job_id, process in running:
            if process.poll() is None:
                job = read_json(run_dir(job_id) / "job.json")
                job["status"] = "cancelled"
                job["message"] = "Dashboard stopped; analysis was terminated."
                write_json(run_dir(job_id) / "job.json", job)
                process.terminate()
    for _, process in running:
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def respond(self, status: int, data: bytes, content_type: str, download_name: str | None = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def json_response(self, status: int, value: dict | list):
        self.respond(status, json.dumps(value).encode("utf-8"), "application/json; charset=utf-8")

    def local_request(self, mutation: bool = False) -> bool:
        port = self.server.server_address[1]
        host = self.headers.get("Host", "")
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return host in allowed and (not mutation or origin in {f"http://{item}" for item in allowed})

    def do_GET(self):
        if not self.local_request():
            self.json_response(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
            return
        path = unquote(urlsplit(self.path).path)
        parts = path.strip("/").split("/")
        try:
            with LOCK:
                if path == "/":
                    self.respond(HTTPStatus.OK, ASSET.read_bytes(), "text/html; charset=utf-8")
                elif path == "/api/videos":
                    self.json_response(HTTPStatus.OK, video_files())
                elif path == "/api/jobs":
                    self.json_response(HTTPStatus.OK, list_jobs())
                elif len(parts) == 3 and parts[:2] == ["api", "jobs"]:
                    job = load_job(parts[2])
                    job["events"] = list_events(parts[2])
                    self.json_response(HTTPStatus.OK, job)
                elif len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "export":
                    job_id = identifier(parts[2])
                    load_job(job_id)
                    self.respond(HTTPStatus.OK, export_events(job_id), "text/csv; charset=utf-8", "reviewed-incidents.csv")
                elif len(parts) == 6 and parts[:2] == ["api", "jobs"] and parts[3] == "events":
                    job_id, event_id, name = identifier(parts[2]), identifier(parts[4]), parts[5]
                    if name not in {"original.jpg", "annotated.jpg", "plate.jpg", "plate_enhanced.jpg"}:
                        raise FileNotFoundError
                    file_path = run_dir(job_id) / "events" / event_id / name
                    self.respond(HTTPStatus.OK, file_path.read_bytes(), "image/jpeg")
                else:
                    raise FileNotFoundError
        except (ValueError, FileNotFoundError, OSError):
            self.json_response(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self):
        if not self.local_request(mutation=True) or self.headers.get_content_type() != "application/json":
            self.json_response(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError("Invalid request")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("Invalid request")
            parts = unquote(urlsplit(self.path).path).strip("/").split("/")
            if parts == ["api", "jobs"]:
                self.json_response(HTTPStatus.CREATED, start_job(data))
            elif len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "cancel":
                job_id = identifier(parts[2])
                with LOCK:
                    job = load_job(job_id)
                    process = PROCESSES.get(job_id)
                    if process is None:
                        raise ValueError("Job is not running")
                    job["status"] = "cancelled"
                    write_json(run_dir(job_id) / "job.json", job)
                    process.terminate()
                self.json_response(HTTPStatus.OK, job)
            elif len(parts) == 6 and parts[:2] == ["api", "jobs"] and parts[3] == "events" and parts[5] == "review":
                job_id, event_id = identifier(parts[2]), identifier(parts[4])
                status = data.get("status")
                corrected = data.get("plate_text", "")
                if status not in {"confirmed", "rejected", "uncertain", "unreviewed"} or not isinstance(corrected, str) or len(corrected) > 100:
                    raise ValueError("Invalid review")
                metadata_file = run_dir(job_id) / "events" / event_id / "metadata.json"
                with LOCK:
                    event = read_json(metadata_file)
                    if event.get("id") != event_id:
                        raise FileNotFoundError
                    event.setdefault("review_history", []).append({"status": status, "plate_text": corrected, "at": datetime.now().astimezone().isoformat()})
                    event["review_status"] = status
                    event["corrected_plate_text"] = corrected
                    write_json(metadata_file, event)
                self.json_response(HTTPStatus.OK, event)
            else:
                raise FileNotFoundError
        except RuntimeError as error:
            self.json_response(HTTPStatus.CONFLICT, {"error": str(error)})
        except (ValueError, TypeError, json.JSONDecodeError):
            self.json_response(HTTPStatus.BAD_REQUEST, {"error": "Invalid request"})
        except (FileNotFoundError, OSError):
            self.json_response(HTTPStatus.NOT_FOUND, {"error": "Not found"})


def main():
    port = int(os.environ.get("TRAFFIC_UI_PORT", "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Traffic analysis dashboard: http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_jobs()
        server.server_close()


if __name__ == "__main__":
    main()