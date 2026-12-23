from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import requests
from dotenv import load_dotenv
from inference_sdk import InferenceConfiguration, InferenceHTTPClient
from inference_sdk.http.utils import executors as inference_executors


RIDER_HELMET_PLATE_MODEL = "helmet-rider-anpr-detection/12"
ROBOFLOW_URL = "https://detect.roboflow.com"
OCR_URL = "https://api.ocr.space/parse/image"


class RequestLimitReached(RuntimeError):
    pass


@dataclass
class RequestBudget:
    roboflow_limit: int | None = 100
    ocr_limit: int | None = 10
    counts: dict[str, int] = field(default_factory=lambda: {"roboflow": 0, "ocr": 0})

    def __post_init__(self):
        if any(limit is not None and limit < 0 for limit in (self.roboflow_limit, self.ocr_limit)):
            raise ValueError("Request limits must not be negative")

    def consume(self, service: str):
        limit = self.roboflow_limit if service == "roboflow" else self.ocr_limit
        if limit is not None and self.counts[service] >= limit:
            raise RequestLimitReached(f"{service} request limit reached")
        self.counts[service] += 1


class BudgetedSession(requests.Session):
    def __init__(self, budget: RequestBudget):
        super().__init__()
        self.budget = budget

    def send(self, request, **kwargs):
        self.budget.consume("roboflow")
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = (10, 30)
        return super().send(request, **kwargs)


def sample_frame_indices(total_frames: int, frame_count: int) -> list[int]:
    if total_frames <= 0 or frame_count < 0:
        raise ValueError("Video frame count must be positive and requested frame count cannot be negative")
    count = total_frames if frame_count == 0 else min(total_frames, frame_count)
    if count == 1:
        return [0]
    return [index * (total_frames - 1) // (count - 1) for index in range(count)]


def box(prediction: dict, width: int, height: int) -> tuple[int, int, int, int]:
    center_x, center_y = float(prediction["x"]), float(prediction["y"])
    half_width = float(prediction["width"]) / 2
    half_height = float(prediction["height"]) / 2
    return (
        max(0, min(width, int(center_x - half_width))),
        max(0, min(height, int(center_y - half_height))),
        max(0, min(width, int(center_x + half_width))),
        max(0, min(height, int(center_y + half_height))),
    )


def intersection_fraction(subject: dict, other: dict) -> float:
    left = max(subject["x"] - subject["width"] / 2, other["x"] - other["width"] / 2)
    top = max(subject["y"] - subject["height"] / 2, other["y"] - other["height"] / 2)
    right = min(subject["x"] + subject["width"] / 2, other["x"] + other["width"] / 2)
    bottom = min(subject["y"] + subject["height"] / 2, other["y"] + other["height"] / 2)
    area = subject["width"] * subject["height"]
    return max(0, right - left) * max(0, bottom - top) / area if area > 0 else 0.0


def associate_objects(motorcycles: list[dict], objects: list[dict]) -> list[list[dict]]:
    associations = [[] for _ in motorcycles]
    for item in objects:
        candidates = [
            (intersection_fraction(item, motorcycle), index)
            for index, motorcycle in enumerate(motorcycles)
        ]
        if candidates:
            overlap, index = max(candidates)
            if overlap >= 0.5:
                associations[index].append(item)
    return associations


def normalized_class(prediction: dict) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(prediction.get("class", "")).casefold()).strip("_")


def nearest_detection(subject: dict, candidates: list[dict], maximum_gap: float = 1.5) -> dict | None:
    subject_left = subject["x"] - subject["width"] / 2
    subject_top = subject["y"] - subject["height"] / 2
    subject_right = subject["x"] + subject["width"] / 2
    subject_bottom = subject["y"] + subject["height"] / 2
    scale = max(1.0, float(np.hypot(subject["width"], subject["height"])))
    ranked = []
    for candidate in candidates:
        candidate_left = candidate["x"] - candidate["width"] / 2
        candidate_top = candidate["y"] - candidate["height"] / 2
        candidate_right = candidate["x"] + candidate["width"] / 2
        candidate_bottom = candidate["y"] + candidate["height"] / 2
        gap_x = max(subject_left - candidate_right, candidate_left - subject_right, 0)
        gap_y = max(subject_top - candidate_bottom, candidate_top - subject_bottom, 0)
        distance = float(np.hypot(gap_x, gap_y)) / scale
        ranked.append((distance, -float(candidate.get("confidence", 0)), candidate))
    if not ranked:
        return None
    distance, _, candidate = min(ranked, key=lambda item: (item[0], item[1]))
    return candidate if distance <= maximum_gap else None


def enhance_plate(image: np.ndarray) -> np.ndarray:
    if image.size == 0:
        raise ValueError("Empty plate crop")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = min(4.0, max(1.0, 720 / max(1, gray.shape[1])))
    if scale > 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 5, 35, 35)
    gray = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
    softened = cv2.GaussianBlur(gray, (0, 0), 1.1)
    return cv2.addWeighted(gray, 1.5, softened, -0.5, 0)


def preprocess_plate(image: np.ndarray) -> bytes:
    enhanced = enhance_plate(image)
    success, encoded = cv2.imencode(".png", enhanced, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not success or len(encoded) > 1_000_000:
        raise ValueError("Plate image could not be prepared within the OCR upload limit")
    return encoded.tobytes()


def read_plate(image: np.ndarray, api_key: str, budget: RequestBudget) -> str:
    image_bytes = preprocess_plate(image)
    budget.consume("ocr")
    response = requests.post(
        OCR_URL,
        headers={"apikey": api_key},
        data={"isOverlayRequired": "false", "OCREngine": 2, "language": "eng"},
        files={"file": ("plate.png", image_bytes, "image/png")},
        timeout=(10, 30),
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("IsErroredOnProcessing"):
        raise ValueError("OCR service could not process the plate")
    results = payload.get("ParsedResults") or []
    return re.sub(r"\s+", "", (results[0].get("ParsedText") or "")) if results else ""


def draw_detections(frame: np.ndarray, predictions: list[dict]) -> np.ndarray:
    annotated = frame.copy()
    height, width = annotated.shape[:2]
    line_width = max(3, round(max(height, width) / 720))
    text_scale = max(0.55, max(height, width) / 2400)
    colors = {"motorcyclist": (35, 155, 40), "rider": (35, 155, 40), "helmet": (210, 115, 20), "with helmet": (210, 115, 20), "without helmet": (20, 35, 220), "license_plate": (25, 100, 235), "number plate": (25, 100, 235), "face": (180, 90, 160), "head": (180, 90, 160)}
    for prediction in predictions:
        left, top, right, bottom = box(prediction, width, height)
        color = colors.get(prediction.get("class"), (100, 100, 100))
        cv2.rectangle(annotated, (left, top), (right, bottom), color, line_width)
        label = f"{prediction.get('class', 'object')} {prediction.get('confidence', 0):.2f}"
        cv2.putText(annotated, label, (left, max(16, top - 5)), cv2.FONT_HERSHEY_SIMPLEX, text_scale, color, max(2, line_width // 2))
    return annotated


def emit(kind: str, data: dict):
    print(f"{kind} {json.dumps(data, ensure_ascii=True)}", flush=True)


def create_client(api_key: str, confidence: float, overlap: float) -> InferenceHTTPClient:
    client = InferenceHTTPClient(api_url=ROBOFLOW_URL, api_key=api_key)
    client.configure(InferenceConfiguration(confidence_threshold=confidence, iou_threshold=overlap, max_concurrent_requests=1))
    return client


def write_jpeg(path: Path, image: np.ndarray):
    if image.size == 0:
        raise ValueError("Evidence crop is empty")
    success, encoded = cv2.imencode(".jpg", image)
    if not success:
        raise ValueError("Evidence image could not be encoded")
    path.write_bytes(encoded.tobytes())


def save_event(output_dir: Path, frame: np.ndarray, subject: dict, predictions: list[dict], plate: dict | None,
               flags: list[str], rider_count: int, frame_number: int, fps: float, plate_text: str, ocr_status: str):
    event_id = uuid4().hex
    event_dir = output_dir / event_id
    event_dir.mkdir(parents=True, exist_ok=False)
    height, width = frame.shape[:2]
    left, top, right, bottom = box(subject, width, height)
    write_jpeg(event_dir / "original.jpg", frame[top:bottom, left:right])
    write_jpeg(event_dir / "annotated.jpg", draw_detections(frame, predictions))
    plate_image_available = False
    if plate is not None:
        left, top, right, bottom = box(plate, width, height)
        if right > left and bottom > top:
            plate_crop = frame[top:bottom, left:right]
            if plate_crop.size:
                write_jpeg(event_dir / "plate.jpg", plate_crop)
                write_jpeg(event_dir / "plate_enhanced.jpg", enhance_plate(plate_crop))
                plate_image_available = True
    metadata = {
        "id": event_id, "frame": frame_number, "video_time_seconds": frame_number / fps if fps > 0 else None,
        "violations": flags, "direction": "uncertain", "rider_count_estimate": rider_count,
        "plate_text": plate_text, "ocr_status": ocr_status, "review_status": "unreviewed",
        "plate_image_available": plate_image_available, "plate_enhanced_available": plate_image_available,
        "models": {"rider_helmet_plate": RIDER_HELMET_PLATE_MODEL}, "detections": predictions,
        "created_at": datetime.now().astimezone().isoformat(),
    }
    (event_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    emit("EVENT", {"id": event_id, "violations": flags})


def analyze_video(video_path: str, frame_count: int, budget: RequestBudget, output_dir: str | None = None):
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise ValueError("Unable to open the input video")
    try:
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_indices = sample_frame_indices(total_frames, frame_count)
        load_dotenv()
        roboflow_key = os.environ.get("ROBOFLOW_API_KEY")
        ocr_key = os.environ.get("OCR_SPACE_API")
        if not roboflow_key:
            raise ValueError("Roboflow API configuration is missing")
        rider_client = create_client(roboflow_key, 0.4, 0.4)
        destination = Path(output_dir) if output_dir else Path("Violations") / datetime.now().strftime("%d-%m-%Y") / uuid4().hex
        destination.mkdir(parents=True, exist_ok=True)
        processed = 0
        for frame_number in frame_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            success, original = capture.read()
            if not success:
                raise ValueError("A selected video frame could not be read")
            height, width = original.shape[:2]
            scale = min(1.0, 1280 / max(width, height))
            frame = cv2.resize(original, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else original
            predictions = rider_client.infer(frame, model_id=RIDER_HELMET_PLATE_MODEL)["predictions"]
            classes = [(item, normalized_class(item)) for item in predictions]
            riders = [item for item, name in classes if name in {"rider", "motorcyclist"}]
            without_helmet = [item for item, name in classes if name in {"without_helmet", "no_helmet", "nohelmet"}]
            with_helmet = [item for item, name in classes if name in {"with_helmet", "helmet", "withhelmet"}]
            plates = [item for item, name in classes if name in {"number_plate", "platenumber", "license_plate", "licence_plate"}]
            helmet_statuses = [*without_helmet, *with_helmet]
            helmet_groups = associate_objects(riders, helmet_statuses)
            incidents = []
            if riders:
                for index, rider in enumerate(riders):
                    status = max(helmet_groups[index], key=lambda item: item.get("confidence", 0), default=None)
                    if status is None:
                        status = nearest_detection(rider, helmet_statuses, maximum_gap=0.35)
                    if status is not None and normalized_class(status) in {"without_helmet", "no_helmet", "nohelmet"}:
                        incidents.append((rider, status))
            else:
                incidents.extend((item, item) for item in without_helmet)

            for rider, status in incidents:
                best_plate = nearest_detection(rider, plates)
                plate_text, ocr_status = "", "not_detected"
                if best_plate is not None:
                    scaled_plate = {**best_plate, **{key: best_plate[key] / scale for key in ("x", "y", "width", "height")}}
                    left, top, right, bottom = box(scaled_plate, width, height)
                    original_plate = original[top:bottom, left:right]
                    ocr_status = "unavailable"
                    if original_plate.size and ocr_key and (budget.ocr_limit is None or budget.counts["ocr"] < budget.ocr_limit):
                        try:
                            plate_text = read_plate(original_plate, ocr_key, budget)
                            ocr_status = "read" if plate_text else "unreadable"
                        except (requests.RequestException, ValueError, RequestLimitReached):
                            ocr_status = "failed"
                original_predictions = [{**item, **{key: item[key] / scale for key in ("x", "y", "width", "height")}} for item in predictions]
                original_rider = {**rider, **{key: rider[key] / scale for key in ("x", "y", "width", "height")}}
                original_plate_prediction = ({**best_plate, **{key: best_plate[key] / scale for key in ("x", "y", "width", "height")}} if best_plate else None)
                save_event(destination, original, original_rider, original_predictions, original_plate_prediction,
                           ["possible_no_helmet"], 1, frame_number, fps, plate_text, ocr_status)
            processed += 1
            emit("PROGRESS", {"processed": processed, "total": len(frame_indices), "requests": budget.counts})
        return {"status": "completed", "processed": processed, "total": len(frame_indices), "requests": budget.counts}
    finally:
        capture.release()


def main(video_path: str = "input.mp4", frame_count: int = 10, roboflow_limit: int = 100,
        ocr_limit: int = 10, output_dir: str | None = None, unlimited_requests: bool = False):
    budget = RequestBudget(None, None) if unlimited_requests else RequestBudget(roboflow_limit, ocr_limit)
    session = BudgetedSession(budget)
    sessions = inference_executors._REQUESTS_SESSION_LOCAL
    previous_session = getattr(sessions, "session", None)
    sessions.session = session
    try:
        result = analyze_video(video_path, frame_count, budget, output_dir)
        emit("SUMMARY", result)
        return result
    except RequestLimitReached:
        emit("SUMMARY", {"status": "partial", "reason": "Roboflow request limit reached", "requests": budget.counts})
        return {"status": "partial", "requests": budget.counts}
    finally:
        session.close()
        if previous_session is None:
            del sessions.session
        else:
            sessions.session = previous_session


def cli():
    parser = argparse.ArgumentParser(description="Analyze a recorded traffic video")
    parser.add_argument("--video", default="input.mp4")
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--roboflow-limit", type=int, default=100)
    parser.add_argument("--ocr-limit", type=int, default=10)
    parser.add_argument("--unlimited-requests", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    try:
        result = main(args.video, args.frames, args.roboflow_limit, args.ocr_limit, args.output, args.unlimited_requests)
        return 2 if result["status"] == "partial" else 0
    except (ValueError, OSError, requests.RequestException):
        emit("ERROR", {"message": "Analysis failed. Check the video, configuration, and network connection."})
        return 1


if __name__ == "__main__":
    sys.exit(cli())