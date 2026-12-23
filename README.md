# Roadview: Two-Wheeler Traffic Review

Roadview analyzes sampled frames from recorded two-wheeler videos and provides possible violations for human review. It does not issue fines or identify vehicle owners.

## Features

- Possible no-helmet, triple-riding, and wrong-way candidates.
- License-plate detection and optional OCR.
- Local evidence review, plate-text correction, and reviewed-results CSV export.

Only flagged bikes are saved as incidents. No incident does not prove that a frame is violation-free.

## Models

| Use | Model | Labels |
| --- | --- | --- |
| Full-frame bike detection | [helmet-detection-project/13](https://universe.roboflow.com/nckh-2023/helmet-detection-project/model/13) | `motorcyclist`, `helmet`, `license_plate` |
| Bike-crop rider, helmet, and plate detection | [helmet-rider-anpr-detection/12](https://universe.roboflow.com/onlytusik/helmet-rider-anpr-detection/model/12) | `rider`, `with helmet`, `without helmet`, `number plate` |
| Bike-crop direction | [two-wheeler-lane-detection/3](https://universe.roboflow.com/prathamjaiswal/two-wheeler-lane-detection/model/3) | `front`, `rear` |

Direction checking assumes a fixed camera viewing a single one-way lane. Rear is the default normal view; the dashboard lets you change it. This uses front/rear orientation, not lane-marking detection. Direction confidence cutoffs are 0.10 for front and 0.40 for rear; front takes precedence when both pass their cutoffs.

Rider counts are estimates from helmet-status detections. More than two estimated riders creates a possible triple-riding flag. Detections can be missed or incorrect; review the original evidence.

## Setup

Requirements: Windows, Python 3.14 or newer, [uv](https://docs.astral.sh/uv/getting-started/installation/), and internet access.

```powershell
git clone https://github.com/pratham-jaiswal/two-wheeler-traffic-rule-violation.git
Set-Location two-wheeler-traffic-rule-violation
uv sync
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Get a private Roboflow key from [Workspace Settings > API Keys](https://app.roboflow.com/settings/api). Get an optional [OCR.Space key](https://ocr.space/ocrapi/freekey). Set `ROBOFLOW_API_KEY` and `OCR_SPACE_API` in `.env`; leave the OCR value empty to disable OCR. Never commit or share `.env`.

## Run

Put `input.mp4` in the project root or MP4 files directly in `videos/`. Start the dashboard:

```powershell
uv run python -m two_wheeler_traffic_rule_violation.dashboard
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). The dashboard is local-only and supports one active job at a time. Set `TRAFFIC_UI_PORT` in the shell before launch to use another port.

The command-line interface is also available:

```powershell
uv run python main.py --help
```

For CLI direction checking, pass `--expected-direction front` or `--expected-direction rear`.

## Processing Modes

Set `TRAFFIC_PROCESSING_MODE` to `0`, `1`, or `2`; if omitted, it defaults to `0`. Settings are read from the process environment or `.env`, with process variables taking precedence.

| Mode | Sampling | Default request limits (Roboflow / OCR) |
| --- | --- | --- |
| `0` | Every 2 seconds | No per-job caps |
| `1` | 1 evenly spaced frame | 3 / 1 |
| `2` | 10 evenly spaced frames | 100 / 10 |

Modes 1 and 2 use `TRAFFIC_FRAME_COUNT`, `TRAFFIC_ROBOFLOW_LIMIT`, and `TRAFFIC_OCR_LIMIT`. Mode 0 uses `TRAFFIC_FRAME_INTERVAL_SECONDS` and ignores those limits. Dashboard direction checks add two Roboflow calls per detected bike, in addition to one full-frame call per sampled frame. A job can stop at its request cap and be marked partial.

The checked-in `.env.example` selects mode 1 with 5 frames, 15 Roboflow attempts, and 5 OCR attempts.

## Results And Limits

Dashboard results are saved under `Violations/runs/<job-id>/`. Saved incidents include metadata, a bike crop, an annotated frame, and plate crops when available. The UI shows incident frames, not every detected bike. Cross-frame tracking and deduplication are not implemented; accuracy has not been measured on labeled videos.

Frames are sent to Roboflow for inference. When OCR is enabled, plate crops may be sent to OCR.Space. Use footage only when authorized and review both providers' terms and privacy practices.

Project code is licensed under [MIT](LICENSE). Third-party models and services have separate terms.

For the v1 implementation, see the [v1-full branch](https://github.com/pratham-jaiswal/two-wheeler-traffic-rule-violation/tree/v1-full).

[Support the project](https://www.patreon.com/collection/1819237).
