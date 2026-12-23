[![Code Quality](https://img.shields.io/codefactor/grade/github/pratham-jaiswal/two-wheeler-traffic-rule-violation?style=flat&label=Code%20Quality&labelColor=%23201f31)](https://www.codefactor.io/repository/github/pratham-jaiswal/two-wheeler-traffic-rule-violation)
[![GitHub License](https://img.shields.io/github/license/pratham-jaiswal/two-wheeler-traffic-rule-violation?style=flat&label=License&labelColor=%23201f31)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.14%2B-3776AB?style=flat&logo=python&logoColor=white)
![App Version](https://img.shields.io/badge/App%20Version-v2-555?style=flat)
[![Support on Patreon](https://img.shields.io/badge/Support-Patreon-FF424D?style=flat&logo=patreon&logoColor=white)](https://www.patreon.com/collection/1819237)

# Roadview: Two-Wheeler Traffic Review

Roadview analyzes sampled frames from recorded two-wheeler videos and provides possible violations for human review. It does not issue fines or identify vehicle owners.

## Features

- Possible no-helmet, triple-riding, and wrong-way candidates.
- License-plate detection and optional OCR.
- Local evidence review, plate-text correction, and reviewed-results CSV export.

Only flagged bikes are saved as incidents. No incident does not prove that a frame is violation-free.

## Process Flow

```mermaid
%%{init: {"look":"handDrawn","theme":"base","themeVariables":{"background":"#f1e7d4","primaryColor":"#fffaf0","primaryTextColor":"#2f2c27","primaryBorderColor":"#6b6256","lineColor":"#625a4e","secondaryColor":"#e9dcc6","tertiaryColor":"#efe5d2","fontFamily":"Trebuchet MS, Comic Sans MS, cursive"}}}%%
flowchart TD
    Input["Choose MP4<br/>Rear is the default view"] --> Sample["Sample and resize frames<br/>2 seconds or fixed count"]
    Sample --> FullFrame["Full-frame bike and plate detection<br/>Roboflow"]
    FullFrame --> BikeCrop["For each bike: crop and run<br/>direction + rider/helmet/plate models"]
    BikeCrop --> Rules{"Any possible flag?<br/>No helmet, over 2 riders, or wrong way"}
    Rules -->|Yes| Plate["Match plate<br/>Use crop first; full-frame only if unambiguous"]
    Plate --> OCR["Optional OCR.Space<br/>Only with plate, key, and request budget"]
    OCR --> Save["Save flagged evidence locally<br/>Frame, bike crop, metadata, available plate images"]
    Save --> Review["Human review<br/>Correct plate text and export reviewed CSV"]
    Rules -->|No| Skip["No event saved"]
    Skip -. Continue to next bike or frame .-> Sample
    classDef stage fill:#fffaf0,stroke:#6b6256,color:#2f2c27,stroke-width:2px
    classDef decision fill:#e9dcc6,stroke:#a54331,color:#2f2c27,stroke-width:2px
    classDef skipped fill:#f1e7d4,stroke:#6b6256,color:#2f2c27,stroke-dasharray:4 3
    class Input,Sample,FullFrame,BikeCrop,Plate,OCR,Save,Review stage
    class Rules decision
    class Skip skipped
    linkStyle default stroke:#625a4e,color:#2f2c27,stroke-width:1.6px
```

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

For the previous implementation, see the [v1-full branch](https://github.com/pratham-jaiswal/two-wheeler-traffic-rule-violation/tree/v1-full).

## Support My Work

If Roadview is useful in your work or studies, you can support its development with a one-time contribution through my [Patreon collection](https://www.patreon.com/collection/1819237). Thank you for supporting open-source work.

<a href="https://www.patreon.com/collection/1819237"><img width="200" src="https://res.cloudinary.com/dhzmockpa/image/upload/v1745678642/PATREON_Lockup_Horizontal_BLACK_RGB_rgl86v.svg" alt="Support My Work on Patreon" /></a>
