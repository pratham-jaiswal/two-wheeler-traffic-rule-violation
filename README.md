[![Read v1 on Medium](https://img.shields.io/badge/Read_v1_on-Medium-black?logo=medium&style=for-the-badge)](https://medium.com/@pratham-jaiswal/build-a-two-wheeler-traffic-rule-violation-detector-no-ml-dl-0da3ad626c7d)

# Two-Wheeler Traffic Rule Violation Detection
Roadview is a local review dashboard for recorded traffic videos. It samples video frames, detects two-wheelers and possible helmet-use or triple-riding incidents, and attempts to read an associated license plate. An operator can inspect evidence, correct OCR text, and export reviewed results.

**This is a research prototype, not an enforcement system.** Detections, rider counts, plate associations, and OCR can be wrong. A human must review the original evidence; the app does not issue fines or identify vehicle owners.

## Features

- Analyze locally selected MP4 recordings with configurable frame sampling and request budgets.
- Detect two-wheelers in each sampled frame, then analyze individual bike crops for riders, helmet status, and number plates.
- Flag possible no-helmet and triple-riding cases, plus uncertain helmet classifications.
- Save annotated frames, bike crops, original and enhanced plate crops, OCR results, and detection metadata.
- Review incidents by frame in a local browser, inspect evidence, record decisions and corrections, and export reviewed incidents as CSV.
- Track job progress, API request counts, partial results, and cancellation.

## How It Works

1. Open a recorded video and select frames using either a time interval or a fixed frame count.
2. Resize each selected frame to at most 1280 pixels on its longest side for full-frame detection with `helmet-detection-project/13`.
3. Extract each detected two-wheeler from the original-resolution frame, with a small margin. Run `helmet-rider-anpr-detection/12` on each crop.
4. Associate helmet-status boxes with a bike and estimate rider count. Flag a possible no-helmet incident, possible triple riding, or uncertain helmet status when applicable.
5. For flagged bikes, prefer a plate detected in the bike crop and fall back to an unambiguously associated full-frame plate. Ambiguous bike/plate associations are skipped.
6. Preserve the plate crop, prepare a separate grayscale image for OCR, and optionally send it to OCR.Space. Save evidence even when OCR is unavailable or fails.
7. Review the saved incidents in Roadview. All results remain candidates until an operator reviews them.

The system does not currently detect lane markings or determine wrong-way travel. The earlier `two-wheeler-lane-detection/3` model classified front/rear orientation; orientation alone cannot establish travel direction, particularly from a moving camera.

## Models And Datasets

The running pipeline uses these externally hosted Roboflow Universe models:

| Stage | Model and dataset | Published classes | Project-page dataset details |
| --- | --- | --- | --- |
| Full-frame detection | [Helmet Detection Project, version 13](https://universe.roboflow.com/nckh-2023/helmet-detection-project/model/13), `helmet-detection-project/13` | `motorcyclist`, `helmet`, `license_plate` | NCKH 2023; project page listed 761 images and an MIT dataset license. |
| Bike-crop detection | [Helmet, Rider, ANPR Detection, version 12](https://universe.roboflow.com/onlytusik/helmet-rider-anpr-detection/model/12), `helmet-rider-anpr-detection/12` | `rider`, `number plate`, `with helmet`, `without helmet` | OnlyTusik; project page listed 8,078 images and a CC BY 4.0 dataset license. |

Image counts are project-page figures, not verified training-set sizes for the exact deployed versions. OnlyTusik describes its dataset as a mixture of existing projects and original data. Check the linked project pages for current details, source provenance, attribution requirements, model availability, and applicable terms. A dataset license does not by itself establish rights to use the model or hosted service. The crop model does **not** have separate `head` or `face` classes.

Earlier versions of the project used the [Face Detection](https://universe.roboflow.com/mohamed-traore-2ekkp/face-detection-mik1i) and [Two Wheeler Lane Detection](https://universe.roboflow.com/prathamjaiswal/two-wheeler-lane-detection) projects. They are not called by the current pipeline. The Two Wheeler Lane Detection dataset was created by [Pratham Jaiswal](https://github.com/pratham-jaiswal), [Arnav Rawat](https://github.com/ArnavRw21), and [Shubham Sharma](https://github.com/Shubham1709).

Sample recordings are linked [here](https://drive.google.com/drive/folders/1pB4LNzpuwOIWiqHI5aoQxTAB-Op5Udmf?usp=sharing). Confirm permission and applicable privacy requirements before using any footage, especially before sending it to cloud providers. No labeled end-to-end video evaluation is currently available.

## Requirements

- Windows, Python 3.14 or newer, and [uv](https://docs.astral.sh/uv/getting-started/installation/).
- An internet connection and a Roboflow API key with access to the listed models.
- An optional OCR.Space API key for plate text recognition. Plate crops can still be saved without it.
- MP4 recordings supported by the installed OpenCV video decoder and a modern browser.

The dashboard uses Python's standard-library HTTP server. The project dependencies, including OpenCV, `inference-sdk`, `requests`, and `python-dotenv`, are declared in `pyproject.toml` and installed by `uv sync`.

## Get API Keys

1. **Roboflow:** Create or sign in to a [Roboflow account](https://app.roboflow.com/). Open [Settings > API Keys](https://app.roboflow.com/settings/api) and generate or copy a private API key. See the [official key guide](https://docs.roboflow.com/reference/authentication/authentication/find-your-roboflow-api-key).
2. **OCR.Space, optional:** Register for a key at [OCR.Space's free-key page](https://ocr.space/ocrapi/freekey). See its [API documentation](https://ocr.space/ocrapi) for current limits and terms.
3. Put the keys in your private `.env` as `ROBOFLOW_API_KEY` and `OCR_SPACE_API`. Leave `OCR_SPACE_API` empty or omit it to disable OCR.

Treat API keys like passwords. Do not commit `.env`, paste keys into issues, or share them in screenshots or logs. `.env.example` contains placeholders only.

## Setup And Run

If you have not cloned the repository yet:

```powershell
git clone https://github.com/pratham-jaiswal/two-wheeler-traffic-rule-violation.git
Set-Location two-wheeler-traffic-rule-violation
```

From the project directory in Windows PowerShell:

```powershell
uv sync
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Replace the placeholders in `.env` locally, then choose the processing mode and limits described below. The copy command does not overwrite an existing `.env`.

Place the recording at `input.mp4` in the project root, or place MP4 files directly inside `videos/`. The dashboard lists these locations; it does not provide an upload control or search nested folders.

Start Roadview:

```powershell
uv run python -m two_wheeler_traffic_rule_violation.dashboard
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). Select a video and choose **Start analysis**. Starting the dashboard alone does not send footage to the providers. Stop the server with `Ctrl+C` in its terminal.

To use a different port, set it in the shell **before starting** the dashboard:

```powershell
$env:TRAFFIC_UI_PORT = "8766"
uv run python -m two_wheeler_traffic_rule_violation.dashboard
```

Open `http://127.0.0.1:8766` for that example. The port is read from the process environment at server startup, not from `.env` at that point.

## Processing Configuration

Processing settings are read by the dashboard server from the environment or `.env`, not from visible dashboard controls. Inherited environment variables take precedence over `.env`. Restart Roadview after changing settings.

| Variable | Used by | Meaning |
| --- | --- | --- |
| `TRAFFIC_PROCESSING_MODE` | All modes | `0`, `1`, or `2`. If omitted, the application defaults to `0`. |
| `TRAFFIC_FRAME_INTERVAL_SECONDS` | Mode `0` | Positive finite interval between samples; defaults to `2` seconds. Uses the video's reported frame rate. |
| `TRAFFIC_FRAME_COUNT` | Modes `1`, `2` | Positive number of frames sampled evenly across the video. |
| `TRAFFIC_ROBOFLOW_LIMIT` | Modes `1`, `2` | Positive maximum Roboflow request attempts per job; retries count. |
| `TRAFFIC_OCR_LIMIT` | Modes `1`, `2` | Maximum OCR requests per job; `0` disables OCR requests. |
| `TRAFFIC_UI_PORT` | Dashboard startup | Port from the shell environment; defaults to `8765`. |

**Mode 0 has no per-job Roboflow or OCR request caps.** It samples every two seconds by default, not every video frame, and ignores `TRAFFIC_FRAME_COUNT`, `TRAFFIC_ROBOFLOW_LIMIT`, and `TRAFFIC_OCR_LIMIT`. A missing OCR key still disables OCR.

Modes `1` and `2` use the same explicitly configured values; only their defaults differ:

| Mode | Default frames | Default Roboflow limit | Default OCR limit |
| --- | ---: | ---: | ---: |
| `1` | 1 | 2 | 1 |
| `2` | 10 | 100 | 10 |

The example below requests five frames with conservative caps:

```env
TRAFFIC_PROCESSING_MODE=1
TRAFFIC_FRAME_INTERVAL_SECONDS=2
TRAFFIC_FRAME_COUNT=5
TRAFFIC_ROBOFLOW_LIMIT=5
TRAFFIC_OCR_LIMIT=5
```

Each sampled frame needs one full-frame Roboflow request, plus one request per detected bike crop. Consequently, a request cap can be reached before all requested frames or bikes are processed. The job is then marked **partial**, with previously saved evidence retained. Fewer samples reduce requests but can miss incidents.

Request budgets are local to one job and do not account for usage elsewhere. Roboflow billing depends on the model and account; see [Serverless pricing](https://docs.roboflow.com/deployment/roboflow-cloud/serverless-api/model-pricing). OCR.Space lists its current free-tier quotas and file limit in its [API documentation](https://ocr.space/ocrapi). The Roboflow attempt counter relies on an internal SDK interface and should be rechecked after SDK upgrades.

## Review Results

1. Select an analysis from **Recent analyses**. Its status and completed-frame/request counts appear in the overview.
2. Select a timestamped frame to show its annotated image. Expand the frame to see the associated bike crops; select a crop to review that incident. The frame thumbnail opens a larger preview.
3. Inspect the original and enhanced plate crops when available. Check the OCR result against the original image, then choose **Confirmed**, **Rejected**, or **Uncertain** and save any corrected plate text.
4. Use the review filter to find incidents and **Export reviewed CSV** to download reviewed results. Unreviewed incidents are excluded from the export.

An empty incident list means no candidate was saved in the processed samples; it does **not** prove that the video contains no violations. A job may be completed, partial, failed, cancelled, or interrupted. Only one analysis can run at a time.

## Evidence And OCR

New dashboard results are stored locally under:

```text
Violations/runs/<job-id>/
	job.json
	events/<event-id>/
		metadata.json
		original.jpg
		annotated.jpg
		plate.jpg
		plate_enhanced.jpg
```

Plate files exist only when a plate is detected and associated with a saved incident. `original.jpg` is the bike crop; `annotated.jpg` is the full frame with detection boxes. `plate.jpg` is the padded, original-resolution plate crop and `plate_enhanced.jpg` is a separate preview. The source video is not modified. Existing legacy results are not automatically imported into the dashboard.

OCR.Space Engine 2 receives a grayscale PNG prepared from the padded plate crop. The default OCR path uses bounded linear resizing without sharpening, binarization, or CLAHE; the human preview uses separate gentle contrast enhancement. The PNG is reduced if necessary to fit the 1 MB upload limit. `plate_quality` records heuristic resolution, blur, exposure, and applied steps; it does not automatically skip OCR. These heuristics and OCR accuracy have not been calibrated against labeled plates.

OCR output and operator corrections are stored separately. A low-confidence detection or enhanced image may still be wrong: always compare with the original frame and crop. Plate predictions currently use a 0.20 confidence threshold; other detections use 0.40.

## Command-Line Use

The command-line entry point runs analysis without the dashboard. It reads API credentials from the environment or `.env`, but its sampling and request limits come from command-line options rather than the dashboard's processing-mode settings.

```powershell
uv run python main.py --help
uv run python main.py --video "videos/my-video.mp4" --frames 5 --roboflow-limit 15 --ocr-limit 2
```

The second command starts cloud inference and may upload frames and plate crops. With `--frames 0`, `--frame-interval` specifies seconds between samples; `--unlimited-requests` removes per-job request caps. Do not use unlimited requests unless you understand your provider quotas and charges. CLI evidence defaults to a dated directory under `Violations/`; use `--output` to choose another directory. CLI results are separate from dashboard jobs.

## Troubleshooting

- **Video is missing:** Put `input.mp4` in the project root or an MP4 directly in `videos/`, then refresh the page. Check that OpenCV can open the recording.
- **Analysis fails at startup:** Check the Roboflow key privately, confirm model access and network connectivity, and restart the dashboard after editing configuration. Do not share the key in diagnostic reports.
- **Analysis is partial:** The Roboflow request cap may have been reached, including retries. Review the saved incidents and adjust the frame count or request limit for a new run.
- **No plate text:** A plate may not have been detected or associated, OCR may be disabled or out of quota, or the crop may be unreadable. Review the original image; OCR is not guaranteed.
- **Port is already in use:** Set `TRAFFIC_UI_PORT` in the shell before launching the server and open the matching localhost URL.
- **Evidence storage fails on Windows:** Check directory permissions and close applications locking the result files, then restart the dashboard. Previously saved evidence may remain; interrupted jobs do not automatically resume.

## Limitations And Privacy

- Rider counts are estimates based on helmet-status boxes, not confirmed individual identities. Occlusion, perspective, and missed detections can cause incorrect counts or classifications.
- Results are not tracked or deduplicated across frames, so the same rider may appear more than once. Sampling can miss an event entirely.
- Wrong-way detection and lane-marking detection are not implemented. The model does not provide legal conclusions.
- Detection accuracy, OCR accuracy, processing speed, and 8K behavior have not been independently measured on this application. Published model-page metrics are not application results.
- Frames are sent to Roboflow and, when OCR is enabled and a plate is found, the processed plate crop is sent to OCR.Space. Review both providers' terms and privacy policies and obtain authorization before processing footage.
- Results can contain faces, vehicle images, and plate text. Keep the workspace private, limit access, and establish an appropriate retention/deletion policy. Do not expose this unauthenticated local dashboard to a network.

## Project Layout

```text
main.py                                      Command-line entry point
main.ipynb                                   Earlier notebook prototype
src/two_wheeler_traffic_rule_violation/
	pipeline.py                                Video analysis, evidence, and OCR
	dashboard.py                               Local job server and review API
	dashboard.html                             Browser interface
.env.example                                 Environment configuration template
pyproject.toml                               Package and dependency configuration
videos/                                      Optional local input videos
Violations/runs/                             Generated dashboard results
```

See [plan.md](plan.md) for implementation progress and remaining evaluation work. The notebook and the linked [original article](https://medium.com/@pratham-jaiswal/build-a-two-wheeler-traffic-rule-violation-detector-no-ml-dl-0da3ad626c7d) describe an earlier prototype and may not match the current dashboard pipeline.

[![Open historical notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pratham-jaiswal/two-wheeler-traffic-rule-violation/blob/main/main.ipynb)

## License

Project code is available under the [MIT License](LICENSE). Third-party datasets, models, services, and footage have their own licenses and terms.

## 💖 Support My Work

If this project was useful to you in any way, such as for a school or college project, capstone, personal use, or anything else, please consider supporting my work.

You can make a **one-time, non-subscription donation** by buying a post from my [Patreon collection](https://www.patreon.com/collection/1819237).

Your support helps me keep creating and sharing open-source projects like this. Thank you! 🙏

<a href="https://www.patreon.com/MaxxDevs"><img width="200px" src="https://res.cloudinary.com/dhzmockpa/image/upload/v1745678642/PATREON_Lockup_Horizontal_BLACK_RGB_rgl86v.svg" alt="Patreon" /></a>
