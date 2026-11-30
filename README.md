# VioLane — Traffic Violation Detection

VioLane is a modular computer-vision system for detecting traffic violations, tracking vehicles and riders, localizing license plates, and reading plate numbers from video streams, uploaded clips, or still images.

It combines custom-trained YOLO detectors with COCO-pretrained zone engines, crop-only license plate OCR (PaddleOCR with EasyOCR fallback), SQLite violation logging, and three runtime interfaces: a **FastAPI web console**, a **Streamlit dashboard**, and an **OpenCV CLI runner**.

---

## Violation Rules & Capabilities

| Rule / Feature | Model Weights | How It Works | Default Fine (`config.py`) |
|---|---|---|---|
| **No-Helmet Riding** (`helmet`) | `models/helmet_best.pt` + `models/yolov8n.pt` | Locates bicycle/motorcycle carriers (`yolov8n.pt`), runs `helmet_best.pt` on expanded head/torso crops, and flags explicit no-helmet detections or riders missing a confident helmet across `HELMET_CONFIRM_FRAMES` (`3`). | ₹500 |
| **Triple-Seat Riding** (`triple`) | `models/triple.pt` | Associates detected `person` boxes to carrier two-wheelers using expanded bounding boxes and triggers after `TRIPLE_MIN_CONSECUTIVE_FRAMES` (`2`) when `>= 3` persons occupy one vehicle. | ₹1,000 |
| **Truck Restricted Hours** (`truck_restricted`) | `models/truck.pt` | Detects heavy vehicles (`dump`, `mixed`, `rmc truck`, `truck`; excludes `car` and `number_plate`) and flags violations inside the half-open `[start, end)` hour window. Outside the window, tracking and plate OCR continue without flagging. | ₹2,000 |
| **License Plate Localization & OCR** (`plate_ocr`) | `models/plate_best.pt` + PaddleOCR / EasyOCR | Detects plates (optionally inside vehicle/truck ROIs for higher crop resolution). OCR runs **only on cropped plate regions**—never the full frame—with two-phase deferred batch OCR (`PLATE_OCR_DEFERRED = True`) and Indian plate formatting (`PLATE_OCR_INDIAN_STYLE = True`). | — |
| **Red-Light Violation** (`red_light`) | `models/yolov10s.pt` | Tracks traffic-signal state inside `signal_roi` (HSV + BGR dominance classification with EMA smoothing) and flags vehicles crossing `violation_rois` while the signal is red (`RED_LIGHT_GRACE_FRAMES = 6`). | ₹1,000 |
| **No-Parking Zone** (`no_parking`) | `models/yolov8n.pt` | Tracks vehicles (`car`, `motorcycle`, `bus`, `truck`) inside a user-defined `no_parking_zone` and triggers once a vehicle stays within `15 px` movement for at least `5.0 s`. | ₹500 |
| **Vehicle Overlay** | `models/yolov8n.pt` | Optional ByteTrack overlay (`VEHICLE_OVERLAY = True`) annotating `Bicycle`, `Car`, `Motorcycle`, `Bus`, and `Truck` track IDs. | — |

---

## Repository Structure

```text
Traffic-Violation-Detection/
├── app/                         # FastAPI routers, SQLite store, and pipeline orchestration
│   ├── db.py                    # SQLite persistence layer (violations.db)
│   ├── media.py                 # JPEG/data-URI encoding and run summary builder
│   ├── pipeline_factory.py      # Rule expansion, pipeline builder, SSE serializer
│   ├── routes_catalog.py        # GET /api/catalog
│   ├── routes_media.py          # Upload staging, OpenCV ROI trigger, MP4 download
│   ├── routes_pages.py          # GET / and GET /dashboard
│   ├── routes_run.py            # POST /api/run-stream (SSE) and POST /api/run
│   ├── routes_violations.py     # GET /api/violations
│   └── runtime.py               # Shared in-memory JOBS / STAGED stores and templates
├── config/
│   └── red_light/
│       ├── coco.txt             # COCO class labels for the red-light engine
│       └── roi_config.json      # Default signal & violation ROIs for standalone runner
├── models/                      # YOLO .pt checkpoints
│   ├── helmet_best.pt
│   ├── plate_best.pt
│   ├── triple.pt
│   ├── truck.pt
│   ├── yolov8n.pt
│   └── yolov10s.pt
├── modules/
│   ├── no_parking/
│   │   └── engine.py            # NoParkingEngine (zone dwell violation logic)
│   └── red_light/
│       ├── dashboard.py         # On-frame OpenCV HUD for standalone red-light runner
│       ├── plate_reader.py      # Standalone red-light plate helper
│       ├── pmain1.py            # Standalone red-light runner
│       ├── red_light_engine.py  # RedLightPipelineEngine used by TrafficPipeline
│       ├── roi_cli.py           # CLI subprocess for drawing signal/violation/no-parking ROIs
│       ├── roi_selector.py      # Interactive OpenCV ROI polygon/rectangle selector
│       ├── test1.py             # Signal lamp red/green HSV + BGR dominance detector
│       └── tracker.py           # Centroid tracker for zone engines
├── reports/
│   ├── ACCURACY.md              # Evaluation methodology, metrics, and limitations
│   ├── build_accuracy_report.py # Script to extract metrics and charts from .pt weights
│   ├── model_metrics.csv        # Generated metrics table (CSV)
│   ├── model_metrics.md         # Generated metrics table (Markdown)
│   ├── detection_metrics_bar.png
│   └── training_curves_map50.png
├── static/                      # CSS & JS assets for the FastAPI web UIs
├── templates/
│   ├── violane.html             # 4-step interactive VioLane web console (/)
│   └── dashboard.html           # Violation history console (/dashboard)
├── utils/
│   ├── detectors.py             # MultiModelDetector & plate-crop inference
│   ├── events.py                # Snapshot deduplication and zone event normalization
│   ├── faststart.py             # Pure-Python MP4 moov-atom relocator for web playback
│   ├── logging_config.py        # Logger setup
│   ├── pipeline.py              # Core TrafficPipeline frame processor
│   ├── plate_ocr.py             # PaddleOCR / EasyOCR / LPRNet crop recognition
│   ├── plate_track_ocr.py       # Temporal PlateOCRGate tracker & voting
│   ├── roi_launcher.py          # Session ROI persistence & subprocess launcher
│   ├── rule_validation.py       # Model/rule dependency & ROI validation
│   ├── streamlit_helpers.py     # Streamlit wizard & live playback UI helpers
│   ├── tracker.py               # CentroidTracker
│   ├── ui_common.py             # Catalog filtering & capture helpers
│   ├── video_decode.py          # Shared video/image decoder, MP4 writer, deferred OCR
│   └── violations.py            # Helmet, triple-seat, and restricted-hours rule logic
├── config.py                    # Central configuration (models, OCR, rules, UI, fines)
├── dashboard.py                 # Streamlit dashboard entrypoint
├── main.py                      # OpenCV CLI runner entrypoint
├── web_app.py                   # FastAPI application entrypoint
└── requirements.txt             # Python dependencies
```

---

## Setup & Installation

### 1. Create a virtual environment and install dependencies

```bash
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Install required packages:

```bash
pip install -r requirements.txt
```

### 2. Model Weights

Place or keep the YOLO weights in `models/`:

- `truck.pt`
- `triple.pt`
- `helmet_best.pt`
- `plate_best.pt`
- `yolov8n.pt`
- `yolov10s.pt`

All 6 checkpoints are already tracked in `models/` in this repository. Only selected detectors are loaded into memory per run.

### 3. Compute Device Selection

By default, `config.py` automatically picks the fastest available PyTorch backend in the order **CUDA (`"0"`) → Apple Silicon (`"mps"`) → CPU (`"cpu"`)**. You can override this with the `VIOLANE_DEVICE` environment variable:

```bash
# Examples
VIOLANE_DEVICE=cpu python main.py --source traffic.mp4
VIOLANE_DEVICE=0 uvicorn web_app:app --host 127.0.0.1 --port 8765
```

---

## Running VioLane

### Option 1 — FastAPI Web Console (`web_app.py`)

Supports **all 4 model detectors and both ROI zone rules** (`red_light`, `no_parking`), live Server-Sent Events (SSE) preview, annotated MP4 download, and SQLite violation history.

```bash
uvicorn web_app:app --reload --host 127.0.0.1 --port 8765
```

Open in your browser:

- **Analysis Console:** `http://127.0.0.1:8765/`
  - 4-step workflow: **1. Source** (video or still image) → **2. Stack** (select YOLO models & zone rules) → **3. Run** (configure truck hours and draw ROIs via OpenCV window if `red_light` or `no_parking` is selected) → **4. Report** (live annotated stream, violation screenshots, plate reads, and MP4 download).
- **Stored Violations Dashboard:** `http://127.0.0.1:8765/dashboard`
  - Queries `violations.db` via `/api/violations` with violation-type filtering and fine totals.

> **Note on ROI Configuration:** Selecting **Red light** or **No parking** in the web console invokes `modules.red_light.roi_cli`, which opens an OpenCV GUI window on the host machine running the server to draw the signal, stop-line, or no-parking zone.

---

### Option 2 — Streamlit Dashboard (`dashboard.py`)

Provides a guided 3-step UI for the model-catalog detectors (`truck`, `triple`, `helmet`, `plate`) with live frame playback, evidence thumbnail strips, plate captures, and optional annotated MP4 export.

```bash
streamlit run dashboard.py
```

Open `http://localhost:8501`. Upload limits (1024 MB) and rerun settings are preconfigured in `.streamlit/config.toml`.

---

### Option 3 — OpenCV Desktop CLI (`main.py`)

Runs `TrafficPipeline` directly in an OpenCV window on a webcam, video file, or static image:

```bash
# Default webcam (config.VIDEO_SOURCE = 0)
python main.py

# Specific webcam index
python main.py --source 0

# Video file with width capped at 1280px
python main.py --source path/to/video.mp4 --max-width 1280

# Specific models only (ids: truck, triple, helmet, plate)
python main.py --source path/to/video.mp4 --models helmet plate

# Still image
python main.py --source path/to/image.jpg --models triple helmet plate
```

**CLI Flags:**
- `--source`: Webcam index (`0`, `1`, …) or path to video/image (default: `config.VIDEO_SOURCE`).
- `--max-width`: Downscale frames wider than N pixels (`1280` by default; `0` disables resizing).
- `--max-frames`: Stop after N frames (`0` runs until completion or quit).
- `--models`: Space-separated catalog IDs (`truck`, `triple`, `helmet`, `plate`). Omit to load all configured `MODEL_PATHS` plus `plate`.

Press `q` to quit video playback (any key closes a still-image window).

---

### Option 4 — Standalone Red-Light Runner & ROI CLI

Run the standalone red-light monitor (`modules/red_light/pmain1.py`):

```bash
python -m modules.red_light.pmain1
```

Keyboard controls while running: `U` / `D` / `L` / `R` to filter movement direction, `N` for no direction filter, `Q` to quit. Runtime tuning environment variables include `TRACK_DIRECTION`, `VEHICLE_YOLO_CONF`, `MIN_ROI_BOX_OVERLAP`, `RED_LIGHT_GRACE_FRAMES`, `SHOW_DASHBOARD`, `HEADLESS_DEBUG`, and `HEADLESS_MAX_FRAMES`.

To draw or update ROIs manually from the CLI:

```bash
python -m modules.red_light.roi_cli --video path/to/video.mp4 --mode signal --out roi.json
python -m modules.red_light.roi_cli --video path/to/video.mp4 --mode violation --out roi.json
python -m modules.red_light.roi_cli --video path/to/video.mp4 --mode no_parking --out roi.json
```

---

## FastAPI Endpoints

| Method & Path | Purpose |
|---|---|
| `GET /` | VioLane 4-step interactive analysis console (`templates/violane.html`) |
| `GET /dashboard` | Stored violations dashboard (`templates/dashboard.html`) |
| `GET /api/catalog` | Returns available YOLO models (with weight readiness) and zone rules |
| `POST /api/stage-upload` | Uploads and stages media; returns `session_id` and preview image |
| `GET /api/roi/{session_id}` | Checks configured ROI status (`signal_roi`, `violation_rois`, `no_parking_zone`) |
| `POST /api/roi/configure` | Launches OpenCV ROI selector for `signal`, `violation`, or `no_parking` |
| `POST /api/run-stream` | Runs analysis and streams frames, detections, plates, and violations over SSE |
| `POST /api/run` | Runs synchronous one-shot analysis and returns summary JSON |
| `GET /api/download/{job_id}` | Downloads the annotated output video (`violane_annotated.mp4`) |
| `GET /api/violations` | Lists persisted violations from `violations.db` (`?type=...&limit=...`) |

---

## Configuration (`config.py`)

Most system behavior can be tuned in `config.py`:

- **Detection & Inference:** `YOLO_IMGSZ` (`416`), `YOLO_PLATE_IMGSZ` (`640`), `YOLO_HALF_PRECISION` (`True` on CUDA), `VEHICLE_OVERLAY` (`True`).
- **Plate OCR:** `PLATE_OCR_ENGINE` (`"paddle"` by default, with `PLATE_OCR_FALLBACK_TO_EASYOCR = True`), `PLATE_OCR_DEFERRED` (`True` for batch OCR on the sharpest crop per track after decoding), `PLATE_VEHICLE_CROP` (`True`), `PLATE_OCR_INDIAN_STYLE` (`True`).
- **Helmet Rules:** `HELMET_CROP_DETECTION` (`True`), `HELMET_ABSENCE_RULE` (`True`), `HELMET_CROP_PRESENT_CONF` (`0.62`), `HELMET_CONFIRM_FRAMES` (`3`).
- **Triple-Seat Rules:** `TRIPLE_MIN_PERSONS_ON_MOTORCYCLE` (`3`), `TRIPLE_MIN_CONFIDENCE` (`0.35`), `TRIPLE_MIN_CONSECUTIVE_FRAMES` (`2`).
- **Truck Restricted Window:** `TRUCK_VIOLATIONS_ACTIVE_START_HOUR` (`6`), `TRUCK_VIOLATIONS_ACTIVE_END_HOUR` (`22`), `TRUCK_RULES_TIMEZONE` (`None` = system local time; e.g. `"Asia/Kolkata"`).
- **Zone Engines:** `RED_LIGHT_VEHICLE_CONF` (`0.22`), `RED_LIGHT_GRACE_FRAMES` (`6`), `NO_PARKING_MIN_STAND_SEC` (`5.0`), `NO_PARKING_MAX_MOVE_PX` (`15`).
- **Fines (INR):** `FINE_AMOUNTS` (`red light`: 1000, `parking`: 500, `helmet`: 500, `triple`: 1000, `truck`: 2000; `FINE_DEFAULT`: 500).

---

## Model Evaluation

Best-epoch validation metrics embedded in the custom YOLO `.pt` checkpoints (plus published COCO `val2017` benchmarks for off-the-shelf backbones):

| Model | Weights | Used For | Precision | Recall | mAP@50 | mAP@50-95 | Source |
|---|---|---|---|---|---|---|---|
| Truck detector | `truck.pt` | Truck restricted-hours | 0.959 | 0.775 | 0.913 | 0.773 | Trained val split |
| Number-plate detector | `plate_best.pt` | Plate localization (for OCR) | 0.981 | 0.979 | 0.989 | 0.794 | Trained val split |
| Helmet detector | `helmet_best.pt` | No-helmet rule | 0.813 | 0.777 | 0.841 | 0.364 | Trained val split |
| Triple-seat detector | `triple.pt` | Triple-riding rule | 0.407 | 0.571 | 0.451 | 0.191 | Trained val split |
| YOLOv10-S | `yolov10s.pt` | Red-light engine | — | — | — | 0.463 | COCO benchmark (published) |
| YOLOv8-n | `yolov8n.pt` | No-parking + vehicle/rider scoping | — | — | — | 0.373 | COCO benchmark (published) |

See [reports/ACCURACY.md](reports/ACCURACY.md) for methodology, training convergence plots, and discussion. To regenerate the metrics table and charts (requires `matplotlib`):

```bash
python reports/build_accuracy_report.py
```

---

## Runtime Artifacts

Running the tools may create local working artifacts (already excluded in `.gitignore`):

- `violations.db` — SQLite database storing violation events logged by `web_app.py`.
- `config/roi/sessions/` — Per-session ROI JSON files created during web console runs.
- `saved_images/` — Evidence images saved by the red-light engine.
- `vlstage_*/` and `vljob_*/` — Temporary upload and output video directories.
