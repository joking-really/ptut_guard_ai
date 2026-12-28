# PTUT Guard AI — Campus Surveillance System

**A production-grade, local, AI-powered campus surveillance application.**
Built with Python + React-like vanilla JS frontend (via PyWebView desktop window).
Runs entirely on Windows — no cloud, no data leaves your machine.

---

## What it does

- **Auto-discovers** IP cameras on your LAN via ONVIF (UDP 3702) + RTSP port scan (554)
- **Downscales** every stream to 640×640 @ 5 FPS to keep GPU RAM tiny
- **Stage 1 (Fast CV):** YOLOv10/11 + ByteTrack — detects people, phones, laptops, backpacks; tracks with stable IDs; computes head yaw from pose keypoints
- **Stage 2 (VLM Verification):** Only when Stage 1 flags an anomaly — SmolVLM-256M-Instruct inspects a 3-second keyframe burst and returns structured JSON: `{"suspicious": true, "category": "cheating|theft|unauthorized", "confidence": 0.87, "reason": "..."}`
- **Rules engine:**
  - **Occupancy** — people inside user-drawn polygon ROIs (rooms, labs)
  - **Lab theft** — asset (laptop/monitor/backpack) disappears while a person is nearby
  - **Exam cheating** — sustained head turn > 45° for 4 s, phone on desk, paper exchange
  - **Unauthorized** — person enters a forbidden zone
- **Real-time dashboard** (FastAPI + WebSockets + vanilla JS):
  - Live grid with bounding boxes + occupancy counters
  - Discovery modal → one-click “Connect All”
  - Interactive ROI drawer (room / asset / forbidden polygons)
  - Alert panel with popups, sound, and SmolVLM reasoning logs
- **Incident persistence** — SQLite DB + PNG clip folders + JSON sidecars
- **Packaging** — `build_exe.py` generates a PyInstaller spec + runs it → standalone `.exe`

---

## Quick Start (copy-paste to a fresh Windows laptop)

### 1. Prerequisites

| Requirement | Details |
|-------------|---------|
| **OS** | Windows 10 / 11 (64-bit) |
| **Python** | **3.10 – 3.12** recommended (3.13 *may* work but Torch wheels are less tested). Install from python.org → “Add to PATH”. |
| **NVIDIA GPU** (optional) | CUDA 12.x driver + CUDA Toolkit 12.x for GPU inference. CPU fallback works but is slower. |
| **Network** | Camera(s) on same LAN. Multicast (UDP 3702) + outbound TCP 554 must not be blocked by firewall. |
| **Disk** | ~3 GB free for deps + models + clips. |

### 2. Copy the Project

Create a folder, e.g. `C:\PTUT-Guard-AI\`, and **copy every file/folder exactly** preserving the tree:

```
PTUT-Guard-AI/
├── app.py
├── requirements.txt
├── run.bat
├── install.bat
├── backend/
│   ├── __init__.py
│   ├── database.py
│   ├── main.py
│   └── routes.py
├── camera_engine/
│   ├── __init__.py
│   ├── discovery.py
│   └── stream_manager.py
├── models/
│   ├── __init__.py
│   ├── postprocess.py
│   ├── stage1_cv.py
│   └── stage2_vlm.py
├── services/
│   ├── __init__.py
│   ├── alert_service.py
│   └── rules_engine.py
├── frontend/
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── alert.wav
└── installer/
    └── build_exe.py
```

> **Skip** `__pycache__/`, `.spec`, `data/`, `ptut_run*.log` — they’re runtime artefacts.

### 3. Install Dependencies

Open **PowerShell** in the project root (`C:\PTUT-Guard-AI`) and run:

```powershell
.\install.bat
```

or manually:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` pulls:

- `torch`, `torchvision` (CUDA build if GPU present)
- `ultralytics` (YOLO)
- `onnxruntime-gpu` (or `onnxruntime` for CPU)
- `transformers`, `accelerate`, `safetensors`, `sentencepiece`, `bitsandbytes`
- `fastapi`, `uvicorn`, `websockets`, `sqlalchemy`, `aiosqlite`, `pydantic`
- `opencv-python`, `numpy`, `pillow`
- `ws-discovery`, `onvif-zeep` (ONVIF)
- `pywebview` (desktop window)
- `pyinstaller` (for .exe builds)

**First run note:** `yolov10n.pt` and `SmolVLM-256M-Instruct` download automatically from GitHub / Hugging Face when the pipeline starts (needs internet once). After that it’s fully offline.

### 4. Run the App

```powershell
.\run.bat
```

or manually:

```powershell
.\.venv\Scripts\activate
python app.py
```

**What happens:**
1. Console shows CUDA status and auto-discovery progress.
2. A native desktop window opens at `http://127.0.0.1:8000`.
3. The **Discovery Modal** appears — click **Auto-Discover Cameras** (or it auto-runs in background).
4. Tick the cameras you want → **Connect All**.
5. Live tiles appear. Click **Draw ROI** to paint polygons (Room / Asset / Forbidden) on any tile.
6. Alerts pop up in the right panel + toast + sound when rules fire; SmolVLM verdict is shown.

---

## Configuration (Environment Variables)

| Variable | Default | Purpose |
|----------|---------|---------|
| `PTUT_PORT` | `8000` | FastAPI listen port |
| `PTUT_YOLO` | `yolov10n.pt` | Path/URL to YOLO weights (ultralytics auto-downloads if missing) |
| `PTUT_VLM` | `HuggingFaceTB/SmolVLM-256M-Instruct` | HF model ID or local dir for SmolVLM |
| `PTUT_SUBNET` | auto-detected /24 | Subnet for RTSP scan (e.g. `192.168.10.0/24`) |

Set before launch:
```powershell
$env:PTUT_PORT=9000
$env:PTUT_SUBNET="192.168.10.0/24"
.\run.bat
```

---

## Dashboard Walkthrough

| Panel | Action |
|-------|--------|
| **Top bar** | “Auto-Discover Cameras” — runs ONVIF + RTSP scan. “Draw ROI” — opens polygon canvas. Speaker icon toggles alert sound. |
| **Live grid** | Each tile = one camera. Green badge = streaming. Count = people in ROIs. |
| **ROI drawer** | Select camera → choose kind (Room / Asset / Forbidden) → label → click vertices on the canvas → double-click to finish → “Save Zone”. Zones persist in SQLite and survive restarts. |
| **Alert panel** | Every validated incident: kind badge, camera IP, human reason, SmolVLM JSON log, clip folder link. Click the clip folder to replay frames. |
| **Toast notifications** | Brief pop-up bottom-right with sound for each new incident. |

---

## Building a Standalone `.exe` (optional)

> **No pre-built .exe is included.** Building one requires the full dev environment (Torch CUDA, transformers, etc.) on the *build machine*. The resulting folder is **large** (3–8 GB) because PyInstaller bundles Torch, CUDA DLLs, transformers, model weights, and the frontend.

If you still want an `.exe`:

```powershell
.\.venv\Scripts\activate
python installer\build_exe.py --onefile    # single-file EXE (slow startup, huge)
# or
python installer\build_exe.py              # onedir (faster, dist/PTUTGuardAI/ folder)
```

- `--vlm <dir>` and `--yolo <file>` let you point at local model dirs.
- Output appears in `dist/PTUTGuardAI.exe` (onefile) or `dist/PTUTGuardAI/` (onedir).
- Run the exe **from its folder** (needs `data/`, `frontend/` nearby if onedir).

**Recommendation:** For daily use, just run `python app.py` from the venv. It’s lighter, starts faster, and updates are trivial.

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| **No cameras found** | Ensure cameras are on same VLAN; firewall allows UDP 3702 multicast & TCP 554; try `$env:PTUT_SUBNET="10.0.0.0/24"` if your LAN uses 10.x. |
| **Stream tile stays black / “cannot open”** | Wrong RTSP URL. Edit the camera in DB (or re-discover). Common paths: `/stream1`, `/cam/realmonitor?channel=1&subtype=0`, `/onvif1`. |
| **CUDA out of memory** | Stage 2 already caps at 1.5 GB. Close other GPU apps. Or set `PTUT_VLM` to a smaller quantized model. |
| **“torch/ultralytics unavailable”** | `pip install torch torchvision ultralytics --index-url https://download.pytorch.org/whl/cu121` (match your CUDA). |
| **WebView window doesn’t open** | Falls back to default browser automatically. If even that fails, open `http://127.0.0.1:8000` manually. |
| **DB locked / “sqlite3.OperationalError”** | Only one instance at a time. Kill stale `python.exe` processes. |
| **Sound doesn’t play** | Ensure `frontend/alert.wav` copied. Click speaker icon once (browser autoplay policy). |

---

## Project Structure Deep-Dive

```
PTUT-Guard-AI/
├── app.py                  # Entrypoint: CUDA check → discovery → FastAPI + WebView
├── requirements.txt        # All pip dependencies
├── run.bat / install.bat   # Convenience launchers
├── backend/
│   ├── main.py             # FastAPI + WebSocket hubs (/ws, /ws/frames) + static mount
│   ├── database.py         # SQLAlchemy models: Camera, ROI, Incident, Setting
│   ├── routes.py           # REST: cameras, ROIs, incidents, clips, discovery
│   └── __init__.py
├── camera_engine/
│   ├── discovery.py        # ONVIF WS-Discovery + multi-threaded RTSP scanner
│   ├── stream_manager.py   # Per-camera reader thread → 640×640 @ 5 FPS ring buffer
│   └── __init__.py
├── models/
│   ├── postprocess.py      # BeyondShield: conf≥0.45, NMS, label map, ghost filter
│   ├── stage1_cv.py        # YOLO + ByteTrack (SORT) + head-yaw from pose
│   ├── stage2_vlm.py       # SmolVLM-256M bfloat16/float16, structured JSON, CPU fallback
│   └── __init__.py
├── services/
│   ├── rules_engine.py     # Occupancy / theft / cheating / unauthorized triggers
│   ├── alert_service.py    # WS broadcast + PNG clip + metadata.json logging
│   └── __init__.py
├── frontend/
│   ├── index.html          # Dashboard layout (grid, modal, ROI canvas, alerts)
│   ├── styles.css          # Dark theme, responsive grid, toast animations
│   ├── app.js              # WS renderer, ROI drawing, toast/sound, discovery flow
│   └── alert.wav           # Short notification beep
└── installer/
    └── build_exe.py        # PyInstaller spec generator + runner
```

---

## License

Internal / research use. No warranty. Camera streams and detected data stay on your machine.

---

## Support

For issues, check the console logs first. Most problems are network/firewall or missing model downloads on first run.