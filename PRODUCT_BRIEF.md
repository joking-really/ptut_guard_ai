# PRODUCT_BRIEF.md — PTUT Guard AI Demo Build

**Read this together with `RULES.md`. Read both fully before writing any code.**

---

## 1. Mission

Take the **existing, working** PTUT Guard AI codebase and make it demonstrate three defence-relevant
detection scenarios, live, using only a laptop's built-in front camera, with the heavy AI verification
running on a rented cloud GPU and a visible toggle to compare it against local CPU.

**This is not a new project.** The system already exists and works. Your job is to adapt, lighten and
harden it for a specific live demonstration. Every instinct to rebuild something "properly" is wrong here.

**Deadline: the demonstration is within hours.** Reliability beats completeness at every decision point.

---

## 2. What already exists (attached codebase)

| Module | Contents | Touch it? |
|---|---|---|
| `app.py` | Entrypoint: CUDA check → discovery → FastAPI + PyWebView | Minimal |
| `backend/main.py` | FastAPI app, WebSocket hubs `/ws` and `/ws/frames`, static mount | Additive only |
| `backend/database.py` | SQLAlchemy models: Camera, ROI, Incident, Setting | Additive only |
| `backend/routes.py` | REST: cameras, ROIs, incidents, clips, discovery | Additive only |
| `camera_engine/discovery.py` | ONVIF WS-Discovery + RTSP port scan | **Disable for demo** |
| `camera_engine/stream_manager.py` | Per-camera reader thread → 640×640 @ 5 FPS ring buffer | **Patch (Task A)** |
| `models/stage1_cv.py` | YOLO detection + ByteTrack tracking + head-yaw from pose | **Patch (Task C)** |
| `models/stage2_vlm.py` | SmolVLM-256M verification, structured JSON, CPU fallback | **Patch (Task E)** |
| `models/postprocess.py` | Confidence ≥0.45, NMS, label map, ghost filter | Leave alone |
| `services/rules_engine.py` | Occupancy / theft / zone triggers | **Extend (Task D)** |
| `services/alert_service.py` | WS broadcast + PNG clip + metadata.json | Additive only |
| `frontend/` | `index.html`, `styles.css`, `app.js`, `alert.wav` | **Extend (Task F)** |

**Before changing any file, read it.** The behaviour you need may already be implemented under a different
name than you expect.

---

## 3. Target architecture for the demo

```
  Laptop front camera (device 0)
            │
            ▼
  ┌───────────────────────────────┐
  │  Ingest  (stream_manager)     │   LOCAL — CPU
  │  416×416 @ 3 FPS, ring buffer │
  └───────────────┬───────────────┘
                  ▼
  ┌───────────────────────────────┐
  │  STAGE 1  (stage1_cv)         │   LOCAL — CPU, every frame
  │  YOLO nano + ByteTrack        │   tuned for recall
  │  → boxes, classes, track IDs  │
  └───────────────┬───────────────┘
                  ▼
  ┌───────────────────────────────┐
  │  RULES ENGINE                 │   LOCAL — pure logic, no ML
  │  zone / dwell / asset rules   │
  │  → raises CANDIDATE events    │
  └───────────────┬───────────────┘
                  ▼
  ┌───────────────────────────────┐
  │  STAGE 2  (stage2_vlm)        │   ◄── SWITCHABLE BACKEND
  │  SmolVLM-256M verification    │      "local"  = CPU  (~10–20 s)
  │  → {suspicious, category,     │      "cloud"  = Modal T4 (~1 s)
  │     confidence, reason}       │
  └───────────────┬───────────────┘
                  ▼
        CONFIRMED  →  alert + clip + DB record
        DISMISSED  →  logged to the "reviewed & dismissed" list
```

**The dismissed path is a hard requirement, not a nicety.** If rejected candidates are invisible, the
two-stage architecture — the entire technical contribution — is invisible to the audience.

---

## 4. THE THREE DEMO SCENARIOS

These are the deliverable. Each must work five times consecutively. Exact thresholds are given because
tuning by guesswork will consume the whole night.

### Scenario 1 — Restricted Zone Intrusion  **(MANDATORY — the anchor)**

> A person enters an area marked as forbidden. The system detects it, verifies it, and alerts with a reason.

| Property | Value |
|---|---|
| Detection class | `person` (COCO class 0) — YOLO's most reliable class |
| Confidence floor | 0.50 |
| Trigger geometry | **Bottom-centre of the bounding box** (approximates feet) inside the zone polygon |
| Debounce | Present in zone for **3 consecutive processed frames** (~1 s at 3 FPS) before raising a candidate |
| Cooldown | **25 s** per zone per track ID, to prevent alert spam |
| Zone size | Draw it **large** — 30–40% of the frame. Small zones plus bounding-box jitter cause flicker and misses |
| Severity | HIGH |
| Demo action | Walk into the marked area |

**Why bottom-centre, not centroid:** the centroid triggers as soon as a person leans in, which reads as a
false alarm to an observer. Feet-based triggering matches what a human would judge as "entered".

**Acceptance:** person enters → candidate raised within ~1 s → Stage 2 verdict → alert visible with written
reason, clip saved, DB row written. Five out of five.

---

### Scenario 2 — Asset Removal  **(MANDATORY — the differentiator)**

> A tracked item of equipment is taken from a protected area while a person is present. The system reports
> a theft event.

| Property | Value |
|---|---|
| Detection classes | `backpack` (24), `laptop` (63), `suitcase` (28), `bottle` (39) — pick whichever detects most reliably in the actual room |
| Confidence floor | 0.45 |
| Registration | Object must be detected in the asset zone for **5 consecutive frames** before it counts as present |
| Removal condition | Object absent for **7 consecutive frames** (~2.3 s at 3 FPS) |
| Person requirement | A `person` track must have been detected in or within ~50 px of the asset zone in the **last 5 s** |
| Cooldown | 30 s |
| Severity | HIGH |
| Demo action | Place a backpack in the marked area, let it register, then reach in and remove it |

**This is the fiddliest scenario and needs the most tuning time. Budget for it.**

Practical notes that decide whether it works:
- **Use a large, high-contrast object.** A backpack or laptop detects far more reliably at webcam distance than a phone.
- **Before tuning thresholds, run a live confidence readout** and check which objects in the actual demo room detect stably. Choose based on measurement, not assumption.
- The 7-frame absence window matters: too short and a hand passing over the object triggers a false theft; too long and the demo drags.
- Remove the object **completely out of frame, unhurriedly.** Partial occlusion is the main failure mode.
- The person requirement is what makes this "theft" rather than "object moved" — it is also what makes the VLM's reasoning sound intelligent.

**Acceptance:** object registers as present (visible state in UI) → removed → theft alert within ~3 s with
a reason referencing the person. Five out of five.

---

### Scenario 3 — Loitering / Sustained Presence  **(MANDATORY — nearly free)**

> A person remains inside a monitored area beyond a threshold, indicating reconnaissance or unauthorised
> lingering rather than transit.

| Property | Value |
|---|---|
| Detection class | `person` |
| Dwell threshold | **8 seconds** continuous presence by the same track ID |
| Timer source | Per-track accumulated time-in-zone, reset if the track is lost for >2 s |
| Cooldown | 30 s |
| Severity | MEDIUM |
| Demo action | Step into the zone and simply stand still |

This reuses Scenario 1's entire pipeline with a counter, so it is the cheapest scenario to add — and it
proves something important: that the system reasons over **time**, not just individual frames. That is what
distinguishes tracking from detection.

**Required UI element:** show the **dwell timer counting up live on the camera tile** (e.g. `Zone A · 5.2 s / 8 s`).
The audience watching a number climb and then the alert fire is far more compelling than an alert appearing
from nowhere. This single UI detail carries the scenario.

**Acceptance:** timer visibly accumulates → alert at 8 s → resets correctly when the person leaves. Five out of five.

---

### Scenario 4 — False-Alarm Suppression  **(NOT optional — this is the actual innovation)**

> Benign motion is flagged by Stage 1, examined by Stage 2, and correctly dismissed with a stated reason.

No new detection code is required — this uses the same zones. What *is* required is **surfacing dismissals in the UI.**

| Property | Value |
|---|---|
| Trigger | Any Stage 1 candidate that Stage 2 marks `suspicious: false` |
| UI requirement | A **"Reviewed & Dismissed"** list alongside the alert panel, showing thumbnail, timestamp and the model's stated reason for dismissal |
| Demo actions | Wave a hand through the zone edge; move a chair; let a shadow cross; toss a crumpled paper through |
| Counter | Display a running tally: `Candidates: 14 · Confirmed: 3 · Dismissed: 11` |

**Why this matters more than any other scenario:** the entire pitch is that single-stage detectors flood
operators with false alarms until the system gets switched off, and that a verification stage fixes it.
If dismissals are invisible, that claim is unverifiable and the audience just sees a normal alarm system.
The dismissal list *is* the evidence.

**Acceptance:** benign motion produces a dismissal entry with a sensible written reason, and the counters increment.

---

### Scenario 5 — Recorded Perimeter Footage  **(strongly recommended, low effort)**

Accept a local `.mp4` as a camera source, looping. Run one outdoor perimeter/car-park clip through the
identical pipeline as a second camera tile.

**Purpose:** the webcam proves the system is genuinely live; a webcam alone makes it look like a toy. The
recorded clip shows the realistic operational scenario. Together they close both credibility gaps. This is a
two-line change to the same code path as Task A.

---

## 5. Latency comparison — the funding argument

Applies to Scenario 1. Same event, same prompt, both backends, measured on screen.

| Backend | Expected | Shown in UI |
|---|---|---|
| `local` — SmolVLM on laptop CPU | 10–20 s | `local-cpu · 14,200 ms` |
| `cloud` — SmolVLM on Modal T4 (warm) | 1–1.5 s | `modal-t4 · 1,150 ms` |

Requirements:
- A visible header control: **`Verification: [ Local CPU ] [ Cloud GPU ]`**
- Switching takes effect on the next candidate, with **no restart**
- Every alert *and* every dismissal shows the backend used and the measured milliseconds
- Numbers must be large enough to read on a projector
- **Both backends must use a byte-identical prompt.** If prompts differ, the comparison is meaningless.

---

## 6. Build tasks

### Task A — Front camera and file sources
Patch `camera_engine/stream_manager.py` so a camera source may be:
- an integer device index (`0` → `cv2.VideoCapture(0)`) for the webcam
- a local file path (`.mp4`) with looping playback
- an RTSP URL (existing behaviour, unchanged)

Add a way to register cameras **without ONVIF discovery** — a seed script or an "Add local source" button.
Disable auto-discovery at startup so it cannot hang or crash when no cameras are found.

### Task B — Pre-cache models, verify offline
Trigger the YOLO and SmolVLM downloads now; record cache paths; **disconnect the network and confirm the app
still starts and Stage 1 still runs.** A failed download at startup in the meeting room ends the demonstration.

### Task C — Lighten Stage 1
Make configurable, do not delete existing code paths:
- Inference size **416×416** (fall back to 320×320 if the UI lags)
- Sampling **3 FPS**
- **Nano** YOLO weights
- **Disable pose / head-yaw** — a second model, expensive on CPU, irrelevant to this framing
- Keep ByteTrack (cheap, and Scenarios 2 and 3 depend on track IDs)

### Task D — Rules engine
Implement Scenarios 1–3 with the exact thresholds in Section 4, all as **config values in one place**, not
scattered literals. Zone kinds needed: `forbidden` (Scenarios 1, 3) and `asset` (Scenario 2).

### Task E — Stage 2 dual backend
See `RULES.md` §7 for the non-negotiables. Summary:
- Env var `PTUT_VLM_BACKEND` = `local` | `cloud`, overridable at runtime from the UI
- `verify(frames) -> dict` keeps its existing signature and return shape
- Cloud: one frame → JPEG q80 → base64 → POST, **10 s timeout**
- **Any** cloud failure → log and fall back to local automatically. Never hang, never crash
- Attach `backend` and `inference_ms` to every verdict
- Reduce the keyframe burst from 3 frames to 1 for both backends (config value; keep the multi-frame path)

### Task F — UI
- Backend toggle in the header
- Alert panel: category, timestamp, clip thumbnail, **written reason**, backend badge, latency
- **"Reviewed & Dismissed" list** (Scenario 4) — mandatory
- **Live dwell timer** on the tile (Scenario 3) — mandatory
- Asset-present indicator for the asset zone (Scenario 2)
- Candidate / confirmed / dismissed counters
- `verifying…` state while Stage 2 is in flight
- Cloud endpoint reachability indicator

### Task G — Modal service
New file `cloud/modal_vlm_service.py`. T4 GPU; model loaded once per container in an `@modal.enter()` hook;
weights cached on a Modal Volume; HTTP POST endpoint; returns the exact verdict schema plus server-side
timing; **one container kept warm** with a generous idle-scaledown window.

**Modal's decorator names have changed across versions** (`web_endpoint` → `fastapi_endpoint`,
`keep_warm` → `min_containers`, `container_idle_timeout` → `scaledown_window`). Check the installed
version's actual API. Do not trust any snippet, including one in this brief.

Also write `cloud/warm.py`: POST a dummy image every 20 s and print round-trip time. Run it 5 minutes before
the demonstration and leave it running.

### Task H — Launcher and backup
- `demo.bat` — activate venv, start app. One double-click, no typing.
- **Screen-record the full working scenario set the moment it works**, before any further improvement.

---

## 7. Configuration — single file, no scattered literals

```python
# config.py — every demo-tunable value lives here
INFER_SIZE            = 416      # 320 if UI lags
SAMPLE_FPS            = 3
YOLO_WEIGHTS          = "yolo11n.pt"
PERSON_CONF           = 0.50
ASSET_CONF            = 0.45
ENABLE_POSE           = False    # off for demo

ZONE_DEBOUNCE_FRAMES  = 3        # Scenario 1
ZONE_COOLDOWN_S       = 25

ASSET_REGISTER_FRAMES = 5        # Scenario 2
ASSET_ABSENT_FRAMES   = 7
ASSET_PERSON_WINDOW_S = 5
ASSET_PERSON_RADIUS_PX = 50
ASSET_COOLDOWN_S      = 30

DWELL_THRESHOLD_S     = 8.0      # Scenario 3
DWELL_TRACK_GRACE_S   = 2.0
DWELL_COOLDOWN_S      = 30

VLM_BACKEND           = "cloud"  # "local" | "cloud"
VLM_KEYFRAMES         = 1
VLM_CLOUD_TIMEOUT_S   = 10
VLM_ENDPOINT          = ""       # set after modal deploy
```

---

## 8. Acceptance — the whole demo, five consecutive clean runs

1. `demo.bat` starts the app from a cold terminal, no errors
2. Webcam tile shows live video with bounding boxes tracking a person
3. Draw a `forbidden` zone and an `asset` zone; save; both persist across a restart
4. **Scenario 1:** person enters → alert with written reason
5. **Scenario 3:** dwell timer visibly climbs → alert at 8 s
6. **Scenario 2:** backpack registers → removed → theft alert referencing the person
7. **Scenario 4:** benign motion → dismissal entry with reason; counters increment
8. Toggle to Local CPU, repeat Scenario 1, observe the slower latency figure
9. **Pull the network while in cloud mode** → automatic fallback to local, no crash
10. Recorded perimeter clip runs as a second tile through the same pipeline

---

## 9. Explicit non-goals — do NOT build these

- ONVIF discovery (no physical cameras exist)
- Multi-camera scaling beyond the webcam plus one recorded file
- Aerial or UAV ingest
- Jetson or edge deployment
- Authentication, user accounts, role management
- Accuracy benchmarking or mAP evaluation
- Docker, CI, or cloud deployment of the main app
- Any refactor, rename or architectural improvement
- Head-yaw, pose, or exam-invigilation features
- Model retraining or fine-tuning of any kind

If you find yourself building something not in Section 6, stop and re-read this list.

---

## 10. Report back with

1. Files changed, one line each, with the reason
2. **Measured Stage 2 latency: local CPU versus Modal T4** — the headline numbers for the presentation
3. End-to-end time from trigger to visible alert, per scenario, per backend
4. Which object class you selected for Scenario 2 and its measured detection confidence
5. Model cache paths and the deployed Modal endpoint URL
6. Every threshold you changed from Section 7 and the measurement that justified it
7. Anything that does not work, stated plainly and without softening
