# Coding Agent Brief — Webcam Demo (Time-Boxed)

**Paste this to your coding agent together with the full existing codebase.**
Do NOT give it the PRD/BRD — those are six-month governance documents and will cause scope explosion.

---

## Context

There is an existing, working Python application called **PTUT Guard AI** (codebase attached). It performs
two-stage AI threat detection on IP camera feeds:

- **Stage 1:** YOLO object detection + ByteTrack tracking on frames normalised to 640×640 @ 5 FPS
- **Stage 2:** SmolVLM-256M-Instruct verifies flagged candidates and returns JSON:
  `{"suspicious": bool, "category": str, "confidence": float, "reason": str}`
- **Rules engine:** operator-drawn polygon ROIs → occupancy, zone violation, asset removal
- **Dashboard:** FastAPI + WebSockets, live grid, ROI drawer, alert panel
- **Persistence:** SQLite + PNG clips + JSON sidecars
- Cameras are normally found via ONVIF WS-Discovery + RTSP port scan

It currently runs on **CPU only** (no GPU) and has been validated with 1–2 cameras.

## The ONLY objective

Make the existing application run on this Windows laptop and take its video from the **built-in webcam**,
so a person walking into a drawn zone triggers a verified alert on the dashboard.

**One camera. One zone. One alert with a written reason.** Nothing else.

## Hard constraints — read carefully

1. **Do NOT refactor, restructure, rename, or "clean up" anything.** This code works. Every change must be
   additive or a minimal patch. If you think something should be redesigned, say so in a comment and move on.
2. **Do NOT upgrade dependencies** unless something is genuinely broken. Pin what already works.
3. **Do NOT change the Stage 1 / Stage 2 model architecture or the JSON verdict schema.**
4. **Work on a branch.** Commit the untouched baseline first so it can be restored in one command.
5. **Time box: 2 hours.** If a task is not working after 20 minutes, implement the documented fallback and
   move on. A working narrow demo beats a broken complete one.
6. If you must choose between "more features" and "starts reliably every time", **always choose reliability.**

## Task 1 — Get the baseline running (do this first, change nothing)

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python app.py
```

Confirm: the app starts, the desktop window or browser opens, and no discovery crash occurs when zero
cameras are found. **Fix only what prevents startup.** Report what you had to change.

## Task 2 — Pre-cache the models (critical — do before anything else fails)

The first run downloads `yolov10n.pt` from GitHub and `SmolVLM-256M-Instruct` (~500 MB) from Hugging Face.

- Trigger both downloads now while the network is good
- Verify the local cache paths
- **Then disconnect the network entirely and confirm the app still starts and infers**

This is non-negotiable: the demo venue's network may be locked down, and a download failure at startup ends
the demonstration. Report the cache locations so they can be backed up.

## Task 3 — Add webcam as a video source

Preferred approach — minimal patch to `camera_engine/stream_manager.py`:

- Where it calls `cv2.VideoCapture(rtsp_url)`, allow the source to be an **integer device index**
- If the stored source string is `"0"` (or a value like `"webcam"`), pass `int(0)` to `cv2.VideoCapture`
- Everything downstream is unchanged — same capture object, same `.read()` loop, same ring buffer

Then provide a way to register this camera **without** ONVIF discovery: either a small seed script that
inserts one row into the Camera table with source `0`, or an "Add local camera" button on the dashboard.
Whichever is faster.

Keep the existing 640×640 normalisation. Reduce sampling to **2–3 FPS** if CPU load makes the UI sluggish.

**Fallback if the above fights you:** install MediaMTX and republish the webcam as RTSP so no code changes
at all are needed:

```powershell
ffmpeg -list_devices true -f dshow -i dummy     # get the exact camera name
.\mediamtx.exe
ffmpeg -f dshow -i video="<CAMERA NAME>" -c:v libx264 -preset ultrafast -tune zerolatency -f rtsp rtsp://127.0.0.1:8554/cam1
```

Then add `rtsp://127.0.0.1:8554/cam1` as a camera through the existing flow.

## Task 4 — Make Stage 2 fast enough to feel live

SmolVLM-256M on CPU is slow. Required changes:

- **Reduce the keyframe burst from 3 frames to 1** for demo purposes (make it a config value, do not delete
  the multi-frame code path)
- **Pre-warm the model at startup:** load it and run one dummy inference during boot, so the first real alert
  is not also the first model load
- Log the actual Stage 2 wall-clock time per invocation — this number is needed for the presentation
- Tune Stage 1 thresholds so Stage 2 is not invoked continuously

Target: an alert appears within roughly 5 seconds of the person entering the zone. If Stage 2 cannot get
under ~8 seconds, add a "verifying…" state to the alert panel so the UI visibly shows work in progress
rather than appearing frozen.

## Task 5 — Verify the demo scenario end to end

Run this exact sequence five times and confirm it works every time:

1. Start the app cleanly from a fresh terminal
2. The webcam tile appears and shows live video with bounding boxes on a person
3. Draw a polygon zone on the tile, label it, save it
4. A person walks into the zone
5. An alert appears in the panel containing: event type, timestamp, the clip, and **SmolVLM's written reason**
6. The incident is recorded in SQLite and the clip folder exists on disk

Then restart the app and confirm the saved zone persists.

## Task 6 — Produce a startup script and a fallback recording

- A single `demo.bat` that activates the venv and launches the app — one double-click, no typing
- **Record a screen capture of the full working scenario.** If anything fails live, this is played instead.
  Do this as soon as the scenario works, before attempting any further improvement.

## Report back with

1. Every file you changed and why (one line each)
2. Measured Stage 2 latency on CPU
3. Measured end-to-end time from zone entry to alert
4. Model cache locations
5. Anything that does not work, stated plainly — do not paper over a failure

---

## Priority order if you run out of time

| Priority | Item | Status if dropped |
|---|---|---|
| 1 | App starts reliably offline with models cached | Demo impossible without this |
| 2 | Webcam feed visible with live detection boxes | Demo impossible without this |
| 3 | Zone drawing + alert with written reason | This is the actual demonstration |
| 4 | Incident persistence visible | Nice to show, can be described instead |
| 5 | Stage 2 latency optimisation | Can be explained as a CPU limitation — it is the honest reason we need the GPU |
| 6 | Multiple simulated camera tiles | Drop without hesitation |

**If only items 1–3 work, the demonstration is a success.** That sequence proves ingest, detection,
tracking, zone logic, AI verification and audit trail — which is every claim being made to the approving
authority.
