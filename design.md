# DESIGN.md — Technical Design, PTUT Guard AI Demo Build

**Document set:** `PRODUCT_BRIEF.md` (what and why) · `DESIGN.md` (how it is built) · `RULES.md` (how to work)
**Read all three before writing code.** This document is the implementation specification.

---

## 1. Design principles for this build

1. **Extend, never replace.** Every new capability is a new function, a new branch, or a new config key.
2. **One source of truth per concept.** The Stage 2 prompt exists once. Thresholds exist once, in `config.py`.
3. **Deterministic logic outside the models.** All three scenarios are pure state machines over detections. No ML judgement in the rules layer — that keeps them debuggable under time pressure.
4. **Every state visible.** If the rules engine is tracking something, the UI shows it. A presenter who cannot see internal state cannot recover when a scenario misfires live.
5. **Fail to the working path.** Cloud degrades to local. Verification failure degrades to a safe verdict. Nothing hangs.

---

## 2. Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                      LOCAL — laptop, CPU                             │
│                                                                      │
│  Source(s)                                                           │
│   ├─ device 0  (front camera)          ── NEW                        │
│   ├─ file.mp4  (looping perimeter)     ── NEW                        │
│   └─ rtsp://…  (existing, unused today)                              │
│         │                                                            │
│         ▼                                                            │
│  stream_manager  ── reader thread per source                         │
│   normalise → 416×416, sample → 3 FPS, ring buffer                   │
│         │                                                            │
│         ▼                                                            │
│  stage1_cv       ── YOLO nano + ByteTrack   (pose DISABLED)          │
│   → Detection[]  {cls, conf, bbox, track_id}                         │
│         │                                                            │
│         ▼                                                            │
│  rules_engine    ── pure state machines, no ML                       │
│   S1 zone intrusion │ S2 asset removal │ S3 dwell                    │
│   → Candidate  {type, zone, track, frame, severity}                  │
│         │                                                            │
│         ▼                                                            │
│  stage2_vlm.verify(frames)  ◄── BACKEND SWITCH ──┐                   │
│         │                                        │                   │
│         │  local: SmolVLM on CPU (~10–20 s)      │                   │
│         │  cloud: HTTPS POST ────────────────────┼──► Modal T4       │
│         │                                        │    (~1–1.5 s)     │
│         ▼                                        │                   │
│   Verdict {suspicious, category, confidence,     │                   │
│            reason, backend, inference_ms}        │                   │
│         │                                                            │
│    ┌────┴─────┐                                                      │
│    ▼          ▼                                                      │
│ CONFIRMED  DISMISSED                                                 │
│  alert +    "Reviewed & Dismissed" list                              │
│  clip + DB  + DB row (dismissed=1)                                   │
│         │                                                            │
│         ▼                                                            │
│  alert_service → WebSocket → frontend                                │
└──────────────────────────────────────────────────────────────────────┘
```

**Threading model (unchanged from baseline, stated for clarity):** one reader thread per source; Stage 1 runs
in the processing loop; **Stage 2 must run off the frame loop** (worker thread or task queue) so a 15-second
local verification never stalls ingest or the dashboard. If the baseline already does this, leave it. If it
does not, wrap the Stage 2 call in a single worker thread with a bounded queue (maxsize 4, drop oldest).

---

## 3. Data model

### 3.1 Existing tables — additive columns only

`Incident` gains these nullable columns (safe `ALTER TABLE … ADD COLUMN` on SQLite):

| Column | Type | Purpose |
|---|---|---|
| `backend` | TEXT | `local-cpu` or `modal-t4` |
| `inference_ms` | INTEGER | Measured Stage 2 time |
| `dismissed` | INTEGER (0/1) | 1 when Stage 2 returned `suspicious: false` |
| `event_type` | TEXT | `zone_intrusion` \| `asset_removal` \| `loitering` |
| `fell_back` | INTEGER (0/1) | 1 when cloud failed and local was used |

`reason` and `category` are assumed to exist. **Verify by reading `backend/database.py` before adding.**

`Camera` — confirm the source column is TEXT. If it is typed as a URL/string it already accepts `"0"` and a
file path with no schema change.

`ROI` — confirm `kind` accepts `forbidden` and `asset`. The baseline uses room/asset/forbidden, so this
should need nothing.

### 3.2 In-memory state (not persisted)

```python
@dataclass
class ZoneTrackState:          # Scenario 1 + 3, keyed (zone_id, track_id)
    inside_frames: int = 0
    dwell_start_ts: float | None = None
    dwell_last_seen_ts: float = 0.0
    dwell_alerted: bool = False
    last_alert_ts: float = 0.0

@dataclass
class AssetZoneState:          # Scenario 2, keyed zone_id
    present_frames: int = 0
    absent_frames: int = 0
    registered: bool = False
    registered_class: str | None = None
    last_person_near_ts: float = 0.0
    last_alert_ts: float = 0.0
```

Stale `ZoneTrackState` entries are purged when a track has not been seen for 10 s, to bound memory.

---

## 4. Rules engine — exact algorithms

All three run once per processed frame, in this order. `now` is a single timestamp captured at frame start so
all rules agree on time.

### 4.1 Geometry helpers

```python
def foot_point(bbox) -> tuple[float, float]:
    """Bottom-centre of the box — approximates where a person is standing."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, y2)

def point_in_polygon(pt, polygon) -> bool:
    """Ray casting. cv2.pointPolygonTest is acceptable and already available."""

def box_centre(bbox) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

def dist_point_to_polygon(pt, polygon) -> float:
    """0.0 if inside. Used for the person-proximity test in Scenario 2."""
```

**Why `foot_point` for people and `box_centre` for assets:** a person is judged to have entered where they
are standing, so the box bottom is correct. An asset sits *within* the zone, so its centre is correct. Using
one rule for both produces early triggers on people and missed registration on assets.

### 4.2 Scenario 1 — Zone Intrusion

```
for det in detections where det.cls == PERSON and det.conf >= PERSON_CONF:
    fp = foot_point(det.bbox)
    for zone in zones where zone.kind == 'forbidden':
        st = state[(zone.id, det.track_id)]
        if point_in_polygon(fp, zone.polygon):
            st.inside_frames += 1
            if (st.inside_frames >= ZONE_DEBOUNCE_FRAMES
                    and now - st.last_alert_ts >= ZONE_COOLDOWN_S):
                emit_candidate(
                    event_type='zone_intrusion', zone=zone, track=det,
                    severity='HIGH', frame=current_frame)
                st.last_alert_ts = now
        else:
            st.inside_frames = 0
```

`ZONE_DEBOUNCE_FRAMES = 3` at 3 FPS ≈ 1 s. This is what removes bounding-box-jitter false triggers on the
zone boundary; do not set it to 1.

### 4.3 Scenario 3 — Dwell / Loitering

Runs inside the same person loop as 4.2, sharing `ZoneTrackState`.

```
if point_in_polygon(fp, zone.polygon):
    # (re)start the timer if this is a fresh entry or the track was lost past grace
    if st.dwell_start_ts is None or now - st.dwell_last_seen_ts > DWELL_TRACK_GRACE_S:
        st.dwell_start_ts = now
        st.dwell_alerted = False
    st.dwell_last_seen_ts = now
    dwell = now - st.dwell_start_ts

    publish_dwell_progress(zone.id, det.track_id, dwell, DWELL_THRESHOLD_S)   # live UI timer

    if (dwell >= DWELL_THRESHOLD_S and not st.dwell_alerted
            and now - st.last_alert_ts >= DWELL_COOLDOWN_S):
        emit_candidate(event_type='loitering', zone=zone, track=det,
                       severity='MEDIUM', frame=current_frame,
                       extra={'dwell_s': round(dwell, 1)})
        st.dwell_alerted = True
        st.last_alert_ts = now
else:
    if st.dwell_start_ts is not None and now - st.dwell_last_seen_ts > DWELL_TRACK_GRACE_S:
        st.dwell_start_ts = None
        st.dwell_alerted = False
        publish_dwell_progress(zone.id, det.track_id, 0.0, DWELL_THRESHOLD_S)  # clear UI
```

The `DWELL_TRACK_GRACE_S = 2.0` window is essential: ByteTrack briefly drops or re-IDs tracks, and without
grace the timer resets constantly and the scenario never fires.

`publish_dwell_progress` must be called **every frame while inside**, not only on change — the UI timer is
the visual centrepiece of this scenario.

### 4.4 Scenario 2 — Asset Removal

Two passes: person proximity, then asset presence.

```
# --- pass 1: person proximity per asset zone -------------------------
for det in detections where det.cls == PERSON and det.conf >= PERSON_CONF:
    fp = foot_point(det.bbox)
    for zone in zones where zone.kind == 'asset':
        if dist_point_to_polygon(fp, zone.polygon) <= ASSET_PERSON_RADIUS_PX:
            asset_state[zone.id].last_person_near_ts = now

# --- pass 2: asset presence per asset zone ---------------------------
for zone in zones where zone.kind == 'asset':
    s = asset_state[zone.id]

    hit = first(det for det in detections
                if det.cls in ASSET_CLASSES
                and det.conf >= ASSET_CONF
                and point_in_polygon(box_centre(det.bbox), zone.polygon))

    if hit is not None:
        s.present_frames += 1
        s.absent_frames = 0
        if not s.registered and s.present_frames >= ASSET_REGISTER_FRAMES:
            s.registered = True
            s.registered_class = hit.cls_name
            publish_asset_state(zone.id, registered=True, cls=hit.cls_name)

    else:
        if s.registered:
            s.absent_frames += 1
            if s.absent_frames >= ASSET_ABSENT_FRAMES:
                person_recent = (now - s.last_person_near_ts) <= ASSET_PERSON_WINDOW_S
                if person_recent and now - s.last_alert_ts >= ASSET_COOLDOWN_S:
                    emit_candidate(event_type='asset_removal', zone=zone, track=None,
                                   severity='HIGH', frame=current_frame,
                                   extra={'asset_class': s.registered_class})
                    s.last_alert_ts = now
                # require re-registration either way
                s.registered = False
                s.registered_class = None
                s.present_frames = 0
                s.absent_frames = 0
                publish_asset_state(zone.id, registered=False, cls=None)
        else:
            s.present_frames = 0
```

Three points that decide whether this works on the day:

- **`publish_asset_state` is mandatory.** The presenter must see `backpack registered ✓` before removing the
  object. Without that feedback they will remove it during the registration window and nothing will fire.
- **`ASSET_ABSENT_FRAMES = 7`** (~2.3 s at 3 FPS). Lower and a hand passing over the object reads as theft;
  higher and the demonstration drags.
- **`person_recent`** is what distinguishes theft from "object moved". It is also what makes the VLM's written
  reason sound intelligent when read aloud.

### 4.5 Candidate object

```python
@dataclass
class Candidate:
    id: str                      # uuid4 hex, used to correlate verdict back to the UI row
    event_type: str              # zone_intrusion | asset_removal | loitering
    zone_id: int
    zone_label: str
    camera_id: int
    track_id: int | None
    severity: str                # HIGH | MEDIUM
    frames: list[np.ndarray]     # length == VLM_KEYFRAMES (1 for the demo)
    created_ts: float
    extra: dict                  # dwell_s, asset_class, …
```

---

## 5. Stage 2 — backend abstraction

### 5.1 Public API is unchanged

`models/stage2_vlm.py` continues to expose `verify(frames, ...) -> dict`. Callers must not change. Internally
it dispatches to a backend.

```python
PROMPT_TEMPLATES = {          # SINGLE source of truth — used by BOTH backends
    'zone_intrusion': "...",
    'asset_removal':  "...",
    'loitering':      "...",
}

def build_prompt(event_type: str, extra: dict) -> str: ...

class VLMBackend(Protocol):
    name: str
    def infer(self, frame_jpeg_b64: str, prompt: str) -> dict: ...

class LocalCPUBackend:   name = 'local-cpu'   # wraps the EXISTING implementation verbatim
class ModalT4Backend:    name = 'modal-t4'    # HTTPS POST

def verify(frames, event_type, extra) -> dict:
    prompt = build_prompt(event_type, extra)
    b64 = jpeg_b64(frames[0], quality=80)
    t0 = time.perf_counter()
    try:
        v = active_backend.infer(b64, prompt)
        v['backend'] = active_backend.name
    except Exception as e:
        log.error("Stage2 %s failed: %s — falling back to local", active_backend.name, e)
        v = local_backend.infer(b64, prompt)
        v['backend'] = 'local-cpu'
        v['fell_back'] = True
    v.setdefault('inference_ms', int((time.perf_counter() - t0) * 1000))
    return normalise_verdict(v)
```

**`build_prompt` must be the only place a prompt is constructed.** If the two backends ever receive different
prompts, the latency comparison shown to the Vice Chancellor is measuring two different workloads and is
invalid.

### 5.2 Verdict normalisation — must never raise

```python
SAFE_VERDICT = {'suspicious': False, 'category': 'unknown',
                'confidence': 0.0, 'reason': 'verification inconclusive'}

def normalise_verdict(raw) -> dict:
    """Accept anything; always return the full schema. Never raise."""
    # 1. if dict with the right keys → coerce types and return
    # 2. if str → extract first {...} via regex, json.loads
    # 3. on any failure → SAFE_VERDICT | {'parse_failed': True}
    # coerce: suspicious→bool, confidence→float clamped 0..1, reason→str truncated 300
```

**Reuse the parsing already hardened in the baseline `stage2_vlm.py`** rather than writing new. A 256M model
emits malformed JSON regularly; that code has already absorbed those lessons.

### 5.3 Backend switching at runtime

- Initial value from `config.VLM_BACKEND` / env `PTUT_VLM_BACKEND`
- `POST /api/vlm/backend {"backend": "local"|"cloud"}` sets the module-level active backend
- Takes effect on the **next** candidate; in-flight verification is unaffected
- `GET /api/vlm/status` → `{"backend": "...", "endpoint_reachable": bool, "last_latency_ms": int}`

---

## 6. Modal service — contract

**File:** `cloud/modal_vlm_service.py` (new; nothing else imports it)

### Endpoint contract

```
POST  <endpoint>/verify
Content-Type: application/json

Request:   { "image_b64": "<base64 JPEG>", "prompt": "<str>" }

Response:  { "suspicious": bool,
             "category": str,
             "confidence": float,
             "reason": str,
             "inference_ms": int,        # server-side, GPU only
             "backend": "modal-t4" }
```

### Service requirements

| Concern | Decision |
|---|---|
| GPU | **T4** — sufficient for a 256M model; larger is wasted money |
| Model load | Once per container, in an `@modal.enter()` lifecycle hook — **never per request** |
| Weight cache | Modal **Volume** mounted at `/cache`, `HF_HOME=/cache/hf` |
| Warm containers | **1 minimum**, generous idle-scaledown (≈900 s) |
| `max_new_tokens` | 96 — enough for a one-sentence reason, no more |
| Sampling | `do_sample=False` (deterministic — the same scene should give the same verdict on stage) |
| dtype | float16 on CUDA |
| Errors | Return the safe verdict shape with HTTP 200 rather than a 500, so the client never has to parse an error body |

**Cold start is the single largest technical risk in this design.** A cold container loading SmolVLM can take
15–40 s, which is worse than local CPU. Mitigation is the warm container plus `cloud/warm.py` (below).

### Keep-warm helper

**File:** `cloud/warm.py` — POST a 1×1 dummy JPEG every 20 s, print round-trip ms. Run it 5 minutes before
the demonstration and leave it running. Cost of one warm T4 for 30 minutes ≈ USD 0.30.

### Version warning

Modal has renamed decorators across releases: `web_endpoint` → `fastapi_endpoint`,
`keep_warm` → `min_containers`, `container_idle_timeout` → `scaledown_window`.
**Check the installed version's actual API before writing this file.** Treat every snippet — including those
in these documents — as a hypothesis to verify.

---

## 7. WebSocket message contracts

Existing frame and alert messages are unchanged. New message types are added; the frontend must ignore
unknown types gracefully.

```jsonc
// live dwell timer  (Scenario 3) — sent every frame while a person is inside
{ "type":"dwell_progress", "camera_id":1, "zone_id":3, "zone_label":"Zone A",
  "track_id":7, "seconds":5.2, "threshold":8.0 }

// asset registration state  (Scenario 2)
{ "type":"asset_state", "zone_id":4, "zone_label":"Asset Bay",
  "registered":true, "class":"backpack" }

// candidate raised, verification in flight
{ "type":"candidate", "id":"a1b2c3", "event_type":"zone_intrusion",
  "zone_label":"Zone A", "severity":"HIGH", "status":"verifying" }

// verdict returned
{ "type":"verdict", "id":"a1b2c3", "suspicious":true, "category":"unauthorized",
  "confidence":0.87, "reason":"A person has crossed into the marked restricted area.",
  "backend":"modal-t4", "inference_ms":1150, "fell_back":false,
  "clip_url":"/clips/a1b2c3/" }

// running tallies  (Scenario 4 evidence)
{ "type":"counters", "candidates":14, "confirmed":3, "dismissed":11 }

// backend health
{ "type":"backend_status", "backend":"cloud", "reachable":true, "last_latency_ms":1150 }
```

**Design note:** `candidate` and `verdict` are deliberately separate messages correlated by `id`. That is what
allows the UI to show a `verifying…` row immediately and then resolve it — so a 15-second local verification
looks like work in progress rather than a frozen dashboard.

---

## 8. Frontend design

| Element | Location | Behaviour |
|---|---|---|
| **Backend toggle** | Header, prominent | `Verification: [ Local CPU ] [ Cloud GPU ]`. Calls `POST /api/vlm/backend`. Shows reachability dot. |
| **Counters** | Header | `Candidates 14 · Confirmed 3 · Dismissed 11`. Large enough to read on a projector. |
| **Camera tile** | Grid | Live frames, bounding boxes, zone polygons drawn as overlays. |
| **Dwell timer** | Overlay on tile | `Zone A · 5.2s / 8.0s` with a progress bar. Updates from `dwell_progress`. **Visual centrepiece of Scenario 3.** |
| **Asset badge** | Overlay on tile | `Asset Bay · backpack ✓ registered` / `— empty`. From `asset_state`. Presenter depends on this. |
| **Alert panel** | Right column | Confirmed alerts: event type, zone, timestamp, thumbnail, **written reason**, backend badge, `1,150 ms`. |
| **Reviewed & Dismissed** | Below alert panel | Dismissed candidates with thumbnail, timestamp and the model's stated reason. **Mandatory — this is the evidence for the two-stage claim.** |
| **`verifying…` row** | Alert panel | Inserted on `candidate`, replaced on `verdict`. |

Latency figures and counters must be legible from across a room. Everything else can be small.

---

## 9. Sequence — Scenario 1, cloud backend

```
Person steps into zone
   │
   ├─ frame N     rules: inside_frames = 1
   ├─ frame N+1   rules: inside_frames = 2
   ├─ frame N+2   rules: inside_frames = 3  ≥ debounce
   │                 └─ Candidate(id=a1b2c3) → queue
   │                 └─ WS: {type:candidate, status:verifying}     [UI shows row immediately]
   │
   ├─ worker      jpeg_b64(frame) → POST Modal /verify
   │                 └─ warm T4: ~300–600 ms inference
   │                 └─ + network ~350 ms + upload ~250 ms
   │
   ├─ verdict     normalise → suspicious=true
   │                 └─ DB Incident row (backend=modal-t4, inference_ms=1150)
   │                 └─ clip folder written
   │                 └─ WS: {type:verdict, …}                      [UI row resolves]
   │                 └─ WS: {type:counters, …}
   │
   └─ total trigger → visible alert ≈ 2.2 s   (1 s debounce + ~1.2 s verification)
```

Same flow on local backend, with the verification segment at 10–20 s instead of ~1.2 s. **That difference,
watched live on the same laptop, is the funding argument.**

---

## 10. Configuration contract

`config.py` is the single place any demo-tunable value lives. Environment variables override.

```python
# --- ingest -----------------------------------------------------------
INFER_SIZE             = 416          # 320 if the UI lags
SAMPLE_FPS             = 3
SOURCES                = [0, "media/perimeter.mp4"]

# --- stage 1 ----------------------------------------------------------
YOLO_WEIGHTS           = "yolo11n.pt"
PERSON_CONF            = 0.50
ASSET_CONF             = 0.45
ASSET_CLASSES          = {"backpack", "laptop", "suitcase", "bottle"}
ENABLE_POSE            = False        # OFF: second model, expensive on CPU, not needed
ENABLE_ONVIF_DISCOVERY = False        # OFF: no physical cameras exist

# --- scenario 1: zone intrusion --------------------------------------
ZONE_DEBOUNCE_FRAMES   = 3
ZONE_COOLDOWN_S        = 25

# --- scenario 2: asset removal ---------------------------------------
ASSET_REGISTER_FRAMES  = 5
ASSET_ABSENT_FRAMES    = 7
ASSET_PERSON_WINDOW_S  = 5.0
ASSET_PERSON_RADIUS_PX = 50
ASSET_COOLDOWN_S       = 30

# --- scenario 3: dwell -----------------------------------------------
DWELL_THRESHOLD_S      = 8.0
DWELL_TRACK_GRACE_S    = 2.0
DWELL_COOLDOWN_S       = 30

# --- stage 2 ----------------------------------------------------------
VLM_BACKEND            = "cloud"      # "local" | "cloud"
VLM_KEYFRAMES          = 1
VLM_JPEG_QUALITY       = 80
VLM_CLOUD_TIMEOUT_S    = 10
VLM_ENDPOINT           = ""           # set after `modal deploy`
VLM_MAX_NEW_TOKENS     = 96

# --- housekeeping -----------------------------------------------------
STATE_PURGE_AFTER_S    = 10.0
STAGE2_QUEUE_MAXSIZE   = 4            # drop oldest when saturated
```

---

## 11. File-by-file change manifest

| File | Action | Detail |
|---|---|---|
| `config.py` | **NEW** | All values from §10 |
| `camera_engine/stream_manager.py` | **PATCH** | Accept int device index and `.mp4` path (looping) alongside RTSP. Use `INFER_SIZE`, `SAMPLE_FPS`. |
| `camera_engine/discovery.py` | **GUARD** | Skip entirely when `ENABLE_ONVIF_DISCOVERY` is False. Must not hang or raise on zero cameras. |
| `models/stage1_cv.py` | **PATCH** | Nano weights, `INFER_SIZE`, skip pose when `ENABLE_POSE` is False. Do not delete the pose path. |
| `models/stage2_vlm.py` | **PATCH** | Add `PROMPT_TEMPLATES`, `build_prompt`, backend classes, `normalise_verdict`. Keep the existing local implementation intact as `LocalCPUBackend`. |
| `services/rules_engine.py` | **EXTEND** | Implement §4 exactly. New state dataclasses. Emit `Candidate`. |
| `services/alert_service.py` | **EXTEND** | Handle confirmed vs dismissed; emit the new WS message types; write the new DB columns. |
| `backend/database.py` | **ADDITIVE** | Nullable columns from §3.1. Read the file first — some may exist. |
| `backend/routes.py` | **ADDITIVE** | `POST /api/vlm/backend`, `GET /api/vlm/status`, `POST /api/cameras/local`. |
| `backend/main.py` | **ADDITIVE** | Stage 2 worker thread + bounded queue if not already off the frame loop. |
| `frontend/index.html` | **EXTEND** | Toggle, counters, dismissed list, dwell/asset overlays. |
| `frontend/app.js` | **EXTEND** | Handle new WS types; ignore unknown types gracefully. |
| `frontend/styles.css` | **EXTEND** | Styling for new elements; large type for latency and counters. |
| `cloud/modal_vlm_service.py` | **NEW** | §6 |
| `cloud/warm.py` | **NEW** | §6 keep-warm helper |
| `seed_local_camera.py` | **NEW** | Insert webcam + file sources without discovery |
| `demo.bat` | **NEW** | Activate venv, launch app |

**Do not touch:** `models/postprocess.py`, the `Incident`/`Camera`/`ROI` schema beyond additive columns, the
existing WS frame contract, the `frontend/app.js` rendering core.

---

## 12. Failure design

| Failure | Behaviour |
|---|---|
| Cloud timeout / HTTP error / DNS failure | Log loudly → fall back to local → `fell_back: true` surfaced in UI |
| Malformed VLM JSON | `normalise_verdict` returns `SAFE_VERDICT` with `parse_failed: true`. Never raises. |
| Stage 2 queue saturated | Drop the oldest candidate, log a warning. Ingest never blocks. |
| Webcam unavailable | Log clearly, keep the app running, show the tile as offline. Do not crash at startup. |
| Model files missing | Fail at startup with an explicit message naming the expected cache path — not a stack trace. |
| Track ID churn | `DWELL_TRACK_GRACE_S` absorbs brief loss; `STATE_PURGE_AFTER_S` bounds memory. |
| Zone drawn with < 3 points | Reject at the API with a clear message. |

---

## 13. Verification hooks — build these, they save hours

1. `--debug-conf` flag: overlay every detection's class and confidence on the tile. **Use this to choose the
   Scenario 2 object class by measurement rather than assumption.**
2. `--fake-verdict` flag: bypass Stage 2 and return a canned verdict, so rules-engine logic can be tuned
   without waiting 15 s per iteration on CPU.
3. Structured log line per candidate: `id, event_type, zone, track, backend, inference_ms, suspicious`.
4. `GET /api/state` returning the live rules-engine state as JSON — the fastest way to see why a scenario did
   not fire.

Item 2 is the highest-value item on this list. Without it, every rules-engine iteration costs a full local
verification cycle.