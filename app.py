"""PTUT Guard AI -- main entrypoint.

Startup sequence:
1.  CUDA availability check (Stage 1 / Stage 2 device hints).
2.  Restore cameras and seed default Webcam (device 0) if first run.
3.  Load ROIs from SQLite into Rules Engine.
4.  Warmup Stage 2 model to avoid cold-start lag.
5.  FastAPI server booted on localhost:8000.
6.  PyWebView desktop window opened against dashboard URL.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from typing import Optional

try:
    import cv2  # noqa: F401
except Exception:
    cv2 = None

import config
from backend.database import Database
from backend.main import create_app
from backend.routes import AppState
from camera_engine.discovery import CameraInfo, discover_cameras
from camera_engine.stream_manager import StreamManager
from models.stage1_cv import Stage1Detector
from models.stage2_vlm import VLMVerifier
from services.alert_service import AlertService
from services.rules_engine import RulesEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ptut.app")

HOST = "127.0.0.1"
PORT = int(os.environ.get("PTUT_PORT", "8000"))


class Pipeline:
    """Background loop: frame -> stage1 -> rules -> (stage2) -> alert / dismissal."""

    def __init__(self, state: AppState) -> None:
        self.state = state
        self._stop = threading.Event()
        self._last_fire: dict[tuple, float] = {}
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="pipeline", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    # ------------------------------------------------------------------ internals
    def _analyze_camera(self, camera_id: str) -> None:
        streams = self.state.streams
        rules = self.state.rules
        stage1 = self.state.stage1
        if not streams or not rules or not stage1:
            return

        frame = streams.read_latest(camera_id)
        if frame is None or frame.frame is None:
            return

        dets, pose = stage1.detect(frame.frame)
        crules = rules.get(camera_id)
        crules.occupancy = len([d for d in dets if d.label == "person"])

        triggers = crules.assess(dets, pose, camera_id=camera_id)
        for trig in triggers:
            self._fire(trig, frame)

    def _fire(self, trigger, frame) -> None:
        key = (trigger.camera_id, trigger.kind)
        now = time.monotonic()
        if now - self._last_fire.get(key, 0.0) < config.ANOMALY_COOLDOWN_S:
            return
        self._last_fire[key] = now

        stage2 = self.state.stage2
        alerts = self.state.alerts
        db = self.state.db
        if not alerts or not db:
            return

        # Notify UI that Stage 2 candidate verification is in flight
        alerts.notify_candidate(trigger.camera_id, trigger.kind, trigger.text_reason)

        verdict: Optional[dict] = None
        frames_bgr: list = []
        if stage2 is not None and stage2.available:
            burst = self.state.streams.read_drain(trigger.camera_id, max_frames=config.VLM_KEYFRAMES)
            frames_bgr = [v.frame for v in burst if v.frame is not None]
            if not frames_bgr and frame is not None and frame.frame is not None:
                frames_bgr = [frame.frame]

            if frames_bgr:
                verdict = stage2.verify_suspicious_event(frames_bgr, trigger.prompt)

                # Scenario 4: Benign motion cleared by Stage 2 -> log to Reviewed & Dismissed
                if verdict and not verdict.get("suspicious"):
                    log.info("VLM cleared event: %s @ %s | Reason: %s", trigger.kind, trigger.camera_id, verdict.get("reason"))
                    alerts.report_dismissed(
                        camera_id=trigger.camera_id,
                        kind=trigger.kind,
                        reason=trigger.text_reason,
                        vlm_verdict=verdict,
                        frame_bgr=frames_bgr[-1] if frames_bgr else None,
                    )
                    return
        elif frame is not None and frame.frame is not None:
            frames_bgr = [frame.frame]

        log.warning("CONFIRMED INCIDENT %s @ %s | %s", trigger.kind.upper(), trigger.camera_id, trigger.text_reason)
        incident = alerts.report_incident(
            camera_id=trigger.camera_id,
            kind=trigger.kind,
            reason=trigger.text_reason,
            frames_bgr=frames_bgr,
            vlm_verdict=verdict,
            confidence=(verdict or {}).get("confidence", 0.9),
            detections=[],
        )
        db.add_incident(
            incident_id=incident.id,
            camera_id=incident.camera_id,
            kind=incident.kind,
            reason=incident.reason,
            confidence=incident.confidence,
            vlm_verdict=incident.vlm_verdict,
            clip_url=incident.as_dict()["clip_url"],
        )

    def _broadcast_telemetry(self) -> None:
        rules = self.state.rules
        alerts = self.state.alerts
        streams = self.state.streams
        if not rules or not alerts or not streams:
            return

        telemetry_map = {}
        for cid in streams.active_camera_ids:
            telemetry_map[cid] = rules.get_telemetry(cid)

        alerts.broadcast({
            "type": "telemetry",
            "counts": rules.occupancy_snapshot(),
            "telemetry": telemetry_map,
            "stats": alerts.get_stats(),
        })

    def _loop(self) -> None:
        next_telemetry = 0.0
        while not self._stop.wait(0.1):
            streams = self.state.streams
            if streams:
                for cid in streams.active_camera_ids:
                    try:
                        self._analyze_camera(cid)
                    except Exception as exc:  # noqa: BLE001
                        log.error("analyze %s failed: %s", cid, exc)
            now = time.monotonic()
            if now >= next_telemetry:
                self._broadcast_telemetry()
                next_telemetry = now + config.OCCUPANCY_BROADCAST_S


# --------------------------------------------------------------------------- wiring
def build_state() -> AppState:
    state = AppState()
    state.db = Database()
    state.streams = StreamManager(width=config.INFER_SIZE, height=config.INFER_SIZE, fps=config.SAMPLE_FPS)
    state.stage1 = Stage1Detector(
        model_path=config.YOLO_WEIGHTS,
        device="auto",
        conf=min(config.PERSON_CONF, config.ASSET_CONF),
        img_size=config.INFER_SIZE,
        pose_enabled=config.ENABLE_POSE,
    )
    state.stage2 = VLMVerifier(
        model_path=config.VLM_MODEL,
        device="auto",
        backend=config.VLM_BACKEND,
        max_frames=config.VLM_KEYFRAMES,
    )
    state.rules = RulesEngine()
    state.alerts = AlertService()
    return state


def restore_cameras(state: AppState) -> None:
    """Reconnect enabled cameras from DB, or auto-seed Webcam 0 on first boot."""
    cams = state.db.list_cameras()
    if not cams:
        log.info("No cameras found in DB -- registering default webcam (device 0)")
        cam = state.db.upsert_camera(
            ip="0",
            name="Built-in Webcam",
            rtsp_url="0",
            manufacturer="Local",
            source="webcam",
        )
        cams = [state.db._camera_row(cam)]

    for cam in cams:
        if cam["enabled"]:
            info = CameraInfo(ip=str(cam["ip"]), name=cam["name"], rtsp_url=cam["rtsp_url"])
            state.streams.start(info, camera_id=str(cam["ip"]))
            # Restore saved ROIs into rules engine
            _apply_rois_to_rules(state, str(cam["ip"]))


def _apply_rois_to_rules(state: AppState, camera_ip: str) -> None:
    """Reload ROIs from DB into the rules engine for one camera."""
    if state.rules is None or state.db is None:
        return
    rois = state.db.list_rois(camera_ip)
    rooms = [r["polygon"] for r in rois if r["kind"] == "room"]
    room_labels = [r["label"] for r in rois if r["kind"] == "room"]

    forbidden = [r["polygon"] for r in rois if r["kind"] == "forbidden"]
    forbidden_labels = [r["label"] for r in rois if r["kind"] == "forbidden"]

    assets = [r["polygon"] for r in rois if r["kind"] == "asset"]
    asset_labels = [r["label"] for r in rois if r["kind"] == "asset"]

    state.rules.set_rooms(camera_ip, rooms, room_labels)
    state.rules.set_forbidden(camera_ip, forbidden, forbidden_labels)
    state.rules.set_assets(camera_ip, assets, asset_labels)


def auto_discover(state: AppState) -> None:
    """ONVIF + RTSP network discovery (disabled by default for demo reliability)."""
    if os.environ.get("PTUT_AUTO_DISCOVER", "false").lower() not in ("true", "1"):
        log.info("Network auto-discovery disabled for demo reliability.")
        return

    def _run() -> None:
        try:
            log.info("Auto-discovery started…")
            found = discover_cameras(timeout=5)
            for cam in found:
                state.db.upsert_camera(cam.ip, cam.name, cam.rtsp_url, cam.manufacturer, cam.source)
            log.info("Auto-discovery complete: %d camera(s) found", len(found))
        except Exception as exc:  # noqa: BLE001
            log.warning("Auto-discovery failed: %s", exc)

    threading.Thread(target=_run, name="auto-discover", daemon=True).start()


def run_server(state: AppState) -> None:
    import uvicorn

    app = create_app(
        {
            "db": state.db,
            "streams": state.streams,
            "alerts": state.alerts,
            "rules": state.rules,
            "stage1": state.stage1,
            "stage2": state.stage2,
        }
    )
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


def open_desktop_window() -> None:
    import webbrowser
    url = f"http://{HOST}:{PORT}"
    log.info("Opening dashboard UI at %s", url)
    try:
        webbrowser.open(url)
    except Exception as exc:
        log.warning("Failed to open browser automatically: %s", exc)

    try:
        import webview
        window = webview.create_window("PTUT Guard AI", url, width=1600, height=960)
        webview.start()
    except Exception:
        # Browser already opened; keep main thread alive
        while True:
            time.sleep(3600)


def main() -> None:
    log.info("PTUT Guard AI starting…")
    log.info("CUDA available for Stage 1: %s", Stage1Detector.cuda_available() if Stage1Detector else False)

    state = build_state()
    restore_cameras(state)
    auto_discover(state)

    pipeline = Pipeline(state)
    pipeline.start()

    # Pre-warm local Stage 2 model in background so live demo is fast
    threading.Thread(target=state.stage2.warmup, name="vlm-warmup", daemon=True).start()

    server_thread = threading.Thread(target=run_server, args=(state,), name="fastapi", daemon=True)
    server_thread.start()

    # Give uvicorn a moment to bind before the window loads.
    time.sleep(1.5)
    open_desktop_window()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.info("Shutting down PTUT Guard AI")
        sys.exit(0)