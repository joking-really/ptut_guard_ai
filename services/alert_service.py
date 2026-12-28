"""Alert service: fan-out notifications + incident clip logging + dismissed event tracking.

Responsibilities:
* Broadcast: validated incidents, dismissed events, verifying status, and live telemetry to WebSockets.
* False-Alarm Suppression (Scenario 4): logs Stage 1 candidates cleared by Stage 2 with stated reasons.
* Clip logging: persists incident frames and sidecar metadata.json.
* Running counters: candidates, confirmed, and dismissed.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

log = logging.getLogger("ptut.alerts")

CLIP_DIR_DEFAULT = os.path.join("data", "clips")


class Incident:
    """A single validated, logged, alertable event."""

    def __init__(
        self,
        camera_id: str,
        kind: str,
        reason: str,
        confidence: float = 0.0,
        vlm_verdict: Optional[dict] = None,
        metadata: Optional[dict] = None,
    ) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.camera_id = camera_id
        self.kind = kind
        self.reason = reason
        self.confidence = confidence
        self.vlm_verdict = vlm_verdict or {}
        self.metadata = metadata or {}
        self.created_at = datetime.now(timezone.utc).isoformat()

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "camera_id": self.camera_id,
            "kind": self.kind,
            "reason": self.reason,
            "confidence": self.confidence,
            "vlm_verdict": self.vlm_verdict,
            "metadata": self.metadata,
            "clip_url": f"/api/clips/{self.id}",
            "created_at": self.created_at,
        }


class DismissedEvent:
    """A benign Stage-1 candidate reviewed and cleared by Stage-2."""

    def __init__(
        self,
        camera_id: str,
        kind: str,
        reason: str,
        vlm_verdict: dict,
        thumb_b64: str = "",
    ) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.camera_id = camera_id
        self.kind = kind
        self.reason = reason
        self.vlm_verdict = vlm_verdict
        self.thumb_b64 = thumb_b64
        self.created_at = datetime.now(timezone.utc).isoformat()

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "camera_id": self.camera_id,
            "kind": self.kind,
            "reason": self.reason,
            "vlm_verdict": self.vlm_verdict,
            "thumb_b64": self.thumb_b64,
            "created_at": self.created_at,
        }


class AlertService:
    """Thread-safe incident fan-out to websocket + callbacks + clip store."""

    def __init__(self, clip_dir: str = CLIP_DIR_DEFAULT) -> None:
        self._lock = threading.Lock()
        self._subscribers: List[Callable[[dict], None]] = []
        self._websockets: List[Any] = []
        self.clip_dir = clip_dir
        os.makedirs(clip_dir, exist_ok=True)
        self._clip_limit = 4

        # Scenario 4: Counter tracking and reviewed & dismissed log
        self.candidates_count = 0
        self.confirmed_count = 0
        self.dismissed_count = 0
        self._dismissed_list: List[dict] = []

    # ---------------- client registration -----------------------------------
    def broadcast(self, payload: dict) -> None:
        """Fan a generic JSON payload to all connected clients."""
        self._emit(payload)

    def register_callback(self, fn: Callable[[dict], None]) -> None:
        with self._lock:
            self._subscribers.append(fn)

    async def register_websocket(self, ws: Any) -> None:
        import asyncio
        loop = asyncio.get_running_loop()
        with self._lock:
            self._websockets.append((ws, loop))

    async def unregister_websocket(self, ws: Any) -> None:
        with self._lock:
            self._websockets = [(w, loop) for w, loop in self._websockets if w != ws]

    # ---------------- incident & candidate lifecycle ------------------------
    def _emit(self, payload: dict) -> None:
        import asyncio
        with self._lock:
            subs = list(self._subscribers)
            wss = list(self._websockets)
        for fn in subs:
            try:
                fn(payload)
            except Exception:
                log.exception("subscriber callback failed")
        for ws, loop in wss:
            try:
                if loop.is_running():
                    asyncio.run_coroutine_threadsafe(ws.send_json(payload), loop)
            except Exception:
                pass

    def _save_clip(
        self, incident: Incident, frames_bgr: List[Any], detections: List[dict]
    ) -> Optional[str]:
        try:
            import cv2

            clip_folder = os.path.join(self.clip_dir, incident.id)
            os.makedirs(clip_folder, exist_ok=True)
            for i, f in enumerate(frames_bgr[: self._clip_limit]):
                if f is None:
                    continue
                cv2.imwrite(os.path.join(clip_folder, f"frame_{i:02d}.png"), f)
            meta = {
                "incident_id": incident.id,
                "camera_id": incident.camera_id,
                "kind": incident.kind,
                "reason": incident.reason,
                "created_at": incident.created_at,
                "vlm_verdict": incident.vlm_verdict,
                "detections": detections,
            }
            with open(os.path.join(clip_folder, "metadata.json"), "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2, default=str)
            return clip_folder
        except Exception:
            log.exception("clip save failed")
            return None

    def notify_candidate(self, camera_id: str, kind: str, reason: str) -> None:
        """Stage 1 raised a candidate event and Stage 2 verification is in flight."""
        with self._lock:
            self.candidates_count += 1
        payload = {
            "type": "verifying",
            "camera_id": camera_id,
            "kind": kind,
            "reason": reason,
            "stats": self.get_stats(),
        }
        self._emit(payload)

    def report_dismissed(
        self,
        camera_id: str,
        kind: str,
        reason: str,
        vlm_verdict: dict,
        frame_bgr: Optional[Any] = None,
    ) -> dict:
        """Scenario 4: Benign motion cleared by Stage 2 with written justification."""
        with self._lock:
            self.dismissed_count += 1

        thumb_b64 = ""
        if frame_bgr is not None:
            try:
                import cv2
                small = cv2.resize(frame_bgr, (160, 120), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
                if ok:
                    thumb_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            except Exception:
                pass

        ev = DismissedEvent(
            camera_id=camera_id,
            kind=kind,
            reason=reason,
            vlm_verdict=vlm_verdict,
            thumb_b64=thumb_b64,
        )
        d_dict = ev.as_dict()

        with self._lock:
            self._dismissed_list.insert(0, d_dict)
            if len(self._dismissed_list) > 100:
                self._dismissed_list.pop()

        payload = {
            "type": "dismissed",
            "event": d_dict,
            "stats": self.get_stats(),
        }
        self._emit(payload)
        return d_dict

    def report_incident(
        self,
        camera_id: str,
        kind: str,
        reason: str,
        frames_bgr: Optional[List[Any]] = None,
        detections: Optional[List[dict]] = None,
        vlm_verdict: Optional[dict] = None,
        confidence: float = 0.0,
    ) -> Incident:
        """Create, persist, and broadcast a confirmed incident."""
        with self._lock:
            self.confirmed_count += 1

        incident = Incident(
            camera_id=camera_id,
            kind=kind,
            reason=reason,
            confidence=confidence,
            vlm_verdict=vlm_verdict,
        )
        clip_path = self._save_clip(incident, frames_bgr or [], detections or [])
        payload = incident.as_dict()
        payload["type"] = "incident"
        payload["clip_path"] = clip_path
        payload["stats"] = self.get_stats()
        self._emit(payload)
        return incident

    def get_stats(self) -> dict:
        return {
            "candidates": self.candidates_count,
            "confirmed": self.confirmed_count,
            "dismissed": self.dismissed_count,
        }

    def list_dismissed(self) -> List[dict]:
        with self._lock:
            return list(self._dismissed_list)

    # -------------------------------------------------------------------------
    def list_clips(self) -> List[dict]:
        """List persisted clips for the backlog panel."""
        backlog = []
        if not os.path.isdir(self.clip_dir):
            return backlog
        for folder in sorted(os.listdir(self.clip_dir), reverse=True):
            meta_path = os.path.join(self.clip_dir, folder, "metadata.json")
            if os.path.exists(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as fh:
                        meta = json.load(fh)
                    meta["id"] = folder
                    meta["clip_url"] = f"/api/clips/{folder}"
                    backlog.append(meta)
                except Exception:
                    continue
        return backlog[:100]