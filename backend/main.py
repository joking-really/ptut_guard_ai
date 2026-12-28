"""FastAPI application: WebSockets + REST + static frontend hosting.

The app object is created lazily by :func:`create_app` so tests and the
packaged EXE can construct their own instance.

The websocket hub at:
* ``/ws`` pushes telemetry, occupancy, verifying states, and incidents.
* ``/ws/frames`` pushes continuous real-time video frames (10 FPS) and detections to the live grid.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .routes import AppState, router

log = logging.getLogger("ptut.backend")

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

state = AppState()


def create_app(components: Optional[Dict[str, Any]] = None) -> FastAPI:
    """Build the app, injecting pipeline components into :data:`state`."""
    if components:
        for key, val in components.items():
            if val is not None:
                setattr(state, key, val)

    app = FastAPI(title="PTUT Guard AI", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)

    # ------------------------------------------------------------- websocket hub
    @app.websocket("/ws")
    async def websocket_hub(ws: WebSocket) -> None:
        await ws.accept()
        if state.alerts is not None:
            await state.alerts.register_websocket(ws)
        try:
            while True:
                msg = await ws.receive_text()
                if msg == "ping":
                    await ws.send_json({"type": "pong"})
        except WebSocketDisconnect:
            pass
        finally:
            if state.alerts is not None:
                await state.alerts.unregister_websocket(ws)

    # ------------------------------------------------------------- continuous frame streaming
    @app.websocket("/ws/frames")
    async def frames_hub(ws: WebSocket) -> None:
        """Continuously stream live analysis frames (10 FPS) and detections to connected clients."""
        await ws.accept()
        subscribed_cams: set[str] = set()

        async def _reader() -> None:
            try:
                while True:
                    payload = await ws.receive_text()
                    try:
                        data = json.loads(payload)
                        cid = data.get("camera_id")
                        if cid:
                            subscribed_cams.add(str(cid))
                    except Exception:
                        pass
            except Exception:
                pass

        reader_task = asyncio.create_task(_reader())

        try:
            while True:
                if state.streams is not None:
                    target_cams = list(subscribed_cams) if subscribed_cams else list(state.streams.active_camera_ids)
                    for cam_id in target_cams:
                        vf = state.streams.read_latest(cam_id)
                        if vf is not None and vf.frame is not None:
                            ok, buf = cv2.imencode(".jpg", vf.frame, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
                            if ok:
                                raw_dets = []
                                if state.stage1 is not None:
                                    dets, _ = state.stage1.detect(vf.frame)
                                    for d in dets:
                                        raw_dets.append({
                                            "bbox": [round(float(x), 1) for x in d.bbox],
                                            "label": d.label,
                                            "confidence": round(float(d.confidence), 2),
                                            "track_id": d.track_id,
                                        })
                                await ws.send_json({
                                    "type": "frame",
                                    "camera_id": cam_id,
                                    "ts": vf.utc_time,
                                    "b64": base64.b64encode(buf.tobytes()).decode("ascii"),
                                    "detections": raw_dets,
                                })
                await asyncio.sleep(0.09)  # ~11 FPS smooth live video stream
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            reader_task.cancel()

    # ------------------------------------------------------------- static frontend
    from fastapi.responses import FileResponse

    if FRONTEND_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

        @app.get("/")
        async def index() -> Any:
            return FileResponse(FRONTEND_DIR / "index.html")

    return app


app = create_app()