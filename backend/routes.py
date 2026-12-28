"""REST API routes for cameras, ROIs, incidents, discovery, and VLM dual-backend controls.

The router is wired into the FastAPI app with all components injected through AppState.
"""

from __future__ import annotations

import os
import time
import urllib.request
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

import config
from camera_engine.discovery import CameraInfo, discover_cameras

router = APIRouter(prefix="/api")


class AppState:
    """Dependency container populated by backend.main after startup."""

    def __init__(self) -> None:
        self.db = None
        self.streams = None
        self.alerts = None
        self.rules = None
        self.stage1 = None
        self.stage2 = None

    def require(self, attr: str) -> Any:
        obj = getattr(self, attr, None)
        if obj is None:
            raise HTTPException(status_code=503, detail=f"component '{attr}' not initialized")
        return obj


def get_state() -> AppState:
    from .main import state as _global_state

    return _global_state


# --------------------------------------------------------------------- schemas
class CameraCreate(BaseModel):
    ip: str
    name: str = ""
    rtsp_url: str = ""
    manufacturer: str = "Generic"
    source: str = "manual"


class LocalCameraCreate(BaseModel):
    source: str = "0"  # "0" for webcam, or file path to .mp4
    name: str = "Webcam"


class CameraEnable(BaseModel):
    enabled: bool = True


class ROICreate(BaseModel):
    camera_ip: str
    kind: str = "forbidden"  # forbidden | asset | room
    label: str = ""
    polygon: List[List[float]]


class DiscoveryRequest(BaseModel):
    subnet: Optional[str] = None
    timeout: float = 5.0


class VLMBackendSwitch(BaseModel):
    backend: str  # "local" | "cloud"
    endpoint: Optional[str] = None


# --------------------------------------------------------------------- cameras
@router.get("/cameras")
def list_cameras(state: AppState = Depends(get_state)) -> List[dict]:
    db = state.require("db")
    rows = db.list_cameras()
    for row in rows:
        stats = state.streams.stats() if state.streams else {}
        row["live"] = stats.get(str(row["ip"]), {"running": False})
    return rows


@router.post("/cameras")
def create_camera(body: CameraCreate, state: AppState = Depends(get_state)) -> dict:
    db = state.require("db")
    cam = db.upsert_camera(body.ip, body.name, body.rtsp_url, body.manufacturer, body.source)
    if state.streams is not None:
        info = CameraInfo(ip=str(cam.ip), name=cam.name, rtsp_url=cam.rtsp_url)
        state.streams.start(info, camera_id=str(cam.ip))
        _apply_rois_to_rules(state, str(cam.ip))
    return {"ok": True, "camera": {"id": cam.id, "ip": cam.ip}}


@router.post("/cameras/local")
def create_local_camera(body: LocalCameraCreate, state: AppState = Depends(get_state)) -> dict:
    """Register webcam (0) or local video file without network discovery."""
    db = state.require("db")
    src = body.source.strip()
    cid = src if src.isdigit() else os.path.basename(src)
    name = body.name or (f"Webcam {src}" if src.isdigit() else f"File: {cid}")
    cam = db.upsert_camera(ip=cid, name=name, rtsp_url=src, manufacturer="Local", source="webcam" if src.isdigit() else "file")
    if state.streams is not None:
        info = CameraInfo(ip=cid, name=name, rtsp_url=src)
        state.streams.start(info, camera_id=cid)
        _apply_rois_to_rules(state, cid)
    return {"ok": True, "camera": {"id": cam.id, "ip": cam.ip, "name": cam.name}}


@router.patch("/cameras/{camera_id}/enabled")
def set_enabled(camera_id: int, body: CameraEnable, state: AppState = Depends(get_state)) -> dict:
    db = state.require("db")
    row = db.set_camera_enabled(camera_id, body.enabled)
    if row is None:
        raise HTTPException(status_code=404, detail="camera not found")
    streams = state.streams
    if streams is not None:
        cid = str(row["ip"])
        if body.enabled:
            streams.start(CameraInfo(ip=cid, rtsp_url=row["rtsp_url"]), camera_id=cid)
            _apply_rois_to_rules(state, cid)
        else:
            streams.stop(cid)
    return {"ok": True, "camera": row}


@router.delete("/cameras/{camera_id}")
def delete_camera(camera_id: int, state: AppState = Depends(get_state)) -> dict:
    db = state.require("db")
    if not db.delete_camera(camera_id):
        raise HTTPException(status_code=404, detail="camera not found")
    return {"ok": True}


# ------------------------------------------------------------------- discovery
@router.post("/discover")
def run_discovery(body: DiscoveryRequest, state: AppState = Depends(get_state)) -> dict:
    found = discover_cameras(subnet=body.subnet, timeout=body.timeout)
    db = state.require("db")
    saved = []
    for cam in found:
        row = db.upsert_camera(cam.ip, cam.name, cam.rtsp_url, cam.manufacturer, cam.source)
        saved.append({"id": row.id, **cam.to_dict()})
    return {"ok": True, "count": len(saved), "cameras": saved}


# ------------------------------------------------------------------------ rois
@router.get("/rois")
def list_rois(state: AppState = Depends(get_state), camera_ip: Optional[str] = None) -> List[dict]:
    db = state.require("db")
    return db.list_rois(camera_ip)


@router.post("/rois")
def create_roi(body: ROICreate, state: AppState = Depends(get_state)) -> dict:
    db = state.require("db")
    if len(body.polygon) < 3:
        raise HTTPException(status_code=400, detail="polygon needs >= 3 points")
    roi = db.save_roi(body.camera_ip, body.kind, body.label, body.polygon)
    _apply_rois_to_rules(state, body.camera_ip)
    return {"ok": True, "roi": {"id": roi.id}}


@router.delete("/rois/{roi_id}")
def delete_roi(roi_id: int, state: AppState = Depends(get_state)) -> dict:
    db = state.require("db")
    if not db.delete_roi(roi_id):
        raise HTTPException(status_code=404, detail="roi not found")
    return {"ok": True}


@router.post("/rois/presets")
def create_preset_rois(body: dict, state: AppState = Depends(get_state)) -> dict:
    """Auto-generate demonstration zones for a camera (Left=Restricted, Right=Asset)."""
    db = state.require("db")
    camera_ip = str(body.get("camera_ip", "0"))

    # Left half: Restricted Zone for Scenario 1 & 3
    left_poly = [[20.0, 20.0], [310.0, 20.0], [310.0, 620.0], [20.0, 620.0]]
    # Right half: Asset Zone for Scenario 2
    right_poly = [[330.0, 20.0], [620.0, 20.0], [620.0, 620.0], [330.0, 620.0]]

    db.save_roi(camera_ip, "forbidden", "Restricted Area (Scenarios 1 & 3)", left_poly)
    db.save_roi(camera_ip, "asset", "Protected Asset Zone (Scenario 2)", right_poly)
    _apply_rois_to_rules(state, camera_ip)

    return {"ok": True, "message": "Demo zones configured successfully"}


# ------------------------------------------------------------------- incidents & dismissals
@router.get("/incidents")
def list_incidents(state: AppState = Depends(get_state), limit: int = 100) -> List[dict]:
    db = state.require("db")
    return db.list_incidents(limit)


@router.get("/vlm/dismissed")
def list_dismissed(state: AppState = Depends(get_state)) -> List[dict]:
    """Scenario 4: Reviewed & dismissed list."""
    alerts = state.require("alerts")
    return alerts.list_dismissed()


@router.get("/stats")
def get_stats(state: AppState = Depends(get_state)) -> dict:
    """Running counter statistics."""
    alerts = state.require("alerts")
    return alerts.get_stats()


# ------------------------------------------------------------------- VLM backend control
@router.get("/vlm/backend")
def get_vlm_backend(state: AppState = Depends(get_state)) -> dict:
    s2 = state.stage2
    current = s2.get_backend() if s2 else config.VLM_BACKEND
    endpoint = config.VLM_ENDPOINT
    endpoint_reachable = False
    endpoint_latency_ms = None

    if endpoint:
        try:
            t0 = time.time()
            probe_data = json.dumps({"probe": True}).encode("utf-8")
            req = urllib.request.Request(
                endpoint,
                data=probe_data,
                headers={"Content-Type": "application/json", "User-Agent": "PTUT-Health/1.0"},
            )
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                if resp.status in (200, 422):
                    endpoint_reachable = True
            endpoint_latency_ms = round((time.time() - t0) * 1000.0, 1)
        except Exception:
            endpoint_reachable = False

    return {
        "backend": current,
        "endpoint": endpoint,
        "endpoint_configured": bool(endpoint),
        "endpoint_reachable": endpoint_reachable,
        "endpoint_latency_ms": endpoint_latency_ms,
        "last_latency_ms": s2.last_latency_ms if s2 else 0.0,
        "last_backend_used": s2.last_backend_used if s2 else "local-cpu",
    }


@router.post("/vlm/backend")
def switch_vlm_backend(body: VLMBackendSwitch, state: AppState = Depends(get_state)) -> dict:
    s2 = state.require("stage2")
    new_backend = s2.set_backend(body.backend)
    if body.endpoint is not None:
        config.VLM_ENDPOINT = body.endpoint.strip()
    return {"ok": True, "backend": new_backend, "endpoint": config.VLM_ENDPOINT}


# ----------------------------------------------------------------------- clips
@router.get("/clips")
def list_clips(state: AppState = Depends(get_state)) -> List[dict]:
    alerts = state.require("alerts")
    return alerts.list_clips()


@router.get("/clips/{clip_id}/frame/{frame_name}")
def get_clip_frame(clip_id: str, frame_name: str, state: AppState = Depends(get_state)) -> FileResponse:
    alerts = state.require("alerts")
    if not frame_name.isalnum() and not frame_name.endswith(".png"):
        raise HTTPException(status_code=400, detail="invalid frame name")
    safe_name = os.path.basename(frame_name)
    if not safe_name.startswith("frame_"):
        raise HTTPException(status_code=400, detail="invalid frame name")
    path = os.path.join(alerts.clip_dir, clip_id, safe_name)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="frame not found")
    return FileResponse(path, media_type="image/png")


# ------------------------------------------------------------------- pipeline
@router.get("/health")
def health(state: AppState = Depends(get_state)) -> dict:
    s1 = state.stage1
    s2 = state.stage2
    return {
        "ok": True,
        "stage1": s1.resources() if s1 else None,
        "stage2": s2.resources() if s2 else None,
        "streams": state.streams.stats() if state.streams else {},
        "occupancy": state.rules.occupancy_snapshot() if state.rules else {},
        "stats": state.alerts.get_stats() if state.alerts else {},
    }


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