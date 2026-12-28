"""SQLite persistence layer.

Stores cameras, ROI polygons, incidents and alert settings.  Uses SQLAlchemy
2.0 with the synchronous sqlite driver; all access is wrapped so that both the
FastAPI threadpool and the background pipeline threads can share it safely
(each call opens its own short-lived connection via the session factory).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    Column,
    Float,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import declarative_base, sessionmaker

DB_PATH = os.path.join("data", "ptut_guard.db")

Base = declarative_base()


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class Camera(Base):
    __tablename__ = "cameras"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ip = Column(String(64), unique=True, nullable=False)
    name = Column(String(128), default="")
    rtsp_url = Column(Text, default="")
    manufacturer = Column(String(64), default="Generic")
    source = Column(String(16), default="rtsp-scan")
    enabled = Column(Integer, default=1)  # 1 = connected / 0 = disconnected
    added_at = Column(String(32), default=_utcnow)


class ROI(Base):
    __tablename__ = "rois"

    id = Column(Integer, primary_key=True, autoincrement=True)
    camera_ip = Column(String(64), nullable=False)
    kind = Column(String(16), default="room")  # room | asset | forbidden
    label = Column(String(64), default="")
    polygon = Column(Text, default="[]")  # JSON [[x,y],...]
    created_at = Column(String(32), default=_utcnow)


class Incident(Base):
    __tablename__ = "incidents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    incident_id = Column(String(64), unique=True, nullable=False)
    camera_id = Column(String(64), nullable=False)
    kind = Column(String(16), nullable=False)
    reason = Column(Text, default="")
    confidence = Column(Float, default=0.0)
    vlm_verdict = Column(Text, default="{}")
    clip_url = Column(Text, default="")
    created_at = Column(String(32), default=_utcnow)


class Setting(Base):
    __tablename__ = "settings"

    key = Column(String(64), primary_key=True)
    value = Column(Text, default="{}")


class Database:
    """Thin typed wrapper over SQLAlchemy sessions."""

    def __init__(self, db_path: str = DB_PATH) -> None:
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self.engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
        Base.metadata.create_all(self.engine)
        self.session = sessionmaker(bind=self.engine, expire_on_commit=False)

    # ------------------------------------------------------------------ cameras
    def upsert_camera(self, ip: str, name: str, rtsp_url: str, manufacturer: str = "Generic", source: str = "rtsp-scan") -> Camera:
        with self.session() as s:
            cam = s.query(Camera).filter_by(ip=ip).first()
            if cam is None:
                cam = Camera(ip=ip, name=name, rtsp_url=rtsp_url, manufacturer=manufacturer, source=source)
                s.add(cam)
            else:
                cam.name = name or cam.name
                cam.rtsp_url = rtsp_url or cam.rtsp_url
                cam.manufacturer = manufacturer or cam.manufacturer
                cam.source = source or cam.source
            s.commit()
            s.refresh(cam)
            return cam

    def list_cameras(self) -> List[Dict[str, Any]]:
        with self.session() as s:
            rows = s.query(Camera).all()
            return [self._camera_row(c) for c in rows]

    def set_camera_enabled(self, camera_id: int, enabled: bool) -> Optional[Dict[str, Any]]:
        with self.session() as s:
            cam = s.get(Camera, camera_id)
            if cam is None:
                return None
            cam.enabled = 1 if enabled else 0
            s.commit()
            s.refresh(cam)
            return self._camera_row(cam)

    def delete_camera(self, camera_id: int) -> bool:
        with self.session() as s:
            cam = s.get(Camera, camera_id)
            if cam is None:
                return False
            s.delete(cam)
            s.commit()
            return True

    @staticmethod
    def _camera_row(c: Camera) -> Dict[str, Any]:
        return {
            "id": c.id,
            "ip": c.ip,
            "name": c.name,
            "rtsp_url": c.rtsp_url,
            "manufacturer": c.manufacturer,
            "source": c.source,
            "enabled": bool(c.enabled),
            "added_at": c.added_at,
        }

    # --------------------------------------------------------------------- rois
    def save_roi(self, camera_ip: str, kind: str, label: str, polygon: List[List[float]]) -> ROI:
        with self.session() as s:
            roi = ROI(camera_ip=camera_ip, kind=kind, label=label, polygon=json.dumps(polygon))
            s.add(roi)
            s.commit()
            s.refresh(roi)
            return roi

    def list_rois(self, camera_ip: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.session() as s:
            q = s.query(ROI)
            if camera_ip:
                q = q.filter_by(camera_ip=camera_ip)
            return [
                {"id": r.id, "camera_ip": r.camera_ip, "kind": r.kind, "label": r.label, "polygon": json.loads(r.polygon)}
                for r in q.all()
            ]

    def delete_roi(self, roi_id: int) -> bool:
        with self.session() as s:
            roi = s.get(ROI, roi_id)
            if roi is None:
                return False
            s.delete(roi)
            s.commit()
            return True

    # ----------------------------------------------------------------- incidents
    def add_incident(
        self,
        incident_id: str,
        camera_id: str,
        kind: str,
        reason: str,
        confidence: float = 0.0,
        vlm_verdict: Optional[dict] = None,
        clip_url: str = "",
    ) -> None:
        with self.session() as s:
            s.add(
                Incident(
                    incident_id=incident_id,
                    camera_id=camera_id,
                    kind=kind,
                    reason=reason,
                    confidence=confidence,
                    vlm_verdict=json.dumps(vlm_verdict or {}),
                    clip_url=clip_url,
                )
            )
            s.commit()

    def list_incidents(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.session() as s:
            rows = (
                s.query(Incident)
                .order_by(Incident.id.desc())
                .limit(limit)
                .all()
            )
            out = []
            for r in rows:
                out.append(
                    {
                        "id": r.id,
                        "incident_id": r.incident_id,
                        "camera_id": r.camera_id,
                        "kind": r.kind,
                        "reason": r.reason,
                        "confidence": r.confidence,
                        "vlm_verdict": json.loads(r.vlm_verdict or "{}"),
                        "clip_url": r.clip_url,
                        "created_at": r.created_at,
                    }
                )
            return out

    # ----------------------------------------------------------------- settings
    def get_setting(self, key: str, default: Any = None) -> Any:
        with self.session() as s:
            row = s.get(Setting, key)
            if row is None:
                return default
            try:
                return json.loads(row.value)
            except json.JSONDecodeError:
                return default

    def set_setting(self, key: str, value: Any) -> None:
        with self.session() as s:
            row = s.get(Setting, key)
            if row is None:
                s.add(Setting(key=key, value=json.dumps(value)))
            else:
                row.value = json.dumps(value)
            s.commit()