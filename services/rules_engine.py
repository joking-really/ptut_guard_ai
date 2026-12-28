"""Business logic & anomaly triggers.

Implements the three core demonstration scenarios:
* Scenario 1: Restricted Zone Intrusion (feet in polygon, 3-frame debounce, 25s cooldown)
* Scenario 2: Asset Removal (5-frame registration, 7-frame absence, person nearby within 5s, 30s cooldown)
* Scenario 3: Loitering / Sustained Presence (8.0s continuous dwell timer with live UI telemetry)

All thresholds and timings are driven by config.py.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import config
from models.postprocess import Detection

log = logging.getLogger("ptut.rules")


def point_in_polygon(pt: Tuple[float, float], polygon: List[Tuple[float, float]] | List[List[float]]) -> bool:
    """Ray-casting point-in-polygon test."""
    x, y = pt
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i][0], polygon[i][1]
        xj, yj = polygon[j][0], polygon[j][1]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / ((yj - yi) + 1e-9) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def point_distance_to_polygon(pt: Tuple[float, float], polygon: List[Tuple[float, float]] | List[List[float]]) -> float:
    """Distance from point to closest edge or inside polygon (returns 0.0 if inside)."""
    if point_in_polygon(pt, polygon):
        return 0.0
    px, py = pt
    min_dist = float("inf")
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i][0], polygon[i][1]
        x2, y2 = polygon[(i + 1) % n][0], polygon[(i + 1) % n][1]
        dx, dy = x2 - x1, y2 - y1
        if dx == 0 and dy == 0:
            dist = math.hypot(px - x1, py - y1)
        else:
            t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
            proj_x = x1 + t * dx
            proj_y = y1 + t * dy
            dist = math.hypot(px - proj_x, py - proj_y)
        min_dist = min(min_dist, dist)
    return min_dist


@dataclass(slots=True)
class AnomalyEvidence:
    """A candidate anomaly handed off to the VLM verifier."""

    kind: str  # "unauthorized" | "theft" | "loitering" | "cheating"
    camera_id: str
    text_reason: str
    prompt: str
    evidence: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "camera_id": self.camera_id,
            "reason": self.text_reason,
            "prompt": self.prompt,
            "evidence": self.evidence,
        }


class CameraRules:
    """Per-camera stateful rules and temporal assessment."""

    def __init__(self, camera_id: str, fps: float = 3.0) -> None:
        self.camera_id = str(camera_id)
        self.fps = fps
        self.occupancy = 0
        self.room_count = 0

        # ROIs per camera
        self._rooms: List[List[List[float]]] = []
        self._forbidden: List[List[List[float]]] = []
        self._assets: List[List[List[float]]] = []
        self._zone_names: Dict[str, str] = {}

        # Scenario 1 state: (track_id, zone_idx) -> consecutive_frames_in_zone
        self._zone_consecutive: Dict[Tuple[int, int], int] = {}
        self._zone_last_alert: Dict[Tuple[int, int], float] = {}

        # Scenario 2 state:
        # track_id -> {"class": str, "zone_idx": int, "bbox": tuple, "consecutive_present": int, "last_seen": float, "registered": bool}
        self._asset_tracker: Dict[int, dict] = {}
        self._asset_last_alert: Dict[int, float] = {}
        # Recent person history: list of (timestamp, center_pt, bbox)
        self._recent_persons: List[Tuple[float, Tuple[float, float], Tuple[float, float, float, float]]] = []

        # Scenario 3 state:
        # (track_id, zone_idx) -> {"first_seen": float, "last_seen": float, "accumulated_s": float, "alerted": bool}
        self._dwell_tracker: Dict[Tuple[int, int], dict] = {}
        self._dwell_last_alert: Dict[Tuple[int, int], float] = {}

        # Legacy / Cheating state
        self.head_angle_state: Dict[int, Tuple[float, float]] = {}

    # ------------------------------------------------------------------ ROI setters
    def set_room_rois(self, rois: List[List[List[float]]], labels: Optional[List[str]] = None) -> None:
        self._rooms = rois

    def set_forbidden_rois(self, rois: List[List[List[float]]], labels: Optional[List[str]] = None) -> None:
        self._forbidden = rois
        if labels:
            for i, lbl in enumerate(labels):
                self._zone_names[f"forbidden_{i}"] = lbl or f"Zone {chr(65 + i)}"

    def set_asset_rois(self, rois: List[List[List[float]]], labels: Optional[List[str]] = None) -> None:
        self._assets = rois
        if labels:
            for i, lbl in enumerate(labels):
                self._zone_names[f"asset_{i}"] = lbl or f"Asset Area {i + 1}"

    # ------------------------------------------------------------------ assess
    def assess(self, dets: List[Detection], pose: List[dict], camera_id: str = "") -> List[AnomalyEvidence]:
        now = time.monotonic()
        cid = camera_id or self.camera_id
        cid = str(cid)

        # Filter by confidence floors defined in config.py
        persons = [d for d in dets if d.label == "person" and d.confidence >= config.PERSON_CONF]
        assets = [d for d in dets if d.label in config.ASSET_CLASSES and d.confidence >= config.ASSET_CONF]
        phones = [d for d in dets if d.label == "cell phone" and d.confidence >= 0.40]

        self.occupancy = len(persons)
        self.room_count = len([p for p in persons if any(point_in_polygon(p.center, poly) for poly in self._rooms)])

        # Maintain person history for Scenario 2
        for p in persons:
            self._recent_persons.append((now, p.center, p.bbox))
        # Prune person history older than window
        self._recent_persons = [item for item in self._recent_persons if now - item[0] <= config.ASSET_PERSON_WINDOW_S]

        triggers: List[AnomalyEvidence] = []

        # =========================================================================
        # SCENARIO 1 — Restricted Zone Intrusion (Anchor)
        # =========================================================================
        # Rule: Person feet (bottom-centre of bbox) inside forbidden polygon for >= ZONE_DEBOUNCE_FRAMES
        active_zone_tracks: Set[Tuple[int, int]] = set()

        for p in persons:
            tid = p.track_id if p.track_id is not None else 0
            # Bottom-centre of bbox approximates feet position
            feet_pt = ((p.bbox[0] + p.bbox[2]) / 2.0, p.bbox[3])

            for zidx, poly in enumerate(self._forbidden):
                if point_in_polygon(feet_pt, poly):
                    key = (tid, zidx)
                    active_zone_tracks.add(key)
                    self._zone_consecutive[key] = self._zone_consecutive.get(key, 0) + 1

                    if self._zone_consecutive[key] >= config.ZONE_DEBOUNCE_FRAMES:
                        last_fire = self._zone_last_alert.get(key, 0.0)
                        if now - last_fire >= config.ZONE_COOLDOWN_S:
                            self._zone_last_alert[key] = now
                            zone_label = self._zone_names.get(f"forbidden_{zidx}", f"Restricted Area {chr(65 + zidx)}")
                            prompt_text = (
                                "Inspect these surveillance frames. A person has entered a restricted/forbidden zone. "
                                "Answer strictly as JSON: "
                                '{"suspicious": true, "category": "unauthorized", '
                                '"confidence": 0.95, "reason": "Person entered marked restricted area."}'
                            )
                            triggers.append(
                                AnomalyEvidence(
                                    kind="unauthorized",
                                    camera_id=cid,
                                    text_reason=f"Person (Track #{tid}) entered {zone_label}",
                                    prompt=prompt_text,
                                    evidence={"track_id": tid, "zone_idx": zidx, "feet": feet_pt},
                                )
                            )

        # Clear consecutive frames for tracks no longer in zone
        for key in list(self._zone_consecutive.keys()):
            if key not in active_zone_tracks:
                self._zone_consecutive[key] = 0

        # =========================================================================
        # SCENARIO 3 — Loitering / Sustained Presence
        # =========================================================================
        # Rule: Continuous dwell time in forbidden zone >= DWELL_THRESHOLD_S (8.0s)
        for p in persons:
            tid = p.track_id if p.track_id is not None else 0
            feet_pt = ((p.bbox[0] + p.bbox[2]) / 2.0, p.bbox[3])

            for zidx, poly in enumerate(self._forbidden):
                key = (tid, zidx)
                if point_in_polygon(feet_pt, poly):
                    if key not in self._dwell_tracker:
                        self._dwell_tracker[key] = {
                            "first_seen": now,
                            "last_seen": now,
                            "accumulated_s": 0.0,
                            "alerted": False,
                        }
                    else:
                        dentry = self._dwell_tracker[key]
                        dt = now - dentry["last_seen"]
                        if dt <= config.DWELL_TRACK_GRACE_S:
                            dentry["accumulated_s"] += dt
                        else:
                            dentry["accumulated_s"] = 0.0
                        dentry["last_seen"] = now

                        if (
                            dentry["accumulated_s"] >= config.DWELL_THRESHOLD_S
                            and not dentry["alerted"]
                        ):
                            last_fire = self._dwell_last_alert.get(key, 0.0)
                            if now - last_fire >= config.DWELL_COOLDOWN_S:
                                dentry["alerted"] = True
                                self._dwell_last_alert[key] = now
                                zone_label = self._zone_names.get(f"forbidden_{zidx}", f"Zone {chr(65 + zidx)}")
                                prompt_text = (
                                    f"Inspect these surveillance frames. A person has been loitering for "
                                    f"{dentry['accumulated_s']:.1f} seconds inside a restricted area. "
                                    "Answer strictly as JSON: "
                                    '{"suspicious": true, "category": "unauthorized", '
                                    '"confidence": 0.90, "reason": "Sustained loitering in restricted zone."}'
                                )
                                triggers.append(
                                    AnomalyEvidence(
                                        kind="unauthorized",
                                        camera_id=cid,
                                        text_reason=f"Loitering detected: Person (Track #{tid}) dwelt {dentry['accumulated_s']:.1f}s in {zone_label}",
                                        prompt=prompt_text,
                                        evidence={"track_id": tid, "dwell_s": dentry["accumulated_s"], "zone": zone_label},
                                    )
                                )

        # Prune stale dwell entries
        for key, dentry in list(self._dwell_tracker.items()):
            if now - dentry["last_seen"] > config.DWELL_TRACK_GRACE_S + 2.0:
                self._dwell_tracker.pop(key, None)

        # =========================================================================
        # SCENARIO 2 — Asset Removal (Theft Watch)
        # =========================================================================
        # Rule: Object in asset zone for >= ASSET_REGISTER_FRAMES -> registered
        #       Registered object absent for >= ASSET_ABSENT_FRAMES while person was nearby in last window -> theft alert
        seen_asset_ids: Set[int] = set()

        for a in assets:
            atid = a.track_id if a.track_id is not None else 0
            seen_asset_ids.add(atid)
            apt = a.center

            # Find matching asset ROI (or whole screen if no ROI is explicitly set)
            matched_zidx = -1
            if self._assets:
                for zidx, poly in enumerate(self._assets):
                    if point_in_polygon(apt, poly):
                        matched_zidx = zidx
                        break
            else:
                matched_zidx = 0  # Whole view is monitored

            if matched_zidx >= 0:
                if atid not in self._asset_tracker:
                    self._asset_tracker[atid] = {
                        "class": a.label,
                        "zone_idx": matched_zidx,
                        "bbox": a.bbox,
                        "consecutive_present": 1,
                        "consecutive_absent": 0,
                        "last_seen": now,
                        "registered": False,
                    }
                else:
                    entry = self._asset_tracker[atid]
                    entry["consecutive_present"] += 1
                    entry["consecutive_absent"] = 0
                    entry["last_seen"] = now
                    entry["bbox"] = a.bbox
                    entry["class"] = a.label
                    if entry["consecutive_present"] >= config.ASSET_REGISTER_FRAMES:
                        entry["registered"] = True
            elif atid in self._asset_tracker:
                self._asset_tracker[atid]["consecutive_absent"] += 1

        # Check absent assets for removal trigger
        for atid, entry in list(self._asset_tracker.items()):
            if atid not in seen_asset_ids:
                entry["consecutive_absent"] += 1

            if entry["registered"] and entry["consecutive_absent"] >= config.ASSET_ABSENT_FRAMES:
                # Check if a person was near this asset or on screen in the recent window
                person_near = len(self._recent_persons) > 0
                last_fire = self._asset_last_alert.get(atid, 0.0)
                if person_near and (now - last_fire >= config.ASSET_COOLDOWN_S):
                    self._asset_last_alert[atid] = now
                    obj_name = entry["class"]
                    prompt_text = (
                        f"Inspect these surveillance frames. A protected {obj_name} was removed from the asset zone "
                        "while a person was present nearby. "
                        "Answer strictly as JSON: "
                        '{"suspicious": true, "category": "theft", '
                        f'"confidence": 0.95, "reason": "{obj_name.capitalize()} removed from protected area while person was present."}}'
                    )
                    triggers.append(
                        AnomalyEvidence(
                            kind="theft",
                            camera_id=cid,
                            text_reason=f"Theft detected: Protected {obj_name} (Track #{atid}) removed while person was nearby",
                            prompt=prompt_text,
                            evidence={"track_id": atid, "asset_class": obj_name, "last_bbox": entry["bbox"]},
                        )
                    )
                # Remove from tracking after alert or prolonged absence
                if entry["consecutive_absent"] >= config.ASSET_ABSENT_FRAMES + 10:
                    self._asset_tracker.pop(atid, None)

        return triggers

    # ------------------------------------------------------------------ telemetry
    def get_dwell_telemetry(self) -> List[dict]:
        """Return live dwell timers for camera tile overlays."""
        now = time.monotonic()
        out = []
        for (tid, zidx), dentry in self._dwell_tracker.items():
            if now - dentry["last_seen"] <= config.DWELL_TRACK_GRACE_S:
                accum = dentry["accumulated_s"]
                zone_name = self._zone_names.get(f"forbidden_{zidx}", f"Zone {chr(65 + zidx)}")
                out.append({
                    "track_id": tid,
                    "zone": zone_name,
                    "dwell_s": round(accum, 1),
                    "target_s": config.DWELL_THRESHOLD_S,
                    "progress": min(1.0, round(accum / config.DWELL_THRESHOLD_S, 2)),
                })
        return out

    def get_asset_telemetry(self) -> List[dict]:
        """Return live registered asset states for camera tile overlays."""
        out = []
        for atid, entry in self._asset_tracker.items():
            out.append({
                "track_id": atid,
                "label": entry["class"],
                "registered": entry["registered"],
                "present_frames": entry["consecutive_present"],
                "absent_frames": entry["consecutive_absent"],
            })
        return out


class RulesEngine:
    """Registry of per-camera rule contexts."""

    def __init__(self) -> None:
        self._cameras: dict[str, CameraRules] = {}

    def get(self, camera_id: str) -> CameraRules:
        cid = str(camera_id)
        if cid not in self._cameras:
            self._cameras[cid] = CameraRules(camera_id=cid, fps=float(config.SAMPLE_FPS))
        return self._cameras[cid]

    def set_rooms(self, camera_id: str, rois: List[List[List[float]]], labels: Optional[List[str]] = None) -> None:
        self.get(camera_id).set_room_rois(rois, labels)

    def set_forbidden(self, camera_id: str, rois: List[List[List[float]]], labels: Optional[List[str]] = None) -> None:
        self.get(camera_id).set_forbidden_rois(rois, labels)

    def set_assets(self, camera_id: str, rois: List[List[List[float]]], labels: Optional[List[str]] = None) -> None:
        self.get(camera_id).set_asset_rois(rois, labels)

    def occupancy_snapshot(self) -> dict[str, int]:
        return {cid: r.occupancy for cid, r in self._cameras.items()}

    def get_telemetry(self, camera_id: str) -> dict:
        r = self.get(camera_id)
        return {
            "dwell": r.get_dwell_telemetry(),
            "assets": r.get_asset_telemetry(),
            "occupancy": r.occupancy,
        }

    def reset(self, camera_id: str) -> None:
        self._cameras.pop(str(camera_id), None)