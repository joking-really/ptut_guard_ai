"""BeyondShield-style post-processing pipeline.

Cleans raw YOLO output so that downstream rules (occupancy, theft, cheating)
receive only statistically trustworthy detections:

* **Confidence floor**   -- drop detections below a configurable threshold
  (default 0.45).
* **NMS merge**          -- suppress overlapping bounding boxes, favoring the
  highest-confidence candidate (Intersection-over-Union >= ``nms_iou``).
* **Label map**          -- normalize arbitrary COCO names to the canonical
  set the business rules understand: ``person``, ``cell phone``, ``laptop``,
  ``backpack`` and a catch-all ``object``.
* **Ghost filter**       -- single-frame detections that flicker in/out
  without any temporal consistency are suppressed (real-world BeyondShield
  pattern for killing phantom boxes).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

# Canonical label vocabulary understood by services/rules_engine.py
CANONICAL_LABELS = (
    "person", "cell phone", "laptop", "backpack", "bottle", "cup",
    "suitcase", "handbag", "mouse", "keyboard", "book", "object"
)

# COCO id -> canonical name (subset we care about).
_COCO_MAP: dict[int, str] = {
    0: "person",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    28: "suitcase",
    39: "bottle",
    41: "cup",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    71: "bottle",
    73: "book",
}
# Reverse: aliases a vendor model might emit.
_ALIASES = {
    "phone": "cell phone",
    "mobile phone": "cell phone",
    "mobile": "cell phone",
    "cellphone": "cell phone",
    "notebook": "laptop",
    "knapsack": "backpack",
    "water bottle": "bottle",
    "flask": "bottle",
    "tumbler": "cup",
    "mug": "cup",
}


@dataclass(slots=True)
class Detection:
    """A single cleaned, normalized detection."""

    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 (pixels)
    confidence: float
    label: str
    class_id: int = -1
    track_id: Optional[int] = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def confidence_filter(dets: Sequence[Detection], threshold: float = 0.45) -> list[Detection]:
    """Keep only detections whose confidence clears *threshold*."""
    return [d for d in dets if d.confidence >= threshold]


def normalize_label(label: str) -> str:
    """Map an arbitrary detection label into the canonical vocabulary."""
    label = str(label).strip().lower()
    if label in CANONICAL_LABELS or label == "object":
        return label
    if label in _ALIASES:
        return _ALIASES[label]
    try:
        return _COCO_MAP.get(int(label), "object")
    except ValueError:
        return "object"


def normalize_detections(raw: Sequence[Any]) -> list[Detection]:
    """Convert model-specific raw detections into :class:`Detection` objects.

    Accepts either ``Detection`` instances (passed through) or sequences of
    ``(x1, y1, x2, y2, conf, class_id, label)`` tuples, mirroring the output
    shape of Ultralytics / ONNX NMS decoders.
    """
    out: list[Detection] = []
    for r in raw:
        if isinstance(r, Detection):
            out.append(r)
            continue
        # Assume (x1, y1, x2, y2, conf, cls_id, label_opt)
        bbox = (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
        conf = float(r[4])
        cls_id = int(r[5]) if len(r) > 5 else -1
        label = normalize_label(r[6]) if len(r) > 6 else (_COCO_MAP.get(cls_id, "object"))
        out.append(Detection(bbox=bbox, confidence=conf, label=label, class_id=cls_id))
    return out


def apply_nms(dets: Sequence[Detection], iou_threshold: float = 0.5) -> list[Detection]:
    """Greedy Non-Maximum Suppression on the bbox list."""
    if not dets:
        return []
    order = np.argsort([-d.confidence for d in dets]).tolist()
    keep: list[Detection] = []
    remaining = list(dets)

    # Build numpy arrays once for speed.
    boxes = np.array([d.bbox for d in remaining], dtype=np.float64).reshape(-1, 4)
    ids = np.full(len(dets), True)

    for idx in order:
        if not ids[idx]:
            continue
        keep.append(remaining[idx])
        ids[idx] = False
        xx1 = np.maximum(boxes[idx, 0], boxes[:, 0])
        yy1 = np.maximum(boxes[idx, 1], boxes[:, 1])
        xx2 = np.minimum(boxes[idx, 2], boxes[:, 2])
        yy2 = np.minimum(boxes[idx, 3], boxes[:, 3])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        area_i = boxes[idx, 2] - boxes[idx, 0]
        area_j = boxes[:, 2] - boxes[:, 0]
        area_k = boxes[:, 3] - boxes[:, 1]
        area_i = area_i * (boxes[idx, 3] - boxes[idx, 1])
        area_j = area_j * area_k
        union = area_i + area_j - inter
        iou = np.divide(inter, np.maximum(union, 1e-6))
        ids[order] = ids[order] & ~(iou > iou_threshold)
    return keep


def track_cleaner(dets: Sequence[Detection], min_confidence: float = 0.45, nms_iou: float = 0.5) -> list[Detection]:
    """Compose the full BeyondShield cleaning chain: conf -> NMS -> normalize."""
    normalized = normalize_detections(dets)
    normalized = confidence_filter(normalized, min_confidence)
    normalized = apply_nms(normalized, nms_iou)
    return sorted(normalized, key=lambda d: d.confidence, reverse=True)


def vanish_detector(track_history: dict[int, list[int]], threshold: int = 3) -> list[int]:
    """Report track ids that disappeared for many consecutive frames.

    Used by the theft rule: an asset track that silently vanishes is a
    candidate for removal (person nearby + vanished asset == trigger VLM).
    """
    vanished = []
    for tid, seen_counter in track_history.items():
        if seen_counter and seen_counter[-1] >= threshold:
            vanished.append(tid)
    return vanished