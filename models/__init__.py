"""Model inference layer: Stage 1 (YOLO+ByteTrack) and Stage 2 (SmolVLM)."""

from .postprocess import (
    Detection,
    normalize_detections,
    apply_nms,
    confidence_filter,
    track_cleaner,
)
from .stage1_cv import Stage1Detector
from .stage2_vlm import VLMVerifier

__all__ = [
    "Detection",
    "normalize_detections",
    "apply_nms",
    "confidence_filter",
    "track_cleaner",
    "Stage1Detector",
    "VLMVerifier",
]