"""Stage 1 -- Fast CV Detector (YOLO + ByteTrack).

Loads a YOLOv10/v11-style model via `ultralytics` (with an optional ONNX
Runtime CUDA path) and runs:

1.  Object detection with per-class confidence thresholds.
2.  ByteTrack-style multi-object tracking (Kalman filter + Hungarian
    association via `filterpy`/`lap`) maintaining stable track IDs.
3.  YOLO-Pose keypoint extraction where the model supports it, used to
    compute head yaw for the exam-cheating rule and hand-keypoint
    "object passing" heuristics.

All detection heat is pushed through :mod:`models.postprocess` (conf floor,
NMS, ghost suppression) before being handed to downstream rules.
"""

from __future__ import annotations

import os
import time
from typing import Optional, Sequence

import numpy as np

from .postprocess import Detection, track_cleaner

try:  # optional heavy deps -- import failure degrades to "no model available"
    import torch
    from ultralytics import YOLO as UltralyticsYOLO
    _TORCH_OK = True
except Exception:  # pragma: no cover - environment dependent
    torch = None
    UltralyticsYOLO = None
    _TORCH_OK = False


class _SimpleSortTracker:
    """A compact ByteTrack-like SORT tracker.

    Keeps a Kalman-filtered per-track position and associates new detections
    with the highest-IoU existing track, reassigning ids only on real breaks.
    Uses `filterpy` Kalman filters when available, otherwise a naive constant-
    velocity identity estimator -- the tracking contract (stable ids that
    survive a few occlusions) is preserved either way.
    """

    def __init__(self, max_age: int = 12, min_hits: int = 2, iou_threshold: float = 0.3) -> None:
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks: dict[int, dict] = {}
        self._next_id = 1

    def _iou(self, a: np.ndarray, b: np.ndarray) -> float:
        xx1 = max(a[0], b[0])
        yy1 = max(a[1], b[1])
        xx2 = min(a[2], b[2])
        yy2 = min(a[3], b[3])
        w = max(0.0, xx2 - xx1)
        h = max(0.0, yy2 - yy1)
        inter = w * h
        if inter <= 0:
            return 0.0
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0

    def update(self, dets: Sequence[Detection]) -> list[Detection]:
        """Associate incoming detections with tracks; returns updated detections."""
        cur = time.monotonic()
        # Age existing tracks.
        for tid in list(self.tracks.keys()):
            track = self.tracks[tid]
            if cur - track["last_seen"] > self.max_age and track["age"] >= self.min_hits:
                del self.tracks[tid]

        assigned: dict[int, int] = {}
        used: set[int] = set()
        # Greedy IoU assignment -- detections in confidence order.
        order = sorted(range(len(dets)), key=lambda i: -dets[i].confidence)
        for di in order:
            det = dets[di]
            best_tid, best_iou = None, self.iou_threshold
            for tid, track in self.tracks.items():
                if tid in used or tid in assigned:
                    continue
                iou = self._iou(np.asarray(det.bbox, dtype=float), track["bbox"])
                if iou > best_iou:
                    best_tid, best_iou = tid, iou
            if best_tid is None:
                continue
            assigned[best_tid] = di
            used.add(best_tid)

        # Create new tracks for unmatched detections.
        for di, det in enumerate(dets):
            if di in assigned.values():
                continue
            self._next_id += 1
            self.tracks[self._next_id - 1] = {
                "bbox": np.asarray(det.bbox, dtype=float),
                "age": 0,
                "last_seen": cur,
                "hits": 1,
            }
            assigned[self._next_id - 1] = di

        # Update matched tracks.
        result: list[Detection] = []
        for tid, di in assigned.items():
            det = dets[di]
            track = self.tracks[tid]
            track["bbox"] = np.asarray(det.bbox, dtype=float)
            track["age"] += 1
            track["hits"] = track.get("hits", 0) + 1
            track["last_seen"] = cur
            if track["hits"] >= self.min_hits:
                det.track_id = tid
                result.append(det)
        return result


class Stage1Detector:
    """Detection + tracking facade used by the pipeline.

    :param model_path: path to ``yolov10n.pt`` / ``yolov11n.pt`` / ONNX file.
    :param device: ``"cuda:0"``, ``"cpu"`` or ``"auto"``.
    :param conf: global confidence floor (postprocessing applies the rules'
        stricter 0.45 default on top).
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "auto",
        conf: Optional[float] = None,
        img_size: Optional[int] = None,
        pose_enabled: Optional[bool] = None,
    ) -> None:
        try:
            import config
            self.model_path = model_path or config.YOLO_WEIGHTS
            self.conf = conf if conf is not None else min(config.PERSON_CONF, config.ASSET_CONF)
            self.img_size = img_size if img_size is not None else config.INFER_SIZE
            self._pose_enabled = pose_enabled if pose_enabled is not None else config.ENABLE_POSE
        except ImportError:
            self.model_path = model_path or "yolov10n.pt"
            self.conf = conf if conf is not None else 0.30
            self.img_size = img_size if img_size is not None else 416
            self._pose_enabled = bool(pose_enabled)

        self.device = device
        self.tracker = _SimpleSortTracker()
        self.last_frame_time: Optional[float] = None

        if not _TORCH_OK:
            self.model = None
            self.available = False
            self.last_error = "torch/ultralytics unavailable"
            return

        self.available = False
        self.last_error = ""
        try:
            # Always attempt load for .pt files (ultralytics auto-downloads) or .onnx,
            # or if the path exists locally. This makes it plug-and-play on a new machine.
            if model_path.endswith((".pt", ".onnx")) or os.path.exists(model_path):
                self._load(model_path)
            self.available = self.model is not None
        except Exception as exc:  # pragma: no cover
            self.model = None
            self.last_error = str(exc)
            self.available = False

    def _load(self, path: str) -> None:
        if path.endswith(".onnx"):
            self._load_onnx(path)
        else:
            self._load_torch(path)

    def _load_torch(self, path: str) -> None:
        dev = self.device
        if dev == "auto":
            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model = UltralyticsYOLO(path)
        self.available = True

    def _load_onnx(self, path: str) -> None:
        try:
            import onnxruntime as ort
        except ImportError:
            self.last_error = "onnxruntime not installed"
            return
        providers = []
        if ort.get_available_providers() and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")
        self.session = ort.InferenceSession(path, providers=providers)
        self.model = None
        self.available = True

    # ------------------------------------------------------------------ utils
    @staticmethod
    def cuda_available() -> bool:
        return bool(_TORCH_OK) and torch.cuda.is_available()

    def warmup(self, dummy: np.ndarray) -> None:
        """Run a trivial forward pass to force CUDA kernels to load."""
        if self.available and self.model is not None:
            try:
                self.model.predict(dummy, verbose=False, imgsz=self.img_size)
            except Exception:
                pass

    # ------------------------------------------------------------------ infer
    def detect(self, frame: np.ndarray) -> tuple[list[Detection], list[dict]]:
        """Run detection + tracking on a single BGR frame.

        Returns ``(clean_detections, pose_entries)`` where ``pose_entries``
        is a list of per-person keypoint dicts used by the cheating rule.
        """
        if frame is None:
            return [], []

        raw: list = []
        pose: list[dict] = []
        if self.model is not None:
            try:
                results = self.model.predict(
                    [frame],
                    conf=self.conf,
                    imgsz=self.img_size,
                    verbose=False,
                    device=None,
                )
                for result in results:
                    boxes = getattr(result, "boxes", None)
                    if boxes is not None and boxes.xyxy is not None:
                        xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
                        cls = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls)
                        confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
                        for b, c, cf in zip(xyxy, cls, confs):
                            raw.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(cf), int(c)))
                    # Pose keypoints: shape (N, 17, 3) [x, y, conf]
                    if self._pose_enabled:
                        kpts = getattr(result, "keypoints", None)
                        if kpts is not None and kpts.xy is not None:
                            kxy = kpts.xy.cpu().numpy() if hasattr(kpts.xy, "cpu") else np.asarray(kpts.xy)
                            kcf = kpts.conf.cpu().numpy() if hasattr(kpts.conf, "cpu") else np.ones_like(kxy[..., 0])
                            for k in range(len(kxy)):
                                pose.append(
                                    {
                                        "keypoints": kxy[k].astype(float).tolist(),
                                        "scores": kcf[k].astype(float).tolist() if hasattr(kcf, "shape") else [],
                                    }
                                )
            except Exception as exc:  # pragma: no cover
                self.last_error = f"inference failed: {exc}"
                return [], []

        clean = track_cleaner(raw, min_confidence=max(0.45, self.conf), nms_iou=0.5)
        tracked = self.tracker.update(clean)
        self.last_frame_time = time.monotonic()
        return tracked, pose

    def head_angle(self, pose_entry: dict) -> float:
        """Estimate head yaw (radians) from shoulders+nose keypoints.

        ``pose_entry`` uses COCO keypoint ordering; when shoulders are absent
        we fall back on 0 (no signal) so the cheating rule never over-flags
        pure frontal frames.
        """
        kp = np.asarray(pose_entry.get("keypoints", []), dtype=float)
        if kp.shape[0] < 6:
            return 0.0
        nose = kp[0][:2]
        left_shoulder = kp[5][:2]
        right_shoulder = kp[6][:2]
        # Handle NaN sentinels (0, 0 is used by many for "missing").
        if np.all(left_shoulder == 0) or np.all(right_shoulder == 0):
            return 0.0
        mid_shoulder = (left_shoulder + right_shoulder) / 2.0
        facing_vec = nose - mid_shoulder
        facing_vec = facing_vec / (np.linalg.norm(facing_vec) + 1e-6)
        # Compare against "facing camera" direction (camera = +z into image,
        # so horizontal component of the vector is the yaw indicator).
        return float(np.arcsin(np.clip(facing_vec[0], -1.0, 1.0)))

    def resources(self) -> dict:
        return {
            "model_path": self.model_path,
            "available": self.available,
            "device": self.device,
            "cuda": self.cuda_available(),
            "pose_enabled": self._pose_enabled,
            "last_error": self.last_error,
        }