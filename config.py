"""PTUT Guard AI — Central Demo Configuration.

Every demo-tunable threshold and parameter lives in this single file.
All settings can be overridden via environment variables.
"""

from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# Stage 1 — Detection & Sampling
# ---------------------------------------------------------------------------
INFER_SIZE: int = int(os.environ.get("PTUT_INFER_SIZE", "416"))
SAMPLE_FPS: int = int(os.environ.get("PTUT_SAMPLE_FPS", "3"))
YOLO_WEIGHTS: str = os.environ.get("PTUT_YOLO", "yolov10n.pt")
PERSON_CONF: float = float(os.environ.get("PTUT_PERSON_CONF", "0.35"))
ASSET_CONF: float = float(os.environ.get("PTUT_ASSET_CONF", "0.30"))
ENABLE_POSE: bool = os.environ.get("PTUT_ENABLE_POSE", "false").lower() in ("true", "1", "yes")

# ---------------------------------------------------------------------------
# Scenario 1 — Restricted Zone Intrusion
# ---------------------------------------------------------------------------
ZONE_DEBOUNCE_FRAMES: int = int(os.environ.get("PTUT_ZONE_DEBOUNCE_FRAMES", "3"))
ZONE_COOLDOWN_S: float = float(os.environ.get("PTUT_ZONE_COOLDOWN_S", "20.0"))

# ---------------------------------------------------------------------------
# Scenario 2 — Asset Removal / Theft Watch
# (laptop, cell phone, bottle, backpack, cup, handbag, suitcase, mouse, book)
# ---------------------------------------------------------------------------
ASSET_REGISTER_FRAMES: int = int(os.environ.get("PTUT_ASSET_REGISTER_FRAMES", "4"))
ASSET_ABSENT_FRAMES: int = int(os.environ.get("PTUT_ASSET_ABSENT_FRAMES", "5"))
ASSET_PERSON_WINDOW_S: float = float(os.environ.get("PTUT_ASSET_PERSON_WINDOW_S", "6.0"))
ASSET_PERSON_RADIUS_PX: float = float(os.environ.get("PTUT_ASSET_PERSON_RADIUS_PX", "120.0"))
ASSET_COOLDOWN_S: float = float(os.environ.get("PTUT_ASSET_COOLDOWN_S", "20.0"))
ASSET_CLASSES: set[str] = {
    "backpack", "laptop", "cell phone", "bottle", "cup",
    "suitcase", "handbag", "mouse", "keyboard", "book", "object"
}

# ---------------------------------------------------------------------------
# Scenario 3 — Loitering / Sustained Presence
# ---------------------------------------------------------------------------
DWELL_THRESHOLD_S: float = float(os.environ.get("PTUT_DWELL_THRESHOLD_S", "8.0"))
DWELL_TRACK_GRACE_S: float = float(os.environ.get("PTUT_DWELL_TRACK_GRACE_S", "2.0"))
DWELL_COOLDOWN_S: float = float(os.environ.get("PTUT_DWELL_COOLDOWN_S", "25.0"))

# ---------------------------------------------------------------------------
# Stage 2 — VLM Dual Backend
# ---------------------------------------------------------------------------
VLM_BACKEND: str = os.environ.get("PTUT_VLM_BACKEND", "local")  # "local" | "cloud"
VLM_MODEL: str = os.environ.get("PTUT_VLM", "HuggingFaceTB/SmolVLM-256M-Instruct")
VLM_KEYFRAMES: int = int(os.environ.get("PTUT_VLM_KEYFRAMES", "1"))
VLM_CLOUD_TIMEOUT_S: float = float(os.environ.get("PTUT_VLM_CLOUD_TIMEOUT_S", "10.0"))
VLM_ENDPOINT: str = os.environ.get("PTUT_VLM_ENDPOINT", "")

# ---------------------------------------------------------------------------
# Anomaly debouncing / broadcasts
# ---------------------------------------------------------------------------
ANOMALY_COOLDOWN_S: float = float(os.environ.get("PTUT_ANOMALY_COOLDOWN", "12.0"))
OCCUPANCY_BROADCAST_S: float = 1.0
