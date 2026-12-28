"""Multi-threaded downscaled frame reader.

Each camera gets its own dedicated reader thread so that a slow/frozen RTSP
source never blocks the pipeline for every other camera.  Raw frames are:

* decoded with OpenCV's FFmpeg backend (``cv2.VideoCapture``),
* downscaled to a fixed working resolution (default ``640x640``),
* throttled to a fixed analysis rate (default 5 FPS).

The reader exposes a non-blocking, drop-oldest API (``read_latest``) plus a
thread-safe ring submission used by the inference pipeline.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional

from .discovery import CameraInfo

try:  # optionally heavy -- required only for actual stream decoding
    import cv2
    _CV2_OK = True
except Exception:  # pragma: no cover - environment dependent
    cv2 = None
    _CV2_OK = False


@dataclass(slots=True)
class VideoFrame:
    """One decoded, downscaled frame tagged with timing metadata."""

    camera_id: str
    frame: "cv2.MatLike | None"
    width: int
    height: int
    timestamp: float  # MONOTONIC clock seconds
    utc_time: float  # POSIX time for logging / VLM clip stamps
    index: int = 0  # global sequence counter within this stream


@dataclass(slots=True)
class StreamTask:
    """State bundle for a single camera reader worker."""

    camera: CameraInfo
    camera_id: str
    width: int = 640
    height: int = 640
    fps: int = 5

    cap: "cv2.VideoCapture | None" = None
    running: bool = False
    last_error: Optional[str] = None
    frame_index: int = 0
    ring: Deque[VideoFrame] = field(default_factory=lambda: deque(maxlen=16))
    lock: threading.Lock = field(default_factory=threading.Lock)


class StreamManager:
    """Owns a pool of :class:`StreamTask` workers and the thread lifecycle."""

    def __init__(self, width: int = 640, height: int = 640, fps: int = 5, buffer: int = 16) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self._tasks: dict[str, StreamTask] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._buffer = buffer

    # ------------------------------------------------------------------ lifecycle
    def start(self, camera: CameraInfo, camera_id: str | None = None) -> str:
        """Begin a reader thread for *camera*; returns its camera id."""
        cid = camera_id or camera.ip
        if cid in self._tasks and self._tasks[cid].running:
            return cid
        if not _CV2_OK:
            task = StreamTask(camera=camera, camera_id=cid, width=self.width, height=self.height, fps=self.fps)
            task.running = False
            task.last_error = "opencv (cv2) is not installed; install requirements.txt to decode streams"
            self._tasks[cid] = task
            return cid

        task = StreamTask(
            camera=camera,
            camera_id=cid,
            width=self.width,
            height=self.height,
            fps=self.fps,
        )
        self._tasks[cid] = task
        worker = threading.Thread(
            target=self._run_loop,
            args=(task,),
            name=f"stream-{cid}",
            daemon=True,
        )
        self._threads[cid] = worker
        worker.start()
        return cid

    def stop(self, camera_id: str) -> None:
        task = self._tasks.get(camera_id)
        if task is not None:
            task.running = False
        thread = self._threads.get(camera_id)
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        self._tasks.pop(camera_id, None)
        self._threads.pop(camera_id, None)

    def stop_all(self) -> None:
        for cid in list(self._tasks.keys()):
            self.stop(cid)

    # ------------------------------------------------------------- workers
    def _run_loop(self, task: StreamTask) -> None:
        raw_url = (task.camera.rtsp_url or task.camera.ip or "").strip()
        is_file = False
        source: int | str

        # Check for integer webcam device index or "webcam" alias
        if raw_url.isdigit() or raw_url == "0":
            source = int(raw_url)
        elif raw_url.lower() in ("webcam", "default", "camera0"):
            source = 0
        elif os.path.isfile(raw_url) or raw_url.lower().endswith((".mp4", ".avi", ".mkv", ".mov")):
            source = raw_url
            is_file = True
        elif not raw_url.startswith("rtsp://") and not raw_url.startswith("http"):
            if task.camera.ip.isdigit():
                source = int(task.camera.ip)
            else:
                source = f"rtsp://{task.camera.ip}:554/"
        else:
            source = raw_url

        def _open_capture(src: int | str) -> cv2.VideoCapture:
            if isinstance(src, int) and sys.platform.startswith("win"):
                c = cv2.VideoCapture(src, cv2.CAP_DSHOW)
                if c.isOpened():
                    return c
            return cv2.VideoCapture(src)

        cap = _open_capture(source)
        task.cap = cap
        consecutive_failures = 0

        task.running = True
        interval = 1.0 / max(1, task.fps)

        while task.running:
            start = time.monotonic()
            ok = False
            frame = None

            if cap is not None and cap.isOpened():
                ok, frame = cap.read()

            if not ok or frame is None:
                consecutive_failures += 1
                if is_file and cap is not None:
                    # Auto-loop video files for continuous demonstration
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()

                if not ok or frame is None:
                    # Attempt automatic camera reconnection if webcam dropped
                    if consecutive_failures >= 4:
                        if cap is not None:
                            try:
                                cap.release()
                            except Exception:
                                pass
                        time.sleep(0.5)
                        cap = _open_capture(source)
                        task.cap = cap
                        consecutive_failures = 0
                    time.sleep(0.1)
                    continue

            consecutive_failures = 0
            small = cv2.resize(frame, (task.width, task.height), interpolation=cv2.INTER_AREA)
            task.frame_index += 1
            vf = VideoFrame(
                camera_id=task.camera_id,
                frame=small,
                width=task.width,
                height=task.height,
                timestamp=time.monotonic(),
                utc_time=time.time(),
                index=task.frame_index,
            )
            with task.lock:
                task.ring.append(vf)

            elapsed = time.monotonic() - start
            sleep_for = interval - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    # --------------------------------------------------------------- readers
    def read_latest(self, camera_id: str) -> Optional[VideoFrame]:
        """Return the most recent frame for *camera_id*.

        Old frames are dropped (only the newest is kept) and an empty ring
        yields ``None`` instead of raising.
        """
        task = self._tasks.get(camera_id)
        if task is None:
            return None
        with task.lock:
            if not task.ring:
                return None
            return task.ring[-1]

    def read_drain(self, camera_id: str, max_frames: int = 4) -> list[VideoFrame]:
        """Pop up to *max_frames* most-recent frames (FIFO) for a clip burst."""
        task = self._tasks.get(camera_id)
        if task is None:
            return []
        with task.lock:
            n = min(max_frames, len(task.ring))
            return [task.ring[-(i + 1)] for i in range(n)]

    def stats(self) -> dict:
        out: dict[str, dict] = {}
        for cid, task in self._tasks.items():
            out[cid] = {
                "running": task.running,
                "error": task.last_error,
                "queue_depth": len(task.ring),
                "frame_index": task.frame_index,
            }
        return out

    @property
    def active_camera_ids(self) -> list[str]:
        return [cid for cid, t in self._tasks.items() if t.running]