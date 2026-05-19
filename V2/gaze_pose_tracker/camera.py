"""
Background camera capture thread.

Runs in a daemon thread so the GUI never blocks on VideoCapture.read().
The frame queue has capacity 2: old frames are dropped to stay live.
"""
import threading
import queue
from typing import Optional

import cv2
import numpy as np

from config import CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT, CAMERA_FPS


def list_cameras(max_probe: int = 6) -> list[int]:
    """Return indices of cameras that can be opened (probes 0..max_probe-1)."""
    available = []
    for i in range(max_probe):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            available.append(i)
            cap.release()
    return available or [0]


class Camera:
    def __init__(self, index: int = CAMERA_INDEX):
        self._index = index
        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._queue: queue.Queue = queue.Queue(maxsize=2)
        self._running = False
        self._error: Optional[str] = None

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Open the camera and start the capture thread."""
        if self._running:
            return
        self._error = None
        self._cap = cv2.VideoCapture(self._index)
        if not self._cap.isOpened():
            self._error = f"Cannot open camera index {self._index}"
            raise RuntimeError(self._error)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self._cap.set(cv2.CAP_PROP_FPS,          CAMERA_FPS)
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="CameraCapture")
        self._thread.start()

    def stop(self) -> None:
        """Stop the capture thread and release the camera."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        # Drain the queue so stale frames don't reappear.
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def get_frame(self) -> Optional[np.ndarray]:
        """Return the most recent frame, or None if none is available."""
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def error(self) -> Optional[str]:
        return self._error

    def get_actual_size(self) -> tuple[int, int]:
        """Return (width, height) as reported by OpenCV (after start())."""
        if self._cap is None:
            return (FRAME_WIDTH, FRAME_HEIGHT)
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _loop(self) -> None:
        """Continuously read frames and push them onto the queue."""
        while self._running:
            if self._cap is None:
                break
            ret, frame = self._cap.read()
            if not ret:
                self._error = "Camera read failed"
                self._running = False
                break
            # Keep the queue fresh: drop the oldest frame if full.
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
            self._queue.put(frame)
