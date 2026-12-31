"""Live video capture sources: Screen ROI (mss), Webcam (cv2), and Synthetic test source."""

from __future__ import annotations

import time
from threading import Event, Thread

import cv2
import numpy as np

from msm_engine.core.bus import DropOldestQueue
from msm_engine.core.types import FramePacket, RoiRect


def downscale_rgb(rgb: np.ndarray, max_width: int = 640) -> np.ndarray:
    """Downscale an RGB uint8 image preserving aspect ratio if width > max_width."""
    h, w = rgb.shape[:2]
    if w <= max_width or max_width <= 0:
        return rgb
    scale = max_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(rgb, (max_width, new_h), interpolation=cv2.INTER_AREA)


class ScreenRoiVideoSource:
    """Captures a screen region-of-interest via `mss` into a bounded drop-oldest queue."""

    def __init__(
        self,
        roi: RoiRect,
        *,
        fps_target: int = 30,
        max_width: int = 640,
    ) -> None:
        self._roi = roi
        self._fps_target = max(1, fps_target)
        self._max_width = max_width
        self._queue: DropOldestQueue[FramePacket] = DropOldestQueue(maxsize=2)
        self._stop = Event()
        self._thread: Thread | None = None

    @property
    def source_name(self) -> str:
        r = self._roi
        return f"screen_roi:{r.x},{r.y},{r.width}x{r.height}"

    def update_roi(self, roi: RoiRect) -> None:
        self._roi = roi

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = Thread(target=self._run, name="ScreenRoiVideoSource", daemon=True)
        self._thread.start()

    def read_frame(self, timeout: float = 0.1) -> FramePacket | None:
        return self._queue.get(timeout=timeout)

    def stop(self) -> None:
        self._stop.set()
        self._queue.close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def _run(self) -> None:
        import mss

        period = 1.0 / float(self._fps_target)
        with mss.mss() as sct:
            while not self._stop.is_set():
                t0 = time.perf_counter()
                r = self._roi
                monitor = {"left": r.x, "top": r.y, "width": r.width, "height": r.height}
                shot = sct.grab(monitor)
                bgra = np.asarray(shot, dtype=np.uint8)
                rgb = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB)
                rgb = downscale_rgb(rgb, self._max_width)
                pkt = FramePacket(
                    timestamp_ms=int(time.time() * 1000),
                    rgb_frame=rgb,
                    source_name=self.source_name,
                    width=int(rgb.shape[1]),
                    height=int(rgb.shape[0]),
                )
                self._queue.put(pkt)
                sleep_s = period - (time.perf_counter() - t0)
                if sleep_s > 0.0:
                    self._stop.wait(timeout=sleep_s)


class WebcamVideoSource:
    """Captures frames from a local webcam via OpenCV (`opencv-contrib-python`)."""

    def __init__(
        self,
        device_index: int = 0,
        *,
        fps_target: int = 30,
        max_width: int = 640,
    ) -> None:
        self._device_index = device_index
        self._fps_target = max(1, fps_target)
        self._max_width = max_width
        self._queue: DropOldestQueue[FramePacket] = DropOldestQueue(maxsize=2)
        self._stop = Event()
        self._thread: Thread | None = None

    @property
    def source_name(self) -> str:
        return f"webcam:{self._device_index}"

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = Thread(target=self._run, name="WebcamVideoSource", daemon=True)
        self._thread.start()

    def read_frame(self, timeout: float = 0.1) -> FramePacket | None:
        return self._queue.get(timeout=timeout)

    def stop(self) -> None:
        self._stop.set()
        self._queue.close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def _run(self) -> None:
        cap = cv2.VideoCapture(self._device_index)
        period = 1.0 / float(self._fps_target)
        try:
            while not self._stop.is_set() and cap.isOpened():
                t0 = time.perf_counter()
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    self._stop.wait(timeout=0.05)
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb = downscale_rgb(rgb, self._max_width)
                pkt = FramePacket(
                    timestamp_ms=int(time.time() * 1000),
                    rgb_frame=rgb,
                    source_name=self.source_name,
                    width=int(rgb.shape[1]),
                    height=int(rgb.shape[0]),
                )
                self._queue.put(pkt)
                sleep_s = period - (time.perf_counter() - t0)
                if sleep_s > 0.0:
                    self._stop.wait(timeout=sleep_s)
        finally:
            cap.release()


class SyntheticVideoSource:
    """Deterministic RGB frame generator for headless tests and demo mode."""

    def __init__(self, width: int = 320, height: int = 240, fps: int = 30) -> None:
        self._width = width
        self._height = height
        self._fps = fps
        self._running = False
        self._frame_idx = 0

    @property
    def source_name(self) -> str:
        return "synthetic:test"

    def start(self) -> None:
        self._running = True
        self._frame_idx = 0

    def read_frame(self, timeout: float = 0.1) -> FramePacket | None:
        if not self._running:
            return None
        frame = np.full((self._height, self._width, 3), 24, dtype=np.uint8)
        cx = int((self._width // 2) + 20 * np.sin(self._frame_idx * 0.1))
        cy = self._height // 2
        cv2.circle(frame, (cx, cy), 45, (180, 150, 130), -1)
        ts = int(self._frame_idx * (1000.0 / max(self._fps, 1)))
        self._frame_idx += 1
        return FramePacket(
            timestamp_ms=ts,
            rgb_frame=frame,
            source_name=self.source_name,
            width=self._width,
            height=self._height,
        )

    def stop(self) -> None:
        self._running = False
