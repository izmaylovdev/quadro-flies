"""One interface over webcams, video files, and network cameras.

Files return every frame in order, so runs are repeatable. Live cameras return only
the newest frame, so a slow consumer falls behind in frames but never in time.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from quadro_flies.video.calibration import CameraCalibration, FrameRectifier

# SIYI's default address for the main stream.
SIYI_ZR10_URL = "rtsp://192.168.144.25:8554/main.264"
# Lens zoomed fully out, estimated by COLMAP from handheld 720p video of one camera.
# SIYI's listed 71.5 degrees across doesn't match the video; this is about 50.
SIYI_ZR10_CALIBRATION = CameraCalibration(
    width=1280,
    height=720,
    camera_matrix=np.array([[1375.8, 0.0, 639.5], [0.0, 1375.8, 359.5], [0.0, 0.0, 1.0]]),
    dist_coeffs=np.array([-0.219, 0.0, 0.0, 0.0, 0.0]),
)


class VideoSourceError(RuntimeError):
    """A video source could not be opened or stopped delivering frames."""


@dataclass(frozen=True)
class VideoFrame:
    """One undistorted frame, ready for vision code."""

    rgb: np.ndarray                 # (H, W, 3) uint8
    timestamp_sec: float            # seconds since the source's first frame
    index: int                      # source frame number; gaps are dropped frames
    intrinsics: np.ndarray | None   # (3, 3) K as in CameraFrame; None if uncalibrated


@runtime_checkable
class VideoSource(Protocol):
    """Anything that delivers video frames."""

    @property
    def is_live(self) -> bool:
        """Whether frames arrive in real time and may be dropped."""
        ...

    def read(self) -> VideoFrame | None:
        """Return the next frame, or ``None`` once the video has ended."""
        ...

    def close(self) -> None:
        """Release the camera, file, or connection."""
        ...


class VideoFileSource:
    """Reads every frame of a recorded video in order."""

    is_live = False

    def __init__(self, path: str | Path, rectifier: FrameRectifier | None = None) -> None:
        if not Path(path).is_file():
            raise VideoSourceError(f"Video file not found: {path}")
        self._rectifier = rectifier or FrameRectifier()
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            self._cap.release()
            raise VideoSourceError(f"Could not open video file: {path}")
        fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        self._frame_dt = 1.0 / fps if np.isfinite(fps) and fps > 0.0 else 1.0 / 30.0
        self._index = 0
        self._first_pts: float | None = None
        self._last_ts = 0.0

    def read(self) -> VideoFrame | None:
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            return None
        pts = float(self._cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
        if self._first_pts is None:
            self._first_pts = pts
            ts = 0.0
        else:
            ts = pts - self._first_pts
            # Some containers carry no usable timestamps.
            if not np.isfinite(ts) or ts <= self._last_ts:
                ts = self._last_ts + self._frame_dt
        self._last_ts = ts
        rgb, k = self._rectifier.apply(bgr)
        frame = VideoFrame(rgb=rgb, timestamp_sec=ts, index=self._index, intrinsics=k)
        self._index += 1
        return frame

    def close(self) -> None:
        self._cap.release()

    def __enter__(self) -> VideoFileSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class _LiveSource:
    """Captures on a background thread, keeps the newest frame, and reconnects.

    Timestamps are arrival times: network and encoder delay is not included.
    """

    is_live = True

    def __init__(
        self,
        open_capture: Callable[[], cv2.VideoCapture],
        name: str,
        rectifier: FrameRectifier | None = None,
        timeout_sec: float = 10.0,
        retry_sec: float = 1.0,
    ) -> None:
        self._open_capture = open_capture
        self._name = name
        self._rectifier = rectifier or FrameRectifier()
        self._timeout_sec = timeout_sec
        self._retry_sec = retry_sec
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._latest: tuple[int, float, np.ndarray] | None = None
        self._last_read_index = -1
        self._first_time: float | None = None

        cap = open_capture()
        if not cap.isOpened():
            cap.release()
            raise VideoSourceError(f"Could not open {name}")
        self._thread = threading.Thread(
            target=self._capture_loop, args=(cap,), name="video-capture", daemon=True
        )
        self._thread.start()

    def _capture_loop(self, cap: cv2.VideoCapture) -> None:
        # Only this thread touches the capture, because OpenCV captures aren't thread-safe.
        index = 0
        try:
            while not self._stop.is_set():
                ok, bgr = cap.read()
                now = time.monotonic()
                if ok and bgr is not None:
                    with self._cond:
                        self._latest = (index, now, bgr)
                        self._cond.notify_all()
                    index += 1
                    continue
                cap.release()
                if self._stop.wait(self._retry_sec):
                    break
                cap = self._open_capture()
        finally:
            cap.release()

    def read(self) -> VideoFrame | None:
        """Wait for a frame newer than the last one returned.

        Returns ``None`` after :meth:`close`, and raises :class:`VideoSourceError` if
        nothing arrives within the timeout. Reconnecting goes on, so reading again is fine.
        """
        with self._cond:
            ready = self._cond.wait_for(
                lambda: self._stop.is_set()
                or (self._latest is not None and self._latest[0] > self._last_read_index),
                timeout=self._timeout_sec,
            )
            if self._stop.is_set():
                return None
            if not ready or self._latest is None:
                raise VideoSourceError(
                    f"No frames from {self._name} for {self._timeout_sec:.0f} seconds"
                )
            index, arrived, bgr = self._latest
            self._last_read_index = index
        if self._first_time is None:
            self._first_time = arrived
        rgb, k = self._rectifier.apply(bgr)
        return VideoFrame(
            rgb=rgb,
            timestamp_sec=arrived - self._first_time,
            index=index,
            intrinsics=k,
        )

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=5.0)

    def __enter__(self) -> _LiveSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class WebcamSource(_LiveSource):
    """A local camera, by index (``0``) or device path (``/dev/video0``)."""

    def __init__(
        self,
        device: int | str = 0,
        rectifier: FrameRectifier | None = None,
        capture_size: tuple[int, int] | None = None,
        lock_focus: bool = False,
        timeout_sec: float = 10.0,
    ) -> None:
        def open_capture() -> cv2.VideoCapture:
            cap = cv2.VideoCapture(device)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if capture_size is not None:
                    # Most USB cameras only reach full frame rate at HD sizes with MJPEG.
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, capture_size[0])
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, capture_size[1])
                if lock_focus:
                    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            return cap

        super().__init__(open_capture, f"webcam {device}", rectifier, timeout_sec)


class NetworkCameraSource(_LiveSource):
    """An IP camera or other stream that FFmpeg can open (RTSP, HTTP, UDP)."""

    def __init__(
        self,
        url: str,
        rectifier: FrameRectifier | None = None,
        timeout_sec: float = 10.0,
        connect_timeout_sec: float = 5.0,
    ) -> None:
        timeout_ms = int(connect_timeout_sec * 1000)
        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
            timeout_ms,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC,
            timeout_ms,
        ]

        def open_capture() -> cv2.VideoCapture:
            return cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)

        super().__init__(open_capture, hide_credentials(url), rectifier, timeout_sec)


def hide_credentials(url: str) -> str:
    """Drop the user name and password from a URL, for messages and logs."""
    return re.sub(r"(?<=://)[^/]*@", "", url)


def open_video_source(
    spec: str,
    rectifier: FrameRectifier | None = None,
    capture_size: tuple[int, int] | None = None,
    lock_focus: bool = False,
) -> VideoSource:
    """Open a source from a camera number, device path, stream URL, ``zr10``, or file path."""
    if spec.isdecimal() or spec.startswith("/dev/"):
        device = int(spec) if spec.isdecimal() else spec
        return WebcamSource(device, rectifier, capture_size=capture_size, lock_focus=lock_focus)
    if capture_size is not None or lock_focus:
        raise ValueError("Capture size and focus lock only apply to webcams")
    if spec.lower() == "zr10":
        return NetworkCameraSource(SIYI_ZR10_URL, rectifier)
    if "://" in spec:
        return NetworkCameraSource(spec, rectifier)
    return VideoFileSource(spec, rectifier)
