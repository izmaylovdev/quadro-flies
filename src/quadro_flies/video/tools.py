"""Interactive preview and chessboard calibration for any video source."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from quadro_flies.video.calibration import (
    CameraCalibration,
    calibrate_from_views,
    find_chessboard,
)
from quadro_flies.video.sources import VideoSource

_WINDOW = "quadro-flies video"


@dataclass(frozen=True)
class PreviewResult:
    """What a preview run received."""

    frames: int
    dropped: int
    duration_sec: float  # span of the frames' own timestamps
    size: tuple[int, int] | None
    calibrated: bool


def _show(rgb: np.ndarray, text: str) -> bool:
    """Draw one frame and return whether the user wants to go on."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for color, thickness in (((0, 0, 0), 4), ((255, 255, 255), 1)):
        cv2.putText(bgr, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness)
    cv2.imshow(_WINDOW, bgr)
    key = cv2.waitKey(1) & 0xFF
    if key in (27, ord("q")):
        return False
    try:
        return cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        # OpenCV's Qt build raises here once its last window has been closed.
        return False


def run_preview(
    source: VideoSource, gui: bool = True, max_frames: int | None = None
) -> PreviewResult:
    """Show a source until it ends, the user quits, or ``max_frames`` is reached."""
    frames = 0
    dropped = 0
    last_index: int | None = None
    duration = 0.0
    size: tuple[int, int] | None = None
    calibrated = False
    start = time.monotonic()
    try:
        while max_frames is None or frames < max_frames:
            frame = source.read()
            if frame is None:
                break
            frames += 1
            if last_index is not None:
                dropped += frame.index - last_index - 1
            last_index = frame.index
            duration = frame.timestamp_sec
            size = (frame.rgb.shape[1], frame.rgb.shape[0])
            calibrated = frame.intrinsics is not None
            if gui:
                if not source.is_live:
                    time.sleep(max(0.0, duration - (time.monotonic() - start)))
                label = f"{size[0]}x{size[1]}  t={duration:.1f}s  dropped={dropped}  Q: quit"
                if not _show(frame.rgb, label):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if gui:
            cv2.destroyAllWindows()
    return PreviewResult(frames, dropped, duration, size, calibrated)


def run_calibration(
    source: VideoSource,
    columns: int = 9,
    rows: int = 6,
    square_m: float = 0.025,
    target_views: int = 20,
    gui: bool = True,
) -> CameraCalibration:
    """Collect distinct chessboard views from an uncorrected source, then calibrate."""
    views: list[np.ndarray] = []
    size: tuple[int, int] | None = None
    try:
        while len(views) < target_views:
            frame = source.read()
            if frame is None:
                break
            new_size = (frame.rgb.shape[1], frame.rgb.shape[0])
            if size is not None and new_size != size:
                raise ValueError("The video changed resolution during calibration")
            size = new_size
            corners = find_chessboard(
                cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY), columns, rows
            )
            if corners is not None:
                # Near-identical views add no information, so wait for the board to move.
                moved = [float(np.linalg.norm(corners - v, axis=1).mean()) for v in views]
                if not moved or min(moved) > 0.04 * size[0]:
                    views.append(corners)
            if gui:
                shown = frame.rgb.copy()
                if corners is not None:
                    cv2.drawChessboardCorners(
                        shown, (columns, rows), corners.reshape(-1, 1, 2), True
                    )
                label = f"Views {len(views)}/{target_views}: move and tilt the board. Q: finish"
                if not _show(shown, label):
                    break
    finally:
        if gui:
            cv2.destroyAllWindows()
    if size is None:
        raise ValueError("The source delivered no frames")
    return calibrate_from_views(views, size, columns, rows, square_m)
