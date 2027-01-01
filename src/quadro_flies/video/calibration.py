"""Camera calibration files, chessboard calibration, and lens undistortion."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraCalibration:
    """Pinhole intrinsics and distortion for one camera mode and zoom level.

    ``camera_matrix`` follows OpenCV, where the centre of the first pixel is ``(0, 0)``.
    """

    width: int
    height: int
    camera_matrix: np.ndarray  # (3, 3)
    dist_coeffs: np.ndarray    # (N,) OpenCV order: k1, k2, p1, p2, k3, ...
    rms_px: float | None = None

    @classmethod
    def from_horizontal_fov(cls, width: int, height: int, hfov_deg: float) -> CameraCalibration:
        """Approximate a distortion-free camera from its horizontal field of view."""
        if not 0.0 < hfov_deg < 180.0:
            raise ValueError("Horizontal field of view must be between 0 and 180 degrees")
        f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        k = np.array([[f, 0.0, (width - 1) / 2.0], [0.0, f, (height - 1) / 2.0], [0.0, 0.0, 1.0]])
        return cls(width=width, height=height, camera_matrix=k, dist_coeffs=np.zeros(5))

    @classmethod
    def load(cls, path: str | Path) -> CameraCalibration:
        """Read a calibration JSON file written by :meth:`save`."""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            k = np.array(data["camera_matrix"], dtype=np.float64).reshape(3, 3)
            dist = np.array(data["dist_coeffs"], dtype=np.float64).reshape(-1)
            rms = data.get("rms_px")
            return cls(
                width=int(data["width"]),
                height=int(data["height"]),
                camera_matrix=k,
                dist_coeffs=dist,
                rms_px=None if rms is None else float(rms),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Not a valid camera calibration file: {path} ({exc})") from exc

    def save(self, path: str | Path) -> Path:
        """Write this calibration as JSON."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "width": self.width,
            "height": self.height,
            "camera_matrix": self.camera_matrix.tolist(),
            "dist_coeffs": self.dist_coeffs.tolist(),
            "rms_px": self.rms_px,
        }
        out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return out

    def scaled_to(self, width: int, height: int) -> CameraCalibration:
        """Return the calibration for the same view at another resolution."""
        if (width, height) == (self.width, self.height):
            return self
        if abs(width * self.height - height * self.width) > max(self.width, self.height):
            raise ValueError(
                f"Calibration is for {self.width}x{self.height}, but the video is "
                f"{width}x{height}, which has a different shape. Recalibrate in this mode."
            )
        return CameraCalibration(
            width=width,
            height=height,
            camera_matrix=_scale_matrix(
                self.camera_matrix, width / self.width, height / self.height
            ),
            dist_coeffs=self.dist_coeffs,
            rms_px=self.rms_px,
        )


def _scale_matrix(k: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """Scale a pixel-centred OpenCV camera matrix after an image resize."""
    out = np.asarray(k, dtype=np.float64).copy()
    out[0, :2] *= sx
    out[1, :2] *= sy
    out[0, 2] = (k[0, 2] + 0.5) * sx - 0.5
    out[1, 2] = (k[1, 2] + 0.5) * sy - 0.5
    return out


class FrameRectifier:
    """Undistort and resize raw BGR frames, and report the resulting intrinsics."""

    def __init__(
        self,
        calibration: CameraCalibration | None = None,
        output_width: int | None = None,
        hfov_deg: float | None = None,
        long_side_fov_deg: float | None = None,
    ) -> None:
        """``long_side_fov_deg`` is for a phone, which may film upright or sideways."""
        if sum(v is not None for v in (calibration, hfov_deg, long_side_fov_deg)) > 1:
            raise ValueError("Give either a calibration or a field of view, not both")
        if output_width is not None and output_width < 16:
            raise ValueError("Output width must be at least 16 pixels")
        self._calibration = calibration
        self._output_width = output_width
        self._hfov_deg = hfov_deg
        self._long_side_fov_deg = long_side_fov_deg
        self._input_size: tuple[int, int] | None = None
        self._output_size = (0, 0)
        self._maps: tuple[np.ndarray, np.ndarray] | None = None
        self._intrinsics: np.ndarray | None = None

    def _prepare(self, width: int, height: int) -> None:
        out_w = self._output_width or width
        out_h = max(1, round(height * out_w / width))
        calib = self._calibration
        if calib is not None:
            calib = calib.scaled_to(width, height)
        elif self._hfov_deg is not None:
            calib = CameraCalibration.from_horizontal_fov(width, height, self._hfov_deg)
        elif self._long_side_fov_deg is not None:
            half = math.tan(math.radians(self._long_side_fov_deg) / 2.0)
            hfov = 2.0 * math.degrees(math.atan(half * width / max(width, height)))
            calib = CameraCalibration.from_horizontal_fov(width, height, hfov)

        maps = None
        intrinsics = None
        if calib is not None:
            k = calib.camera_matrix
            if np.any(calib.dist_coeffs):
                # alpha=0 crops to valid pixels, so SLAM never sees black borders.
                k, _ = cv2.getOptimalNewCameraMatrix(
                    calib.camera_matrix, calib.dist_coeffs, (width, height), 0
                )
                maps = cv2.initUndistortRectifyMap(
                    calib.camera_matrix,
                    calib.dist_coeffs,
                    None,
                    k,
                    (width, height),
                    cv2.CV_16SC2,
                )
            intrinsics = _scale_matrix(k, out_w / width, out_h / height)
            # The mapping code expects the first pixel's centre at (0.5, 0.5).
            intrinsics[0, 2] += 0.5
            intrinsics[1, 2] += 0.5

        self._maps = maps
        self._intrinsics = intrinsics
        self._output_size = (out_w, out_h)
        self._input_size = (width, height)

    def apply(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Return the corrected RGB image and its ``K`` (``None`` if uncalibrated)."""
        h, w = bgr.shape[:2]
        if self._input_size != (w, h):
            self._prepare(w, h)
        img = bgr
        if self._maps is not None:
            img = cv2.remap(img, self._maps[0], self._maps[1], cv2.INTER_LINEAR)
        if self._output_size != (w, h):
            shrink = self._output_size[0] < w
            img = cv2.resize(
                img,
                self._output_size,
                interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR,
            )
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return rgb, None if self._intrinsics is None else self._intrinsics.copy()


def find_chessboard(gray: np.ndarray, columns: int, rows: int) -> np.ndarray | None:
    """Find a chessboard's inner corners as ``(columns * rows, 2)`` pixels, or ``None``."""
    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    )
    found, corners = cv2.findChessboardCorners(gray, (columns, rows), flags=flags)
    if not found:
        return None
    # Keep the refinement window smaller than a square, or it locks onto a neighbour.
    grid = corners.reshape(rows, columns, 2)
    spacing = min(
        float(np.linalg.norm(np.diff(grid, axis=0), axis=2).min()),
        float(np.linalg.norm(np.diff(grid, axis=1), axis=2).min()),
    )
    win = int(np.clip(spacing / 3.0, 2, 11))
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    refined = cv2.cornerSubPix(gray, corners, (win, win), (-1, -1), criteria)
    return refined.reshape(-1, 2).astype(np.float32)


def calibrate_from_views(
    views: Sequence[np.ndarray],
    image_size: tuple[int, int],
    columns: int,
    rows: int,
    square_m: float = 0.025,
) -> CameraCalibration:
    """Calibrate from chessboard corners seen in at least five different views."""
    if len(views) < 5:
        raise ValueError(f"Need at least 5 chessboard views, got {len(views)}")
    board = np.zeros((columns * rows, 3), dtype=np.float32)
    board[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * square_m
    rms, k, dist, _, _ = cv2.calibrateCamera(
        [board] * len(views),
        [np.asarray(v, dtype=np.float32).reshape(-1, 1, 2) for v in views],
        image_size,
        None,
        None,
    )
    return CameraCalibration(
        width=image_size[0],
        height=image_size[1],
        camera_matrix=np.asarray(k, dtype=np.float64),
        dist_coeffs=np.asarray(dist, dtype=np.float64).reshape(-1),
        rms_px=float(rms),
    )
