"""Draw a sparse point map and camera path from above."""

from __future__ import annotations

import cv2
import numpy as np

_BACKGROUND = (20, 23, 27)
_PATH = (87, 201, 138)
_CAMERA = (240, 178, 74)


def _canvas(size: int) -> np.ndarray:
    return np.full((size, size, 3), _BACKGROUND, dtype=np.uint8)


def _bounds(points: np.ndarray, path: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the centre and half-width of the view, ignoring stray far points."""
    low, high = np.percentile(points, [3, 97], axis=0)
    low = np.minimum(low, path.min(axis=0))
    high = np.maximum(high, path.max(axis=0))
    return (low + high) / 2.0, max(0.55 * float((high - low).max()), 1e-6)


def _draw_points(image: np.ndarray, px: np.ndarray, colors: np.ndarray, radius: int) -> None:
    inside = np.all((px >= radius) & (px < image.shape[0] - radius), axis=1)
    px = px[inside].astype(int)
    # Lift dark colours so that they show against the background.
    shown = (70 + colors[inside].astype(float) * (185 / 255)).astype(np.uint8)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            image[px[:, 1] + dy, px[:, 0] + dx] = shown


def _draw_path(image: np.ndarray, px: np.ndarray) -> None:
    line = np.round(np.clip(px, -1e4, 1e4)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(image, [line], False, _PATH, 2, cv2.LINE_AA)


def _frustum(pose_cw: np.ndarray, size: float) -> np.ndarray:
    """Camera centre followed by the four corners of its view, in the world."""
    corners = np.array([[0, 0, 0], [-0.7, -0.4, 1], [0.7, -0.4, 1], [0.7, 0.4, 1], [-0.7, 0.4, 1]])
    return (corners * size - pose_cw[:3, 3]) @ pose_cw[:3, :3]


def render_top_view(
    points: np.ndarray,
    colors: np.ndarray,
    path: np.ndarray,
    pose_cw: np.ndarray | None,
    size: int = 640,
) -> np.ndarray:
    """Draw the map from above, with the first camera looking up the image.

    Assumes the first camera was held level, because plain video has no gravity sensor.
    """
    image = _canvas(size)
    if len(points) == 0 or len(path) == 0:
        return image
    flat, flat_path = points[:, [0, 2]], path[:, [0, 2]]
    centre, half = _bounds(flat, flat_path)
    scale = size / (2.0 * half)

    def to_px(xz: np.ndarray) -> np.ndarray:
        offset = (xz - centre) * scale
        return np.column_stack([size / 2.0 + offset[:, 0], size / 2.0 - offset[:, 1]])

    _draw_points(image, to_px(flat), colors, 1)
    _draw_path(image, to_px(flat_path))
    if pose_cw is not None:
        tip = to_px(_frustum(pose_cw, 0.16 * half)[:, [0, 2]])
        wedge = np.round(tip[[0, 1, 2]]).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(image, [wedge], True, _CAMERA, 2, cv2.LINE_AA)
    return image
