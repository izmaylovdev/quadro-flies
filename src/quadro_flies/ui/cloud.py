"""Pack a 3D map for the dashboard's interactive viewer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Columns are viewer axes (right, up, towards the viewer) in each world frame.
CAMERA_WORLD = np.diag([1.0, -1.0, -1.0])                                    # right, down, forward
ROOM_WORLD = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # east, north, up


@dataclass(frozen=True)
class Cloud:
    """Points, the path flown, and where the camera is, all in one world frame."""

    points: np.ndarray           # (N, 3)
    colors: np.ndarray           # (N, 3) uint8 RGB
    path: np.ndarray             # (M, 3)
    camera: np.ndarray | None    # (5, 3) camera centre, then the corners of its view
    world: np.ndarray            # (3, 3) CAMERA_WORLD or ROOM_WORLD
    point_size: float = 0.0      # in world units; 0 draws small dots of fixed size


def view_corners(size: float) -> np.ndarray:
    """Return a camera's centre and view corners in its own frame: right, down, forward."""
    corners = [[0, 0, 0], [-0.7, -0.4, 1], [0.7, -0.4, 1], [0.7, 0.4, 1], [-0.7, 0.4, 1]]
    return np.array(corners) * size


def encode_cloud(cloud: Cloud) -> bytes:
    """Return eight little-endian floats, then all positions, then the colours.

    The floats are the point, path, and camera counts, the centre, the radius, and the
    point size.
    """
    points, path = cloud.points @ cloud.world, cloud.path @ cloud.world
    camera = np.zeros((0, 3)) if cloud.camera is None else cloud.camera @ cloud.world
    everything = np.concatenate([points, path, camera])
    centre, radius = np.zeros(3), 1.0
    if len(everything):
        # Stray far points must not shrink the rest of the map.
        low, high = np.percentile(points if len(points) else everything, [3, 97], axis=0)
        if len(path):
            low, high = np.minimum(low, path.min(axis=0)), np.maximum(high, path.max(axis=0))
        centre, radius = (low + high) / 2.0, max(float(np.linalg.norm(high - low)) / 2.0, 1e-6)
    counts = [len(points), len(path), len(camera)]
    header = np.array([*counts, *centre, radius, cloud.point_size], dtype="<f4")
    return (
        header.tobytes()
        + everything.astype("<f4").tobytes()
        + np.asarray(cloud.colors, dtype=np.uint8).tobytes()
    )
