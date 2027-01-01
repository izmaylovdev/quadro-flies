"""Camera geometry, SE(3) pose conversions, and depth back-projection."""

from __future__ import annotations

import numpy as np
import pybullet as p


def camera_to_world_rotation(
    camera_quat: np.ndarray,
    pitch_deg: float = 0.0,
) -> np.ndarray:
    """Compute the 3x3 OpenCV/COLMAP camera-to-world rotation matrix ``R_wc``.

    Matches the conventions used in :mod:`quadro_flies.sensors.pov_camera` and
    :mod:`quadro_flies.vision.optical_flow`:

    - Drone body frame: ``+X`` forward, ``+Y`` left, ``+Z`` up.
    - PyBullet quaternion: scalar-last ``(qx, qy, qz, qw)``.
    - OpenCV / COLMAP camera frame: ``+X`` right, ``+Y`` down, ``+Z`` forward.
    """
    r_wb = np.array(
        p.getMatrixFromQuaternion(np.asarray(camera_quat, dtype=np.float64)),
        dtype=np.float64,
    ).reshape(3, 3)
    pitch_rad = float(np.deg2rad(pitch_deg))
    right_b = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    down_b = np.array([np.sin(pitch_rad), 0.0, -np.cos(pitch_rad)], dtype=np.float64)
    fwd_b = np.array([np.cos(pitch_rad), 0.0, np.sin(pitch_rad)], dtype=np.float64)
    r_bc = np.column_stack([right_b, down_b, fwd_b])
    return r_wb @ r_bc


def rotation_matrix_to_wxyz(rot: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a unit quaternion ``(qw, qx, qy, qz)``.

    Uses Shepperd's numerically stable method and enforces canonical ``qw >= 0``.
    """
    r = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (r[2, 1] - r[1, 2]) * s
        qy = (r[0, 2] - r[2, 0]) * s
        qz = (r[1, 0] - r[0, 1]) * s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s

    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm > 0.0:
        q /= norm
    if q[0] < 0.0:
        q = -q
    return q


def wxyz_to_rotation_matrix(q_wxyz: np.ndarray) -> np.ndarray:
    """Convert a unit scalar-first quaternion ``(qw, qx, qy, qz)`` to a 3x3 matrix."""
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm > 0.0:
        q = q / norm
    qw, qx, qy, qz = q
    return np.array(
        [
            [
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy - qz * qw),
                2.0 * (qx * qz + qy * qw),
            ],
            [
                2.0 * (qx * qy + qz * qw),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz - qx * qw),
            ],
            [
                2.0 * (qx * qz - qy * qw),
                2.0 * (qy * qz + qx * qw),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ],
        ],
        dtype=np.float64,
    )


def world_to_colmap_pose(
    camera_pos: np.ndarray,
    camera_quat: np.ndarray,
    pitch_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a PyBullet camera pose to COLMAP world-to-camera ``(q_wxyz, t_cw)``.

    COLMAP stores the transformation mapping world points into camera space:
    ``P_c = R_cw @ P_w + t_cw``, so the camera center satisfies
    ``C_w = -R_cw.T @ t_cw``.
    """
    r_wc = camera_to_world_rotation(camera_quat, pitch_deg=pitch_deg)
    r_cw = r_wc.T
    pos = np.asarray(camera_pos, dtype=np.float64).reshape(3)
    t_cw = -r_cw @ pos
    q_wxyz = rotation_matrix_to_wxyz(r_cw)
    return q_wxyz, t_cw


def backproject_depth_to_world(
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    camera_pos: np.ndarray,
    camera_quat: np.ndarray,
    pitch_deg: float = 0.0,
    row_stride: int = 1,
    col_stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Back-project a planar metric depth image into 3D world points.

    Uses the pixel-center convention ``(u + 0.5, v + 0.5)`` consistent with
    :class:`quadro_flies.sensors.pov_camera.DronePOVCamera`.

    Returns ``(pts_world, sampled_depth, vs, us)`` where ``pts_world`` has shape
    ``(len(vs), len(us), 3)`` and ``sampled_depth`` has shape ``(len(vs), len(us))``.
    """
    h, w = depth_m.shape[:2]
    vs = np.arange(0, h, max(1, int(row_stride)), dtype=np.int32)
    us = np.arange(0, w, max(1, int(col_stride)), dtype=np.int32)
    sampled_depth = np.asarray(depth_m[np.ix_(vs, us)], dtype=np.float64)

    k = np.asarray(intrinsics, dtype=np.float64)
    fx = float(k[0, 0])
    fy = float(k[1, 1])
    cx = float(k[0, 2])
    cy = float(k[1, 2])

    uu, vv = np.meshgrid(us.astype(np.float64) + 0.5, vs.astype(np.float64) + 0.5)
    x_c = (uu - cx) * sampled_depth / fx
    y_c = (vv - cy) * sampled_depth / fy
    z_c = sampled_depth
    pts_cam = np.stack([x_c, y_c, z_c], axis=-1)

    r_wc = camera_to_world_rotation(camera_quat, pitch_deg=pitch_deg)
    pos = np.asarray(camera_pos, dtype=np.float64).reshape(3)
    pts_world = pts_cam @ r_wc.T + pos
    return pts_world, sampled_depth, vs, us
