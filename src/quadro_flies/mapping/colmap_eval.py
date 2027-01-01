"""Pure-NumPy COLMAP text parsers, Umeyama Sim(3) alignment, and trajectory plots.

Zero ML, no ``pycolmap`` import required to use or unit-test this module.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from quadro_flies.mapping.geometry import wxyz_to_rotation_matrix


@dataclass(frozen=True)
class ColmapCamera:
    """Single camera record parsed from ``cameras.txt``."""

    camera_id: int
    model: str
    width: int
    height: int
    params: tuple[float, ...]


@dataclass(frozen=True)
class ColmapImagePose:
    """World-to-camera pose parsed from COLMAP ``images.txt`` or a reconstruction."""

    image_id: int
    name: str
    q_wxyz: np.ndarray          # (4,) unit scalar-first quaternion
    t_cw: np.ndarray            # (3,) world-to-camera translation
    r_cw: np.ndarray            # (3, 3) world-to-camera rotation
    camera_center_w: np.ndarray  # (3,) camera optical center in world coordinates


@dataclass(frozen=True)
class Sim3Alignment:
    """Similarity transform mapping source points into destination coordinates.

    ``dst ≈ scale * (rotation @ src) + translation``
    """

    scale: float
    rotation: np.ndarray      # (3, 3) proper rotation, det(R) = +1
    translation: np.ndarray   # (3,)


@dataclass(frozen=True)
class PoseComparisonMetrics:
    """Trajectory alignment metrics comparing estimated poses against ground truth."""

    num_gt_images: int
    num_registered: int
    registration_ratio: float
    sim3_scale: float
    ate_rmse_m: float
    ate_median_m: float
    ate_max_m: float
    rot_mean_deg: float
    rot_median_deg: float
    rot_max_deg: float
    aligned_est_centers: np.ndarray  # (N, 3)
    gt_centers: np.ndarray           # (N, 3)
    matched_names: tuple[str, ...]


def load_colmap_cameras_txt(path: str | Path) -> dict[int, ColmapCamera]:
    """Parse a COLMAP ``cameras.txt`` file into a dict keyed by ``camera_id``."""
    cameras: dict[int, ColmapCamera] = {}
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cam_id = int(parts[0])
        model = parts[1]
        width = int(parts[2])
        height = int(parts[3])
        params = tuple(float(v) for v in parts[4:])
        cameras[cam_id] = ColmapCamera(
            camera_id=cam_id,
            model=model,
            width=width,
            height=height,
            params=params,
        )
    return cameras


def load_colmap_images_txt(path: str | Path) -> dict[str, ColmapImagePose]:
    """Parse a COLMAP ``images.txt`` file into a dict keyed by image filename."""
    poses: dict[str, ColmapImagePose] = {}
    data_lines = [
        raw.strip()
        for raw in Path(path).read_text(encoding="utf-8").splitlines()
        if not raw.strip().startswith("#")
    ]
    idx = 0
    while idx < len(data_lines):
        line = data_lines[idx]
        if not line:
            idx += 1
            continue
        parts = line.split()
        if len(parts) < 10:
            idx += 1
            continue
        image_id = int(parts[0])
        q_wxyz = np.array([float(v) for v in parts[1:5]], dtype=np.float64)
        norm = float(np.linalg.norm(q_wxyz))
        if norm > 0.0:
            q_wxyz /= norm
        t_cw = np.array([float(v) for v in parts[5:8]], dtype=np.float64)
        name = " ".join(parts[9:])
        r_cw = wxyz_to_rotation_matrix(q_wxyz)
        camera_center_w = -r_cw.T @ t_cw
        poses[name] = ColmapImagePose(
            image_id=image_id,
            name=name,
            q_wxyz=q_wxyz,
            t_cw=t_cw,
            r_cw=r_cw,
            camera_center_w=camera_center_w,
        )
        # Skip the paired POINTS2D[] line.
        idx += 2
    return poses


def umeyama_sim3(
    src_points: np.ndarray,
    dst_points: np.ndarray,
    estimate_scale: bool = True,
) -> Sim3Alignment:
    """Closed-form Umeyama (1991) SVD similarity alignment.

    Finds ``(scale, rotation, translation)`` minimizing
    ``sum_i || scale * rotation @ src_points[i] + translation - dst_points[i] ||^2``
    with a proper rotation matrix (``det(rotation) == +1``).
    """
    src = np.asarray(src_points, dtype=np.float64)
    dst = np.asarray(dst_points, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) arrays, got {src.shape} and {dst.shape}.")
    n = src.shape[0]
    if n < 3:
        raise ValueError(f"Umeyama Sim(3) requires at least 3 point pairs, got {n}.")

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    var_src = float(np.sum(src_c * src_c) / n)
    if var_src < 1e-12:
        raise ValueError("Source points have near-zero variance; cannot compute Sim(3).")

    cov = (dst_c.T @ src_c) / float(n)
    u, singular_vals, vt = np.linalg.svd(cov)
    d = np.ones(3, dtype=np.float64)
    if float(np.linalg.det(u) * np.linalg.det(vt)) < 0.0:
        d[2] = -1.0

    rotation = u @ np.diag(d) @ vt
    scale = float(np.sum(d * singular_vals) / var_src) if estimate_scale else 1.0
    translation = mu_dst - scale * (rotation @ mu_src)
    return Sim3Alignment(scale=scale, rotation=rotation, translation=translation)


def align_poses_sim3(
    est_poses: Mapping[str, ColmapImagePose],
    gt_poses: Mapping[str, ColmapImagePose],
    matched_names: Sequence[str],
) -> Sim3Alignment:
    """Solve orientation-guided Sim(3) alignment from estimated poses to ground truth.

    Position-only Umeyama leaves rotation around the flight line ambiguous for
    constant-altitude or near-collinear drone paths. Here we first solve the
    optimal proper rotation ``R`` aligning camera orientations ``R_wc`` via
    Wahba/Kabsch SVD, then solve the closed-form ``(scale, translation)`` on
    camera centers for that ``R``.
    """
    if len(matched_names) < 3:
        raise ValueError(f"align_poses_sim3 requires at least 3 poses, got {len(matched_names)}.")

    cross = np.zeros((3, 3), dtype=np.float64)
    for name in matched_names:
        # gt_R_wc = gt.r_cw.T, est_R_wc = est.r_cw.T -> R @ est_R_wc ≈ gt_R_wc
        cross += gt_poses[name].r_cw.T @ est_poses[name].r_cw
    u, _, vt = np.linalg.svd(cross)
    d = np.ones(3, dtype=np.float64)
    if float(np.linalg.det(u @ vt)) < 0.0:
        d[2] = -1.0
    rotation = u @ np.diag(d) @ vt

    est_centers = np.stack([est_poses[name].camera_center_w for name in matched_names], axis=0)
    gt_centers = np.stack([gt_poses[name].camera_center_w for name in matched_names], axis=0)
    mu_est = est_centers.mean(axis=0)
    mu_gt = gt_centers.mean(axis=0)
    est_rot = (est_centers - mu_est) @ rotation.T
    gt_cent = gt_centers - mu_gt
    denom = float(np.sum(est_rot * est_rot))
    if denom < 1e-12:
        raise ValueError("Estimated camera centers have near-zero variance; cannot recover scale.")
    scale = max(1e-9, float(np.sum(gt_cent * est_rot) / denom))
    translation = mu_gt - scale * (rotation @ mu_est)
    return Sim3Alignment(scale=scale, rotation=rotation, translation=translation)


def _rotation_error_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    r_rel = r_a.T @ r_b
    cos_theta = float(np.clip((np.trace(r_rel) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(cos_theta))


def evaluate_poses_against_gt(
    est_poses: Mapping[str, ColmapImagePose],
    gt_poses: Mapping[str, ColmapImagePose],
    align_sim3: bool = True,
) -> tuple[PoseComparisonMetrics, Sim3Alignment]:
    """Compare estimated camera poses against ground truth with optional Sim(3) alignment."""
    matched_names = tuple(sorted(name for name in est_poses if name in gt_poses))
    num_gt = len(gt_poses)
    num_reg = len(matched_names)
    reg_ratio = (num_reg / float(num_gt)) if num_gt > 0 else 0.0

    if num_reg < 3:
        empty = np.zeros((0, 3), dtype=np.float64)
        ident = Sim3Alignment(
            scale=1.0,
            rotation=np.eye(3, dtype=np.float64),
            translation=np.zeros(3, dtype=np.float64),
        )
        return (
            PoseComparisonMetrics(
                num_gt_images=num_gt,
                num_registered=num_reg,
                registration_ratio=reg_ratio,
                sim3_scale=1.0,
                ate_rmse_m=float("inf"),
                ate_median_m=float("inf"),
                ate_max_m=float("inf"),
                rot_mean_deg=float("inf"),
                rot_median_deg=float("inf"),
                rot_max_deg=float("inf"),
                aligned_est_centers=empty,
                gt_centers=empty,
                matched_names=matched_names,
            ),
            ident,
        )

    est_centers = np.stack([est_poses[name].camera_center_w for name in matched_names], axis=0)
    gt_centers = np.stack([gt_poses[name].camera_center_w for name in matched_names], axis=0)

    if align_sim3:
        sim3 = align_poses_sim3(est_poses, gt_poses, matched_names)
    else:
        sim3 = Sim3Alignment(
            scale=1.0,
            rotation=np.eye(3, dtype=np.float64),
            translation=np.zeros(3, dtype=np.float64),
        )

    aligned_centers = sim3.scale * (est_centers @ sim3.rotation.T) + sim3.translation
    pos_errors = np.linalg.norm(aligned_centers - gt_centers, axis=1)

    rot_errors = np.array(
        [
            _rotation_error_deg(
                gt_poses[name].r_cw.T,
                sim3.rotation @ est_poses[name].r_cw.T,
            )
            for name in matched_names
        ],
        dtype=np.float64,
    )

    metrics = PoseComparisonMetrics(
        num_gt_images=num_gt,
        num_registered=num_reg,
        registration_ratio=reg_ratio,
        sim3_scale=float(sim3.scale),
        ate_rmse_m=float(np.sqrt(np.mean(pos_errors * pos_errors))),
        ate_median_m=float(np.median(pos_errors)),
        ate_max_m=float(np.max(pos_errors)),
        rot_mean_deg=float(np.mean(rot_errors)),
        rot_median_deg=float(np.median(rot_errors)),
        rot_max_deg=float(np.max(rot_errors)),
        aligned_est_centers=aligned_centers,
        gt_centers=gt_centers,
        matched_names=matched_names,
    )
    return metrics, sim3


def write_ply_xyz_rgb(
    path: str | Path,
    xyz: np.ndarray,
    rgb: np.ndarray,
) -> Path:
    """Write a standard ASCII PLY point cloud with XYZ floats and uint8 RGB."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    cols = np.clip(np.round(np.asarray(rgb, dtype=np.float64)), 0, 255).astype(np.uint8)
    cols = cols.reshape(-1, 3)
    if pts.shape[0] != cols.shape[0]:
        raise ValueError(f"Mismatched xyz/rgb counts: {pts.shape[0]} vs {cols.shape[0]}.")

    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {pts.shape[0]}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "end_header",
    ]
    for i in range(pts.shape[0]):
        x, y, z = pts[i]
        r, g, b = cols[i]
        lines.append(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def render_trajectory_comparison(
    metrics: PoseComparisonMetrics,
    points_xyz: np.ndarray | None = None,
    points_rgb: np.ndarray | None = None,
    x_bounds: tuple[float, float] = (-2.7, 2.7),
    y_bounds: tuple[float, float] = (-2.7, 2.7),
    size_px: int = 720,
    title: str = "COLMAP SfM vs Simulator Ground Truth (Top-Down XY)",
) -> np.ndarray:
    """Render a headless top-down RGB comparison plot of GT vs aligned COLMAP poses."""
    canvas = np.full((size_px, size_px, 3), (244, 246, 249), dtype=np.uint8)
    x_min, x_max = x_bounds
    y_min, y_max = y_bounds
    span_x = max(1e-6, x_max - x_min)
    span_y = max(1e-6, y_max - y_min)

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        px = int(round((wx - x_min) / span_x * (size_px - 1)))
        py = int(round((y_max - wy) / span_y * (size_px - 1)))
        return (
            int(np.clip(px, 0, size_px - 1)),
            int(np.clip(py, 0, size_px - 1)),
        )

    # Metric 1 m grid.
    for gx in range(math.floor(x_min), math.ceil(x_max) + 1):
        p0 = to_px(float(gx), y_min)
        p1 = to_px(float(gx), y_max)
        cv2.line(canvas, p0, p1, (218, 224, 232), 1)
    for gy in range(math.floor(y_min), math.ceil(y_max) + 1):
        p0 = to_px(x_min, float(gy))
        p1 = to_px(x_max, float(gy))
        cv2.line(canvas, p0, p1, (218, 224, 232), 1)

    # Draw nominal room walls at [-2.5, 2.5] if inside bounds.
    rx0, rx1 = max(x_min, -2.5), min(x_max, 2.5)
    ry0, ry1 = max(y_min, -2.5), min(y_max, 2.5)
    cv2.rectangle(canvas, to_px(rx0, ry1), to_px(rx1, ry0), (140, 148, 160), 2)

    # Overlay Sim(3)-aligned reconstructed 3D points (wall/obstacle height band).
    if points_xyz is not None and len(points_xyz) > 0:
        pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
        mask = (
            (pts[:, 0] >= x_min)
            & (pts[:, 0] <= x_max)
            & (pts[:, 1] >= y_min)
            & (pts[:, 1] <= y_max)
            & (pts[:, 2] >= 0.15)
            & (pts[:, 2] <= 2.35)
        )
        sel_pts = pts[mask]
        sel_cols: np.ndarray | None = None
        if points_rgb is not None and len(points_rgb) == len(pts):
            sel_cols = np.asarray(points_rgb, dtype=np.uint8).reshape(-1, 3)[mask]
        for i in range(sel_pts.shape[0]):
            px, py = to_px(float(sel_pts[i, 0]), float(sel_pts[i, 1]))
            if sel_cols is not None:
                c = (int(sel_cols[i, 0]), int(sel_cols[i, 1]), int(sel_cols[i, 2]))
            else:
                c = (155, 165, 180)
            cv2.circle(canvas, (px, py), 1, c, -1)

    # Draw trajectories and pairwise error segments.
    gt_pts = [to_px(float(p[0]), float(p[1])) for p in metrics.gt_centers]
    est_pts = [to_px(float(p[0]), float(p[1])) for p in metrics.aligned_est_centers]

    for gp, ep in zip(gt_pts, est_pts, strict=True):
        cv2.line(canvas, gp, ep, (215, 120, 120), 1, cv2.LINE_AA)

    for i in range(1, len(gt_pts)):
        cv2.line(canvas, gt_pts[i - 1], gt_pts[i], (36, 108, 214), 2, cv2.LINE_AA)
    for i in range(1, len(est_pts)):
        cv2.line(canvas, est_pts[i - 1], est_pts[i], (228, 92, 34), 2, cv2.LINE_AA)

    for gp in gt_pts:
        cv2.circle(canvas, gp, 4, (36, 108, 214), -1, cv2.LINE_AA)
    for ep in est_pts:
        cv2.circle(canvas, ep, 3, (228, 92, 34), -1, cv2.LINE_AA)
        cv2.circle(canvas, ep, 4, (255, 255, 255), 1, cv2.LINE_AA)

    header = np.full((56, size_px, 3), (28, 32, 38), dtype=np.uint8)
    cv2.putText(
        header,
        title,
        (14, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (240, 244, 248),
        1,
        cv2.LINE_AA,
    )
    stats_line = (
        f"Registered: {metrics.num_registered}/{metrics.num_gt_images} "
        f"({metrics.registration_ratio * 100:.1f}%) | "
        f"Scale: {metrics.sim3_scale:.3f} | "
        f"ATE RMSE: {metrics.ate_rmse_m:.3f}m | "
        f"Rot med: {metrics.rot_median_deg:.2f} deg"
    )
    cv2.putText(
        header,
        stats_line,
        (14, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (185, 212, 238),
        1,
        cv2.LINE_AA,
    )

    footer = np.full((34, size_px, 3), (28, 32, 38), dtype=np.uint8)
    cv2.circle(footer, (22, 17), 5, (36, 108, 214), -1)
    cv2.putText(
        footer,
        "Ground Truth",
        (34, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (225, 232, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.circle(footer, (158, 17), 5, (228, 92, 34), -1)
    cv2.putText(
        footer,
        "COLMAP SfM (Sim3-aligned)",
        (170, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (225, 232, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.line(footer, (395, 17), (415, 17), (215, 120, 120), 2)
    cv2.putText(
        footer,
        "Position error",
        (422, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (225, 232, 240),
        1,
        cv2.LINE_AA,
    )

    return np.vstack([header, canvas, footer])
