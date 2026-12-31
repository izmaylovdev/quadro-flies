"""Standard ATE / RPE trajectory drift metrics and comparison plots (zero ML)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from quadro_flies.mapping.pose_graph import Pose2D, se2_between, wrap_angle


@dataclass(frozen=True)
class SlamDriftMetrics:
    """Metric trajectory error statistics comparing estimated SLAM/VO vs GT."""

    num_frames: int
    path_length_m: float
    ate_rmse_m: float
    ate_mean_m: float
    ate_median_m: float
    ate_max_m: float
    final_drift_m: float
    rpe_delta_frames: int
    rpe_trans_rmse_m: float
    rpe_trans_median_m: float
    rpe_yaw_rmse_deg: float
    yaw_rmse_deg: float
    yaw_max_deg: float
    num_keyframes: int
    num_loop_closures: int


def compute_slam_drift_metrics(
    est_xyyaw: np.ndarray,
    gt_xyyaw: np.ndarray,
    rpe_delta: int = 15,
    num_keyframes: int = 0,
    num_loop_closures: int = 0,
) -> SlamDriftMetrics:
    """Compute metric ATE and SE(2) RPE without Sim(3) rescaling."""
    est = np.asarray(est_xyyaw, dtype=np.float64).reshape(-1, 3)
    gt = np.asarray(gt_xyyaw, dtype=np.float64).reshape(-1, 3)
    if est.shape != gt.shape:
        raise ValueError(f"Mismatched trajectory shapes: {est.shape} vs {gt.shape}.")
    n = est.shape[0]
    if n == 0:
        return SlamDriftMetrics(
            num_frames=0,
            path_length_m=0.0,
            ate_rmse_m=0.0,
            ate_mean_m=0.0,
            ate_median_m=0.0,
            ate_max_m=0.0,
            final_drift_m=0.0,
            rpe_delta_frames=rpe_delta,
            rpe_trans_rmse_m=0.0,
            rpe_trans_median_m=0.0,
            rpe_yaw_rmse_deg=0.0,
            yaw_rmse_deg=0.0,
            yaw_max_deg=0.0,
            num_keyframes=num_keyframes,
            num_loop_closures=num_loop_closures,
        )

    pos_err = np.linalg.norm(est[:, :2] - gt[:, :2], axis=1)
    yaw_err_deg = np.array(
        [math.degrees(abs(wrap_angle(float(est[i, 2] - gt[i, 2])))) for i in range(n)],
        dtype=np.float64,
    )
    if n >= 2:
        step_dists = np.linalg.norm(np.diff(gt[:, :2], axis=0), axis=1)
        path_len = float(np.sum(step_dists))
    else:
        path_len = 0.0

    delta = max(1, min(int(rpe_delta), max(1, n - 1)))
    if n > delta:
        rpe_trans = np.empty(n - delta, dtype=np.float64)
        rpe_yaw = np.empty(n - delta, dtype=np.float64)
        for i in range(n - delta):
            gt_rel = se2_between(
                Pose2D(float(gt[i, 0]), float(gt[i, 1]), float(gt[i, 2])),
                Pose2D(float(gt[i + delta, 0]), float(gt[i + delta, 1]), float(gt[i + delta, 2])),
            )
            est_rel = se2_between(
                Pose2D(float(est[i, 0]), float(est[i, 1]), float(est[i, 2])),
                Pose2D(
                    float(est[i + delta, 0]),
                    float(est[i + delta, 1]),
                    float(est[i + delta, 2]),
                ),
            )
            err_rel = se2_between(gt_rel, est_rel)
            rpe_trans[i] = math.hypot(err_rel.x, err_rel.y)
            rpe_yaw[i] = math.degrees(abs(err_rel.yaw))
        rpe_trans_rmse = float(np.sqrt(np.mean(rpe_trans * rpe_trans)))
        rpe_trans_med = float(np.median(rpe_trans))
        rpe_yaw_rmse = float(np.sqrt(np.mean(rpe_yaw * rpe_yaw)))
    else:
        rpe_trans_rmse = 0.0
        rpe_trans_med = 0.0
        rpe_yaw_rmse = 0.0

    return SlamDriftMetrics(
        num_frames=n,
        path_length_m=path_len,
        ate_rmse_m=float(np.sqrt(np.mean(pos_err * pos_err))),
        ate_mean_m=float(np.mean(pos_err)),
        ate_median_m=float(np.median(pos_err)),
        ate_max_m=float(np.max(pos_err)),
        final_drift_m=float(pos_err[-1]),
        rpe_delta_frames=delta,
        rpe_trans_rmse_m=rpe_trans_rmse,
        rpe_trans_median_m=rpe_trans_med,
        rpe_yaw_rmse_deg=rpe_yaw_rmse,
        yaw_rmse_deg=float(np.sqrt(np.mean(yaw_err_deg * yaw_err_deg))),
        yaw_max_deg=float(np.max(yaw_err_deg)),
        num_keyframes=num_keyframes,
        num_loop_closures=num_loop_closures,
    )


def render_slam_drift_plot(
    est_xyyaw: np.ndarray,
    gt_xyyaw: np.ndarray,
    metrics: SlamDriftMetrics,
    loop_segments: Sequence[tuple[tuple[float, float], tuple[float, float]]] = (),
    x_bounds: tuple[float, float] = (-2.7, 2.7),
    y_bounds: tuple[float, float] = (-2.7, 2.7),
    size_px: int = 720,
    title: str = "GPS-Denied SLAM vs Simulator Ground Truth (Top-Down XY)",
) -> np.ndarray:
    """Render a headless top-down RGB plot comparing GT and SLAM/VO trajectories."""
    x_min, x_max = x_bounds
    y_min, y_max = y_bounds
    span_x = max(1e-6, x_max - x_min)
    span_y = max(1e-6, y_max - y_min)
    plot_h = int(size_px)
    plot_w = max(int(size_px), int(round(plot_h * span_x / span_y)))
    canvas = np.full((plot_h, plot_w, 3), (244, 246, 249), dtype=np.uint8)

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        px = int(round((wx - x_min) / span_x * (plot_w - 1)))
        py = int(round((y_max - wy) / span_y * (plot_h - 1)))
        return (
            int(np.clip(px, 0, plot_w - 1)),
            int(np.clip(py, 0, plot_h - 1)),
        )

    # 1 m metric grid.
    for gx in range(math.floor(x_min), math.ceil(x_max) + 1):
        cv2.line(canvas, to_px(float(gx), y_min), to_px(float(gx), y_max), (218, 224, 232), 1)
    for gy in range(math.floor(y_min), math.ceil(y_max) + 1):
        cv2.line(canvas, to_px(x_min, float(gy)), to_px(x_max, float(gy)), (218, 224, 232), 1)

    # Nominal room walls derived from bounds.
    rx0, rx1 = x_min + 0.2, x_max - 0.2
    ry0, ry1 = y_min + 0.2, y_max - 0.2
    if rx1 > rx0 and ry1 > ry0:
        cv2.rectangle(canvas, to_px(rx0, ry1), to_px(rx1, ry0), (140, 148, 160), 2)

    # Loop-closure links (magenta).
    for (x0, y0), (x1, y1) in loop_segments:
        p0 = to_px(x0, y0)
        p1 = to_px(x1, y1)
        cv2.line(canvas, p0, p1, (205, 50, 205), 2, cv2.LINE_AA)
        cv2.circle(canvas, p0, 4, (205, 50, 205), -1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 4, (205, 50, 205), -1, cv2.LINE_AA)

    gt = np.asarray(gt_xyyaw, dtype=np.float64).reshape(-1, 3)
    est = np.asarray(est_xyyaw, dtype=np.float64).reshape(-1, 3)

    if len(gt) >= 2:
        pts_gt = np.array([to_px(float(p[0]), float(p[1])) for p in gt], dtype=np.int32)
        cv2.polylines(canvas, [pts_gt], False, (36, 108, 214), 2, cv2.LINE_AA)
    if len(est) >= 2:
        pts_est = np.array([to_px(float(p[0]), float(p[1])) for p in est], dtype=np.int32)
        cv2.polylines(canvas, [pts_est], False, (232, 102, 28), 2, cv2.LINE_AA)

    if len(gt) >= 1:
        start_pt = to_px(float(gt[0, 0]), float(gt[0, 1]))
        cv2.circle(canvas, start_pt, 6, (40, 165, 80), -1, cv2.LINE_AA)
        cv2.circle(canvas, start_pt, 6, (25, 25, 25), 1, cv2.LINE_AA)
        end_gt = to_px(float(gt[-1, 0]), float(gt[-1, 1]))
        cv2.circle(canvas, end_gt, 5, (36, 108, 214), -1, cv2.LINE_AA)
    if len(est) >= 1:
        end_est = to_px(float(est[-1, 0]), float(est[-1, 1]))
        cv2.circle(canvas, end_est, 5, (232, 102, 28), -1, cv2.LINE_AA)

    header = np.full((56, plot_w, 3), (28, 32, 38), dtype=np.uint8)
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
        f"ATE RMSE: {metrics.ate_rmse_m:.3f}m (max {metrics.ate_max_m:.3f}m) | "
        f"RPE: {metrics.rpe_trans_rmse_m:.3f}m | "
        f"Yaw RMSE: {metrics.yaw_rmse_deg:.2f} deg | "
        f"Loops: {metrics.num_loop_closures}"
    )
    cv2.putText(
        header,
        stats_line,
        (14, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (185, 212, 238),
        1,
        cv2.LINE_AA,
    )

    footer = np.full((34, plot_w, 3), (28, 32, 38), dtype=np.uint8)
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
    cv2.circle(footer, (158, 17), 5, (232, 102, 28), -1)
    cv2.putText(
        footer,
        "Estimated (SLAM / VO)",
        (170, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (225, 232, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.line(footer, (365, 17), (387, 17), (205, 50, 205), 2)
    cv2.putText(
        footer,
        "Loop closure",
        (395, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (225, 232, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.circle(footer, (520, 17), 5, (40, 165, 80), -1)
    cv2.putText(
        footer,
        "Start",
        (532, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (225, 232, 240),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([header, canvas, footer])
