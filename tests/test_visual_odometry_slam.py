"""Headless tests for Milestone 4: Visual Odometry, Pose-Graph, and Loop-Closure SLAM."""

from __future__ import annotations

import math

import numpy as np
import pybullet as p

from quadro_flies.envs.room_aviary import RoomAviary, RoomConfig
from quadro_flies.mapping import (
    Pose2D,
    PoseGraph2D,
    RGBDVisualOdometry,
    compute_slam_drift_metrics,
    se2_between,
    se2_compose,
    wrap_angle,
    yaw_from_quaternion,
)
from quadro_flies.sensors.pov_camera import CameraConfig, DronePOVCamera
from quadro_flies.sim.explore_demo import run_explore_demo


def test_pose_graph_jacobians_match_finite_differences() -> None:
    pi = Pose2D(x=0.35, y=-0.42, yaw=0.61)
    pj = Pose2D(x=1.18, y=0.74, yaw=-0.48)
    meas = Pose2D(x=0.95, y=0.52, yaw=-1.02)
    e0, a_ana, b_ana = PoseGraph2D.edge_error_and_jacobians(pi, pj, meas)

    eps = 1e-6
    a_num = np.zeros((3, 3), dtype=np.float64)
    b_num = np.zeros((3, 3), dtype=np.float64)
    for col in range(3):
        delta_i = [0.0, 0.0, 0.0]
        delta_i[col] = eps
        pi_plus = Pose2D(pi.x + delta_i[0], pi.y + delta_i[1], wrap_angle(pi.yaw + delta_i[2]))
        e_plus, _, _ = PoseGraph2D.edge_error_and_jacobians(pi_plus, pj, meas)
        a_num[:, col] = (e_plus - e0) / eps

        delta_j = [0.0, 0.0, 0.0]
        delta_j[col] = eps
        pj_plus = Pose2D(pj.x + delta_j[0], pj.y + delta_j[1], wrap_angle(pj.yaw + delta_j[2]))
        e_plus_j, _, _ = PoseGraph2D.edge_error_and_jacobians(pi, pj_plus, meas)
        b_num[:, col] = (e_plus_j - e0) / eps

    assert np.allclose(a_ana, a_num, atol=1e-5)
    assert np.allclose(b_ana, b_num, atol=1e-5)


def test_pose_graph_loop_closure_corrects_square_drift_and_rejects_outlier() -> None:
    # True 4-side square loop returning to origin (20 steps).
    gt_poses: list[Pose2D] = [Pose2D(0.0, 0.0, 0.0)]
    steps: list[Pose2D] = []
    for side in range(4):
        for k in range(5):
            dyaw = math.pi * 0.5 if k == 4 else 0.0
            rel = Pose2D(0.4, 0.0, dyaw)
            steps.append(rel)
            gt_poses.append(se2_compose(gt_poses[-1], rel))

    # Inject systematic odometry drift on every step.
    graph = PoseGraph2D()
    est_poses: list[Pose2D] = [Pose2D(0.0, 0.0, 0.0)]
    graph.add_node(est_poses[0])
    for idx, rel in enumerate(steps):
        noisy_rel = Pose2D(rel.x + 0.015, rel.y - 0.01, wrap_angle(rel.yaw + 0.02))
        est_poses.append(se2_compose(est_poses[-1], noisy_rel))
        graph.add_node(est_poses[-1])
        graph.add_odometry_edge(idx, idx + 1, noisy_rel)

    before_errs = [
        math.hypot(est_poses[i].x - gt_poses[i].x, est_poses[i].y - gt_poses[i].y)
        for i in range(len(gt_poses))
    ]
    before_ate = float(np.sqrt(np.mean(np.square(before_errs))))
    assert before_ate > 0.25

    # Add true loop-closure edge connecting final node back to node 0.
    true_loop_meas = se2_between(gt_poses[-1], gt_poses[0])
    graph.add_loop_edge(len(gt_poses) - 1, 0, true_loop_meas)
    res = graph.optimize(max_iterations=20)
    assert res.converged

    after_errs = [
        math.hypot(graph.nodes[i].x - gt_poses[i].x, graph.nodes[i].y - gt_poses[i].y)
        for i in range(len(gt_poses))
    ]
    after_ate = float(np.sqrt(np.mean(np.square(after_errs))))
    assert after_ate < 0.35 * before_ate
    # Loop closure snaps the revisited final corner tightly back to node 0.
    assert after_errs[-1] < 0.05

    # Now add a wildly wrong outlier loop edge; Huber IRLS should bound its impact.
    good_nodes = list(graph.nodes)
    graph.add_loop_edge(10, 0, Pose2D(8.0, -7.0, 2.5))
    graph.optimize(max_iterations=10, huber_delta=0.25)
    outlier_shift = max(
        math.hypot(graph.nodes[i].x - good_nodes[i].x, graph.nodes[i].y - good_nodes[i].y)
        for i in range(len(good_nodes))
    )
    assert outlier_shift < 0.60


def test_ate_and_rpe_metrics_exact_values() -> None:
    gt = np.array(
        [[0.1 * i, 0.0, 0.0] for i in range(20)],
        dtype=np.float64,
    )
    # Constant +0.30 m XY offset => ATE = 0.30 m, RPE = 0.0 m.
    est_const = gt.copy()
    est_const[:, 0] += 0.30
    m_const = compute_slam_drift_metrics(est_const, gt, rpe_delta=5)
    assert abs(m_const.ate_rmse_m - 0.30) < 1e-9
    assert abs(m_const.rpe_trans_rmse_m) < 1e-9
    assert abs(m_const.yaw_rmse_deg) < 1e-9

    # Linear drift of +0.01 m/step => over 5 steps, RPE = 0.05 m.
    est_drift = gt.copy()
    est_drift[:, 0] += np.array([0.01 * i for i in range(20)])
    m_drift = compute_slam_drift_metrics(est_drift, gt, rpe_delta=5)
    assert abs(m_drift.rpe_trans_rmse_m - 0.05) < 1e-9


def test_rgbd_visual_odometry_tracks_pybullet_motion() -> None:
    env = RoomAviary(
        gui=False,
        config=RoomConfig(start_xyz=(-1.2, 0.0, 1.0), terminate_on_goal=False),
    )
    cam = DronePOVCamera(CameraConfig(width=240, height=180, stabilize_horizon=True))
    vo = RGBDVisualOdometry()
    try:
        env.reset(seed=42)
        waypoints: list[tuple[float, float, float]] = []
        # 360-degree spin in place (tests camera lever-arm compensation).
        for y in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False):
            waypoints.append((-1.2, 0.0, float(y)))
        # Forward, left, and turn trajectory.
        for x in np.linspace(-1.2, 0.6, 18):
            waypoints.append((float(x), 0.0, 0.0))
        for dy in np.linspace(0.0, 1.0, 12):
            waypoints.append((0.6, float(dy), math.radians(25.0)))

        vo.reset(np.array([-1.2, 0.0, 1.0]), initial_yaw=0.0)
        prev_yaw = 0.0
        pos_errs: list[float] = []
        fallbacks = 0
        for idx, (wx, wy, wyaw) in enumerate(waypoints):
            pos = np.array([wx, wy, 1.0], dtype=np.float64)
            quat = np.array(p.getQuaternionFromEuler([0.0, 0.0, wyaw]), dtype=np.float64)
            frame = cam.capture(env.CLIENT, pos, quat, timestamp_sec=idx / 30.0)
            gt_yaw = yaw_from_quaternion(quat)
            dyaw = 0.0 if idx == 0 else wrap_angle(gt_yaw - prev_yaw)
            prev_yaw = gt_yaw
            est = vo.update(
                rgb=frame.rgb,
                depth_m=frame.depth_m,
                intrinsics=frame.intrinsics,
                imu_delta_yaw=dyaw,
                baro_z=1.0,
            )
            if est.used_fallback:
                fallbacks += 1
            pos_errs.append(math.hypot(float(est.drone_pos[0] - wx), float(est.drone_pos[1] - wy)))

        ate_rmse = float(np.sqrt(np.mean(np.square(pos_errs))))
        fallback_rate = fallbacks / float(len(waypoints))
        assert ate_rmse < 0.20, f"VO ATE too high: {ate_rmse:.3f}m"
        assert fallback_rate < 0.15, f"VO fallback rate too high: {fallback_rate:.2%}"
    finally:
        env.close()


def test_gps_denied_slam_headless_default_and_cluttered() -> None:
    res_def = run_explore_demo(
        gui=False,
        layout="default",
        duration_sec=35.0,
        pose_source="slam",
    )
    assert res_def.collisions == 0
    assert res_def.coverage_ratio >= 0.88
    assert res_def.drift_metrics is not None
    assert res_def.drift_metrics.ate_rmse_m < 0.25
    assert res_def.drift_metrics.rpe_trans_rmse_m < 0.12
    assert res_def.loop_closures >= 1

    res_clut = run_explore_demo(
        gui=False,
        layout="cluttered",
        duration_sec=30.0,
        pose_source="slam",
    )
    assert res_clut.collisions == 0
    assert res_clut.coverage_ratio >= 0.70
    assert res_clut.drift_metrics is not None
    assert res_clut.drift_metrics.ate_rmse_m < 0.30


def test_loop_closure_reduces_drift_under_gyro_bias() -> None:
    res_vo = run_explore_demo(
        gui=False,
        layout="default",
        duration_sec=35.0,
        pose_source="vo",
        imu_yaw_drift_deg_s=1.5,
    )
    res_slam = run_explore_demo(
        gui=False,
        layout="default",
        duration_sec=35.0,
        pose_source="slam",
        imu_yaw_drift_deg_s=1.5,
    )
    assert res_vo.drift_metrics is not None
    assert res_slam.drift_metrics is not None
    assert res_slam.loop_closures >= 1
    assert res_slam.drift_metrics.final_drift_m < res_vo.drift_metrics.final_drift_m
    assert res_slam.drift_metrics.yaw_max_deg <= res_vo.drift_metrics.yaw_max_deg
