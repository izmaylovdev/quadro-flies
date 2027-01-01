"""Headless tests for Milestone 8: Sim-to-Real Robustness (zero ML)."""

from __future__ import annotations

import math

import numpy as np

from quadro_flies.control.vacuum_explorer import _depth_sector_stats
from quadro_flies.envs.room_aviary import DynamicObstacleSpec, RoomAviary, RoomConfig
from quadro_flies.mapping.ekf import DroneStateEKF, EKFConfig
from quadro_flies.mapping.occupancy_grid import OccupancyGrid, OccupancyGridConfig
from quadro_flies.mapping.pose_graph import wrap_angle
from quadro_flies.mapping.visual_odometry import _sample_clean_depths
from quadro_flies.sensors.noise_models import SensorNoiseConfig, SensorNoiseModel
from quadro_flies.sensors.pov_camera import CameraConfig, CameraFrame, DronePOVCamera
from quadro_flies.sim.explore_demo import run_explore_demo


def test_sensor_noise_models_and_nan_safety() -> None:
    """Clean preset is a no-op; realistic adds quadratic noise, dropouts, and NaN safety."""
    clean_model = SensorNoiseModel(SensorNoiseConfig.clean())
    assert clean_model.is_clean
    depth = np.full((60, 80), 2.0, dtype=np.float32)
    assert clean_model.corrupt_depth(depth) is depth

    noisy_model = SensorNoiseModel(SensorNoiseConfig.realistic(seed=7))
    assert not noisy_model.is_clean

    # Quadratic depth error: std at 3.5 m must exceed std at 0.8 m.
    d_near = np.full((200, 200), 0.8, dtype=np.float32)
    d_far = np.full((200, 200), 3.5, dtype=np.float32)
    c_near = noisy_model.corrupt_depth(d_near)
    c_far = noisy_model.corrupt_depth(d_far)
    near_fin = c_near[np.isfinite(c_near)]
    far_fin = c_far[np.isfinite(c_far)]
    assert float(np.std(far_fin)) > float(np.std(near_fin)) * 2.0
    assert int(np.sum(~np.isfinite(c_near))) > 100

    # Bias drift on IMU gyro & barometer.
    b0 = noisy_model.sample_imu_baro(
        gt_vel_world=np.zeros(3),
        gt_yaw=0.0,
        gt_z=1.0,
        dt=0.05,
    )
    for _ in range(200):
        b1 = noisy_model.sample_imu_baro(
            gt_vel_world=np.zeros(3),
            gt_yaw=0.0,
            gt_z=1.0,
            dt=0.05,
            prev_gt_vel_world=np.zeros(3),
            prev_gt_yaw=0.0,
        )
    assert abs(b0.true_gyro_bias_rad_s) > 0.0
    assert b1.true_gyro_bias_rad_s != b0.true_gyro_bias_rad_s
    assert b1.true_baro_bias_m != b0.true_baro_bias_m

    # NaN-safe sector stats & VO depth patch sampling.
    all_nan = np.full((60, 80), np.nan, dtype=np.float32)
    ahead, left, right = _depth_sector_stats(all_nan)
    assert all(math.isfinite(v) for v in (ahead, left, right))

    patch_depth = np.full((20, 20), 1.5, dtype=np.float32)
    patch_depth[9, 9] = np.nan
    patch_depth[9, 10] = np.nan
    patch_depth[10, 9] = np.nan
    sampled, valid = _sample_clean_depths(
        patch_depth,
        pts_uv=np.array([[10.0, 10.0]], dtype=np.float64),
        min_depth_m=0.2,
        max_depth_m=4.5,
    )
    assert bool(valid[0]) is True
    assert abs(float(sampled[0]) - 1.5) < 0.05

    # NaN-safe OccupancyGrid update.
    k = np.array([[60.0, 0.0, 40.0], [0.0, 60.0, 30.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    grid = OccupancyGrid(OccupancyGridConfig(resolution_m=0.10))
    frame = CameraFrame(
        rgb=np.zeros((60, 80, 3), dtype=np.uint8),
        depth_m=c_far[:60, :80].copy(),
        timestamp_sec=0.0,
        camera_pos=np.array([0.0, 0.0, 1.0]),
        camera_quat=np.array([0.0, 0.0, 0.0, 1.0]),
        intrinsics=k,
    )
    grid.update(frame)
    assert np.all(np.isfinite(grid.log_odds))


def test_ekf_fusion_gyro_bias_and_outlier_rejection() -> None:
    """EKF beats raw noisy VO/gyro, learns gyro bias, and rejects VO spikes."""
    rng = np.random.default_rng(123)
    dt = 1.0 / 30.0
    total_sec = 15.0
    steps = int(total_sec / dt)
    true_bgz = math.radians(3.0)
    true_b_baro = 0.15

    ekf = DroneStateEKF(EKFConfig())
    ekf.reset(np.array([1.2, 0.0, 1.0]), initial_yaw=math.pi * 0.5)

    raw_gyro_yaw = math.pi * 0.5
    ekf_pos_errs: list[float] = []
    vo_pos_errs: list[float] = []
    ekf_yaw_errs: list[float] = []
    gyro_yaw_errs: list[float] = []

    omega = 0.45
    radius = 1.2
    prev_vel: np.ndarray | None = None
    prev_yaw: float | None = None

    for k in range(steps):
        t = k * dt
        gt_pos = np.array([radius * math.cos(omega * t), radius * math.sin(omega * t), 1.0])
        gt_vel = np.array(
            [-radius * omega * math.sin(omega * t), radius * omega * math.cos(omega * t), 0.0]
        )
        gt_yaw = wrap_angle(omega * t + math.pi * 0.5)
        if prev_vel is None or prev_yaw is None:
            accel_w = np.zeros(3)
            true_omega_z = omega
        else:
            accel_w = (gt_vel - prev_vel) / dt
            true_omega_z = wrap_angle(gt_yaw - prev_yaw) / dt
        prev_vel = gt_vel
        prev_yaw = gt_yaw

        cy, sy = math.cos(gt_yaw), math.sin(gt_yaw)
        accel_b = np.array(
            [
                cy * accel_w[0] + sy * accel_w[1],
                -sy * accel_w[0] + cy * accel_w[1],
                accel_w[2],
            ]
        ) + rng.normal(0.0, 0.15, size=3)
        gyro_z = true_omega_z + true_bgz + float(rng.normal(0.0, math.radians(0.8)))
        baro_z = float(gt_pos[2]) + true_b_baro + float(rng.normal(0.0, 0.025))

        raw_gyro_yaw = wrap_angle(raw_gyro_yaw + gyro_z * dt)
        ekf.predict(accel_b, gyro_z, dt)
        ekf.update_barometer(baro_z)

        # Simulate 2-second VO dropout around t in [6, 8].
        in_dropout = 6.0 <= t < 8.0
        if (k % 3 == 0) and not in_dropout:
            vo_pos = gt_pos + rng.normal(0.0, 0.06, size=3)
            if k == 120:
                # Inject a massive 5.0 m VO outlier spike.
                vo_pos = gt_pos + np.array([5.0, -3.5, 0.0])
                ekf.update_vo_position(vo_pos, used_fallback=False, inliers=30)
            else:
                vo_pos_errs.append(float(np.linalg.norm(vo_pos - gt_pos)))
                ekf.update_vo_position(vo_pos, used_fallback=False, inliers=30)

        # Periodic loop-closure SE(2) anchors (simulating revisiting features).
        if k > 0 and (k % 45 == 0):
            ekf.update_loop_closure(
                float(gt_pos[0]) + float(rng.normal(0.0, 0.015)),
                float(gt_pos[1]) + float(rng.normal(0.0, 0.015)),
                wrap_angle(gt_yaw + float(rng.normal(0.0, math.radians(0.6)))),
            )

        st = ekf.state
        ekf_pos_errs.append(float(np.linalg.norm(st.pos - gt_pos)))
        ekf_yaw_errs.append(abs(wrap_angle(st.yaw - gt_yaw)))
        gyro_yaw_errs.append(abs(wrap_angle(raw_gyro_yaw - gt_yaw)))

    ekf_pos_rmse = float(np.sqrt(np.mean(np.square(ekf_pos_errs))))
    vo_pos_rmse = float(np.sqrt(np.mean(np.square(vo_pos_errs))))
    ekf_yaw_rmse = float(np.sqrt(np.mean(np.square(ekf_yaw_errs))))
    gyro_yaw_rmse = float(np.sqrt(np.mean(np.square(gyro_yaw_errs))))

    assert ekf.rejected_updates >= 1
    assert ekf_pos_rmse < vo_pos_rmse
    assert ekf_yaw_rmse < gyro_yaw_rmse
    assert abs(ekf.state.gyro_bias_z - true_bgz) < math.radians(1.0)


def test_low_battery_auto_return_to_home() -> None:
    """Short battery budget triggers automatic RTH and docks with >0% remaining."""
    result = run_explore_demo(
        gui=False,
        layout="default",
        pose_source="slam",
        duration_sec=45.0,
        battery_hover_sec=24.0,
    )
    assert result.low_battery_rth_triggered is True
    assert result.returned_home is True
    assert result.home_error_m is not None and result.home_error_m < 0.40
    assert result.battery_remaining_pct > 0.0
    assert result.collisions == 0


def test_dynamic_obstacle_ghost_clearing_and_avoidance() -> None:
    """Ray-through clearing removes ghost walls and dynamic flight stays collision-free."""
    # Part A: direct ghost-wall & tall-height clearing check.
    dyn = DynamicObstacleSpec(
        name="mover",
        waypoints=((0.0, 0.0, 0.80), (0.0, 1.80, 0.80)),
        half_extents=(0.15, 0.15, 0.80),
        speed_m_s=1.0,
    )
    room_cfg = RoomConfig(
        start_xyz=(-1.2, 0.0, 1.0),
        goal_xyz=(2.0, 0.0, 1.0),
        terminate_on_goal=False,
        obstacles=(),
        dynamic_obstacles=(dyn,),
        enable_textures=True,
    )
    env = RoomAviary(gui=False, ctrl_freq=120, config=room_cfg)
    cam = DronePOVCamera(CameraConfig(width=160, height=120, stabilize_horizon=True))
    grid = OccupancyGrid(
        OccupancyGridConfig(
            resolution_m=0.05,
            enable_25d=True,
            enable_dynamic_clearing=True,
        )
    )
    try:
        env.reset(seed=42)
        env.set_target_yaw(0.0)
        state = env._getDroneStateVector(0)
        frame_hit = cam.capture(env.CLIENT, state[0:3], state[3:7], timestamp_sec=0.0)
        # Fuse 3 frames while dynamic obstacle stands directly at (0.0, 0.0).
        for _ in range(3):
            grid.update(frame_hit)
        ix, iy = grid.world_to_cell(-0.15, 0.0)
        patch_hit = grid.log_odds[iy - 2 : iy + 3, ix - 2 : ix + 3]
        assert float(np.max(patch_hit)) > 0.6

        # Advance simulation ~1.8 s so obstacle moves far north to (0.0, ~1.8).
        hover = np.zeros((1, 4), dtype=np.float32)
        for _ in range(216):
            env.step(hover)
        state2 = env._getDroneStateVector(0)
        frame_clear = cam.capture(env.CLIENT, state2[0:3], state2[3:7], timestamp_sec=1.8)
        for _ in range(4):
            grid.update(frame_clear)
        patch_clear = grid.log_odds[iy - 2 : iy + 3, ix - 2 : ix + 3]
        h_clear = grid.max_height_m[iy - 2 : iy + 3, ix - 2 : ix + 3]
        assert float(np.mean(patch_clear)) < 0.0
        assert float(np.nanmax(h_clear)) < 0.5
    finally:
        env.close()

    # Part B: headless autonomous exploration with moving obstacle.
    result = run_explore_demo(
        gui=False,
        layout="default",
        pose_source="slam",
        dynamic_obstacles=True,
        duration_sec=40.0,
    )
    assert result.collisions == 0
    assert result.coverage_ratio >= 0.65


def test_end_to_end_sim_to_real_flight() -> None:
    """Realistic sensor noise + 9D EKF + dynamic obstacle + battery runs cleanly."""
    result = run_explore_demo(
        gui=False,
        layout="default",
        pose_source="slam",
        sensor_noise="realistic",
        enable_ekf=True,
        dynamic_obstacles=True,
        battery_hover_sec=180.0,
        duration_sec=90.0,
    )
    assert result.ekf_enabled is True
    assert result.collisions == 0
    assert result.coverage_ratio >= 0.70
    assert result.drift_metrics is not None
    assert result.drift_metrics.ate_rmse_m < 0.45
    assert result.returned_home is True
