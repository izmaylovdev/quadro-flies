"""Headless tests for Milestone 9: smooth spline trajectories & lookahead pursuit."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from quadro_flies.control.pursuit import LookaheadPursuitController, PursuitConfig
from quadro_flies.control.trajectory import (
    TrajectoryConfig,
    compute_trajectory_metrics,
    generate_smooth_trajectory,
    make_grid_safety_checker,
    make_voxel_safety_checker,
)
from quadro_flies.mapping.occupancy_grid import OccupancyGrid, OccupancyGridConfig
from quadro_flies.mapping.voxel_grid import VoxelGrid, VoxelGridConfig
from quadro_flies.sim.explore_demo import run_explore_demo
from quadro_flies.sim.mission_demo import run_mission_demo


def test_min_snap_and_cubic_spline_continuity_and_collision_safety() -> None:
    """Both min_snap and cubic splines stay inside inflated free C-space."""
    # Build a synthetic 2D L-corridor occupancy grid.
    grid = OccupancyGrid(
        OccupancyGridConfig(
            x_bounds=(-2.5, 2.5),
            y_bounds=(-2.5, 2.5),
            resolution_m=0.05,
        )
    )
    # Mark interior free, then place a tight inner corner block.
    grid.log_odds[:, :] = -3.0
    ix0, iy0 = grid.world_to_cell(-2.5, -2.5)
    ix1, iy1 = grid.world_to_cell(2.5, 2.5)
    grid.log_odds[iy0 : iy0 + 2, :] = 3.0
    grid.log_odds[iy1 - 1 :, :] = 3.0
    grid.log_odds[:, ix0 : ix0 + 2] = 3.0
    grid.log_odds[:, ix1 - 1 :] = 3.0
    # Corner obstacle forcing an L-turn around (0.0, 0.0).
    ox0, oy0 = grid.world_to_cell(-0.2, -0.2)
    ox1, oy1 = grid.world_to_cell(0.6, 0.6)
    grid.log_odds[oy0:oy1, ox0:ox1] = 3.0

    checker_2d = make_grid_safety_checker(grid, robot_radius_m=0.28)
    waypoints_2d = [(-1.4, -0.9), (-1.4, 1.2), (1.3, 1.2)]

    for spline_type in ("min_snap", "cubic"):
        traj = generate_smooth_trajectory(
            waypoints_2d,
            config=TrajectoryConfig(spline_type=spline_type, nominal_speed_m_s=0.70),
            is_point_safe=checker_2d,
            is_3d=False,
        )
        assert traj.total_length_m > 3.5
        assert math.hypot(traj.points[0, 0] - (-1.4), traj.points[0, 1] - (-0.9)) < 1e-3
        assert math.hypot(traj.points[-1, 0] - 1.3, traj.points[-1, 1] - 1.2) < 1e-3
        for pt in traj.points:
            assert checker_2d(float(pt[0]), float(pt[1]), float(pt[2]))

    # Build a synthetic 3D voxel archway.
    vg = VoxelGrid(
        VoxelGridConfig(
            x_bounds=(-2.0, 2.0),
            y_bounds=(-2.0, 2.0),
            z_bounds=(0.0, 2.4),
            resolution_m=0.10,
            robot_radius_xy_m=0.25,
            robot_radius_z_m=0.25,
        )
    )
    vg.log_odds[:, :, :] = -3.0
    # Overhead lintel at x in [-0.1, 0.1], z >= 1.2.
    vx0, _, vz0 = vg.world_to_voxel(-0.1, 0.0, 1.2)
    vx1, _, _ = vg.world_to_voxel(0.1, 0.0, 2.3)
    vg.log_odds[vz0:, :, vx0 : vx1 + 1] = 3.0
    vg._inflated_cache.clear()

    checker_3d = make_voxel_safety_checker(vg, robot_radius_xy_m=0.25, robot_radius_z_m=0.25)
    waypoints_3d = [(-1.2, 0.0, 1.0), (-0.4, 0.0, 0.7), (0.4, 0.0, 0.7), (1.2, 0.0, 1.1)]
    traj_3d = generate_smooth_trajectory(
        waypoints_3d,
        config=TrajectoryConfig(spline_type="min_snap", nominal_speed_m_s=0.65),
        is_point_safe=checker_3d,
        is_3d=True,
    )
    assert traj_3d.total_length_m > 2.2
    for pt in traj_3d.points:
        assert checker_3d(float(pt[0]), float(pt[1]), float(pt[2]))


def test_lookahead_pursuit_tracks_curved_path_without_halting() -> None:
    """Pure Pursuit tracks a 90-degree smooth curve smoothly with low CTE."""
    traj = generate_smooth_trajectory(
        [(-1.5, 0.0), (0.0, 0.0), (0.0, 1.5)],
        config=TrajectoryConfig(spline_type="min_snap", nominal_speed_m_s=0.70),
        is_3d=False,
    )
    pursuit = LookaheadPursuitController(PursuitConfig())
    pursuit.reset()

    dt = 1.0 / 30.0
    pos = np.array([-1.5, 0.0, 1.0], dtype=np.float64)
    yaw = 0.0
    positions: list[tuple[float, float, float]] = []
    ctes: list[float] = []
    last_idx = 0
    arrived = False

    for _ in range(300):
        cmd = pursuit.compute_command(
            pos_xyz=pos,
            drone_yaw=yaw,
            trajectory=traj,
            cruise_speed_scale=0.80,
            dt=dt,
            is_3d=False,
        )
        assert cmd.closest_index >= last_idx
        last_idx = cmd.closest_index
        ctes.append(cmd.cross_track_error_m)
        positions.append((float(pos[0]), float(pos[1]), float(pos[2])))
        if cmd.arrived:
            arrived = True
            break
        err = math.atan2(math.sin(cmd.desired_yaw - yaw), math.cos(cmd.desired_yaw - yaw))
        yaw += max(-1.5 * dt, min(1.5 * dt, err))
        pos[0] += cmd.vx * dt
        pos[1] += cmd.vy * dt

    assert arrived
    metrics = compute_trajectory_metrics(positions_xyz=positions, dt=dt, cross_track_errors_m=ctes)
    assert metrics.cte_rmse_m < 0.12
    assert metrics.stop_fraction < 0.10


def test_smooth_pursuit_improves_smoothness_vs_discrete() -> None:
    """Headless A/B comparison: min-snap pursuit flies smoother than discrete."""
    res_discrete = run_explore_demo(
        gui=False,
        layout="cluttered",
        duration_sec=35.0,
        pose_source="gt",
        enable_rth=False,
        trajectory_mode="discrete",
    )
    res_smooth = run_explore_demo(
        gui=False,
        layout="cluttered",
        duration_sec=35.0,
        pose_source="gt",
        enable_rth=False,
        trajectory_mode="min-snap",
    )

    assert res_discrete.collisions == 0
    assert res_smooth.collisions == 0
    assert res_smooth.coverage_ratio >= 0.70
    assert res_discrete.trajectory_metrics is not None
    assert res_smooth.trajectory_metrics is not None

    tm_disc = res_discrete.trajectory_metrics
    tm_smooth = res_smooth.trajectory_metrics
    assert tm_smooth.cte_rmse_m < 0.25
    assert tm_smooth.stop_fraction < tm_disc.stop_fraction


def test_smooth_pursuit_3d_multilevel_flight() -> None:
    """Smooth 3D min-snap + lookahead pursuit navigates the multilevel arena."""
    res = run_explore_demo(
        gui=False,
        layout="multilevel",
        enable_3d=True,
        duration_sec=65.0,
        pose_source="gt",
        enable_rth=True,
        trajectory_mode="min-snap",
    )
    assert res.collisions == 0
    assert res.coverage_ratio >= 0.70
    assert res.trajectory_metrics is not None
    assert res.trajectory_metrics.cte_rmse_m < 0.30


def test_smooth_pursuit_patrol_mission(tmp_path: Path) -> None:
    """Patrol mission on a saved map bundle completes smoothly with low CTE."""
    bundle_dir = tmp_path / "default_bundle"
    explore_res = run_explore_demo(
        gui=False,
        layout="default",
        duration_sec=35.0,
        pose_source="gt",
        enable_rth=False,
        save_bundle_dir=bundle_dir,
        trajectory_mode="min-snap",
    )
    assert explore_res.bundle_dir is not None

    mission_res = run_mission_demo(
        map_bundle_dir=bundle_dir,
        mission_type="patrol",
        gui=False,
        duration_sec=75.0,
        pose_source="gt",
        enable_rth=True,
        output_dir=tmp_path / "patrol_out",
        trajectory_mode="min-snap",
    )
    assert mission_res.completed
    assert mission_res.collisions == 0
    assert mission_res.returned_home
    assert len(mission_res.waypoints_visited) >= 2
    assert mission_res.trajectory_metrics is not None
    assert mission_res.trajectory_metrics.cte_rmse_m < 0.28
