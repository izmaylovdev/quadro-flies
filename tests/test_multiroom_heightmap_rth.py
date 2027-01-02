"""Headless tests for Milestone 5: Multi-Room Apartment, 2.5D Height Map & RTH."""

from __future__ import annotations

import math

import numpy as np

from quadro_flies.mapping import OccupancyGrid, OccupancyGridConfig, Pose2D
from quadro_flies.sim.explore_demo import run_explore_demo


def test_25d_height_map_separates_low_furniture_from_walls_and_clears_doorways() -> None:
    cfg = OccupancyGridConfig(
        x_bounds=(-2.5, 2.5),
        y_bounds=(-2.5, 2.5),
        resolution_m=0.05,
        enable_25d=True,
        floor_z_max_m=0.14,
        max_flyover_height_m=0.95,
        vertical_clearance_m=0.35,
        default_cruise_z_m=1.0,
    )
    grid = OccupancyGrid(cfg)
    # Mark entire grid free first.
    grid.log_odds[:, :] = -2.0

    # Place a low table (0.85 m) centered at (-1.0, 0.0).
    tx0, ty0 = grid.world_to_cell(-1.25, -0.25)
    tx1, ty1 = grid.world_to_cell(-0.75, 0.25)
    grid.max_height_m[ty0 : ty1 + 1, tx0 : tx1 + 1] = 0.85

    # Place a full-height wall along x = 0.0 leaving a doorway y in [-0.65, +0.65].
    wx, _ = grid.world_to_cell(0.0, 0.0)
    _, wy_n0 = grid.world_to_cell(0.0, 0.65)
    _, wy_s1 = grid.world_to_cell(0.0, -0.65)
    grid.log_odds[wy_n0:, wx] = 3.0
    grid.max_height_m[wy_n0:, wx] = 2.0
    grid.log_odds[: wy_s1 + 1, wx] = 3.0
    grid.max_height_m[: wy_s1 + 1, wx] = 2.0

    low_mask = grid.low_obstacles_mask()
    assert bool(low_mask[(ty0 + ty1) // 2, (tx0 + tx1) // 2])
    # Full walls must NOT appear in low_obstacles_mask.
    assert not bool(low_mask[wy_n0 + 5, wx])
    assert not bool(low_mask[wy_s1 - 5, wx])

    alt_map = grid.required_altitude_map()
    cx_t, cy_t = grid.world_to_cell(-1.0, 0.0)
    # 0.85 + 0.35 = 1.20 m clearance required over the table.
    assert abs(float(alt_map[cy_t, cx_t]) - 1.20) < 0.02
    assert abs(grid.required_altitude_at(-1.0, 0.0) - 1.20) < 0.02

    # Doorway center MUST stay at cruise altitude (1.0 m) — no wall height bleed!
    dx, dy = grid.world_to_cell(0.0, 0.0)
    assert abs(float(alt_map[dy, dx]) - 1.0) < 1e-4
    assert abs(grid.required_altitude_at(0.0, 0.0) - 1.0) < 1e-4


def test_25d_astar_routes_over_low_barrier_while_flat_2d_is_blocked() -> None:
    # 2.5D grid: barrier is stored as low height (0.55 m), free airspace above.
    grid_25d = OccupancyGrid(
        OccupancyGridConfig(x_bounds=(-2.0, 2.0), y_bounds=(-2.0, 2.0), resolution_m=0.10)
    )
    grid_25d.log_odds[:, :] = -2.0
    bx, _ = grid_25d.world_to_cell(0.0, 0.0)
    grid_25d.max_height_m[:, bx] = 0.55

    path_25d = grid_25d.plan_path_astar((-1.0, 0.0), (1.0, 0.0), robot_radius_m=0.25)
    assert path_25d is not None and len(path_25d) >= 2
    assert path_25d[0][0] < 0.0 and path_25d[-1][0] > 0.0

    # Flat 2D grid: the exact same barrier blocks the full column (occupied).
    grid_2d = OccupancyGrid(
        OccupancyGridConfig(
            x_bounds=(-2.0, 2.0),
            y_bounds=(-2.0, 2.0),
            resolution_m=0.10,
            enable_25d=False,
        )
    )
    grid_2d.log_odds[:, :] = -2.0
    grid_2d.log_odds[:, bx] = 3.0
    assert grid_2d.plan_path_astar((-1.0, 0.0), (1.0, 0.0), robot_radius_m=0.25) is None


def test_loop_closure_rebuilds_25d_elevation_map() -> None:
    class _DummyKF:
        def __init__(
            self,
            pose: Pose2D,
            scan_xy: np.ndarray,
            scan_hit: np.ndarray,
            elev_xyz: np.ndarray,
        ) -> None:
            self.pose = pose
            self.scan_body_xy = scan_xy
            self.scan_is_hit = scan_hit
            self.elev_body_xyz = elev_xyz

    grid = OccupancyGrid(
        OccupancyGridConfig(x_bounds=(-2.0, 2.0), y_bounds=(-2.0, 2.0), resolution_m=0.05)
    )
    # One low table point 1.0 m ahead of the drone at height 0.72 m.
    elev = np.array([[1.0, 0.0, 0.72]], dtype=np.float32)
    scan_xy = np.array([[1.8, 0.0]], dtype=np.float32)
    scan_hit = np.array([True], dtype=bool)
    kf = _DummyKF(Pose2D(0.0, 0.0, 0.0), scan_xy, scan_hit, elev)

    grid.rebuild_from_keyframes([kf])
    ix, iy = grid.world_to_cell(1.0, 0.0)
    assert abs(float(grid.max_height_m[iy, ix]) - 0.72) < 1e-3
    assert bool(grid.low_obstacles_mask()[iy, ix])

    # Move keyframe by +0.5 m along X (simulating loop closure snap-back).
    kf.pose = Pose2D(0.5, 0.0, 0.0)
    grid.rebuild_from_keyframes([kf])
    assert math.isnan(float(grid.max_height_m[iy, ix]))
    ix2, iy2 = grid.world_to_cell(1.5, 0.0)
    assert abs(float(grid.max_height_m[iy2, ix2]) - 0.72) < 1e-3


def test_furniture_preset_25d_flies_over_and_climbs_cleanly() -> None:
    # Pin Milestone 5's discrete path so it crosses directly over the 0.88 m desk
    # (smooth pursuit curves cleanly around it while maintaining 0 collisions).
    res_25d = run_explore_demo(
        gui=False,
        layout="furniture",
        duration_sec=40.0,
        enable_25d=True,
        enable_rth=True,
        trajectory_mode="discrete",
    )
    assert res_25d.collisions == 0
    assert res_25d.coverage_ratio >= 0.85
    assert res_25d.max_flight_z_m >= 1.12
    assert res_25d.low_obstacle_cells >= 20

    res_2d = run_explore_demo(
        gui=False,
        layout="furniture",
        duration_sec=25.0,
        enable_25d=False,
        enable_rth=False,
    )
    assert res_2d.collisions == 0
    assert res_2d.coverage_ratio < 0.65


def test_return_to_home_docking_on_default_room_slam() -> None:
    res = run_explore_demo(
        gui=False,
        layout="default",
        duration_sec=50.0,
        pose_source="slam",
        enable_25d=True,
        enable_rth=True,
    )
    assert res.collisions == 0
    assert res.completed is True
    assert res.returned_home is True
    assert res.home_error_m is not None and res.home_error_m < 0.35


def test_apartment_multi_room_exploration_and_rth_headless() -> None:
    res = run_explore_demo(
        gui=False,
        layout="apartment",
        duration_sec=110.0,
        pose_source="slam",
        enable_25d=True,
        enable_rth=True,
    )
    assert res.collisions == 0
    assert res.coverage_ratio >= 0.80
    assert res.low_obstacle_cells >= 20
    assert res.returned_home is True
    assert res.home_error_m is not None and res.home_error_m < 0.45
