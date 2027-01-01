"""Headless tests for Milestone 6: True 3D Voxel Map & 3D Flight Planning."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from quadro_flies.mapping import Pose2D, VoxelGrid, VoxelGridConfig
from quadro_flies.mapping.voxel_grid import _bresenham_3d
from quadro_flies.sim.explore_demo import run_explore_demo


def test_bresenham_3d_and_voxel_raycasting_carves_under_archway_and_through_window() -> None:
    line = _bresenham_3d(0, 0, 0, 5, 3, 4)
    assert line[0] == (0, 0, 0)
    assert line[-1] == (5, 3, 4)
    for (x0, y0, z0), (x1, y1, z1) in zip(line, line[1:], strict=False):
        assert max(abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)) == 1

    cfg = VoxelGridConfig(
        x_bounds=(-2.5, 2.5),
        y_bounds=(-2.0, 2.0),
        z_bounds=(0.0, 2.5),
        resolution_m=0.10,
    )
    vg = VoxelGrid(cfg)

    # Shoot a ray under an archway lintel (hit far wall at x=1.8, z=0.6)
    # and a ray hitting the lintel itself (hit at x=0.0, z=1.6).
    origin = np.array([-1.5, 0.0, 0.6], dtype=np.float64)
    endpoints = np.array(
        [
            [1.8, 0.0, 0.6],  # passes underneath archway
            [0.0, 0.0, 1.6],  # hits archway lintel
            [1.8, 0.9, 1.7],  # diagonal ray rising through elevated opening
        ],
        dtype=np.float64,
    )
    hits = np.array([True, True, True], dtype=bool)
    colors = np.array([[220, 180, 120], [180, 60, 60], [100, 170, 220]], dtype=np.uint8)
    for _ in range(2):
        vg._raycast_batch(origin, endpoints, hits, rgb=colors, weight=1.0)

    cls = vg.classification()
    # Air directly underneath the lintel at x=0.0, y=0.0, z=0.6 must be FREE (0).
    ix_u, iy_u, iz_u = vg.world_to_voxel(0.0, 0.0, 0.6)
    assert int(cls[iz_u, iy_u, ix_u]) == 0
    # Lintel voxel at x=0.0, y=0.0, z=1.6 must be OCCUPIED (1).
    ix_l, iy_l, iz_l = vg.world_to_voxel(0.0, 0.0, 1.6)
    assert int(cls[iz_l, iy_l, ix_l]) == 1
    # Midpoint along the rising window ray (t=0.5) must be FREE (0).
    mid = 0.5 * (origin + endpoints[2])
    ix_w, iy_w, iz_w = vg.world_to_voxel(float(mid[0]), float(mid[1]), float(mid[2]))
    assert int(cls[iz_w, iy_w, ix_w]) == 0


def test_3d_astar_ducks_under_archway_and_climbs_through_elevated_window() -> None:
    cfg = VoxelGridConfig(
        x_bounds=(-2.5, 2.5),
        y_bounds=(-2.5, 2.5),
        z_bounds=(0.0, 2.5),
        resolution_m=0.10,
        robot_radius_xy_m=0.22,
        robot_radius_z_m=0.18,
    )
    vg = VoxelGrid(cfg)
    vg.log_odds[:, :, :] = -2.0  # mark entire volume known free

    # Solid partition wall at x=0.0 (ix at x=0.0).
    wx, _, _ = vg.world_to_voxel(0.0, 0.0, 1.0)
    vg.log_odds[:, :, wx] = 3.0

    # Carve South Archway (y in [-1.5, -0.5], z in [0.0, 1.0]).
    _, ay0, _ = vg.world_to_voxel(0.0, -1.5, 0.0)
    _, ay1, az1 = vg.world_to_voxel(0.0, -0.5, 1.0)
    vg.log_odds[: az1 + 1, ay0 : ay1 + 1, wx] = -2.0

    path_arch = vg.plan_path_astar_3d((-1.2, -1.0, 1.2), (1.2, -1.0, 1.2))
    assert path_arch is not None and len(path_arch) >= 2
    assert min(p[2] for p in path_arch) <= 0.86

    # Re-seal archway and carve North Elevated Window (y in [0.5, 1.5], z in [1.1, 2.1]).
    vg.log_odds[:, :, wx] = 3.0
    _, wy0, wz0 = vg.world_to_voxel(0.0, 0.5, 1.1)
    _, wy1, wz1 = vg.world_to_voxel(0.0, 1.5, 2.1)
    vg.log_odds[wz0 : wz1 + 1, wy0 : wy1 + 1, wx] = -2.0
    vg._inflated_cache.clear()

    path_win = vg.plan_path_astar_3d((-1.2, 1.0, 0.9), (1.2, 1.0, 0.9))
    assert path_win is not None and len(path_win) >= 2
    assert max(p[2] for p in path_win) > 1.25


def test_3d_voxel_loop_closure_keyframe_rebuild_shifts_voxels() -> None:
    class _DummyKF3D:
        def __init__(self, pose: Pose2D, z_m: float, pts: np.ndarray, hit: np.ndarray) -> None:
            self.pose = pose
            self.z_m = z_m
            self.scan_3d_body_xyz = pts
            self.scan_3d_is_hit = hit
            self.scan_3d_rgb = np.full((len(pts), 3), 200, dtype=np.uint8)

    vg = VoxelGrid(
        VoxelGridConfig(
            x_bounds=(-2.0, 2.5),
            y_bounds=(-2.0, 2.0),
            z_bounds=(0.0, 2.5),
            resolution_m=0.10,
        )
    )
    pts = np.array([[1.05, 0.05, 0.45]], dtype=np.float32)
    hits = np.array([True], dtype=bool)
    kf = _DummyKF3D(Pose2D(0.0, 0.0, 0.0), 1.0, pts, hits)

    vg.rebuild_from_keyframes([kf])
    ix1, iy1, iz1 = vg.world_to_voxel(1.05, 0.05, 1.45)
    assert int(vg.classification()[iz1, iy1, ix1]) == 1

    # Simulate loop-closure pose correction shifting keyframe by +0.5 m along X.
    kf.pose = Pose2D(0.5, 0.0, 0.0)
    vg.rebuild_from_keyframes([kf])
    assert int(vg.classification()[iz1, iy1, ix1]) != 1
    ix2, iy2, iz2 = vg.world_to_voxel(1.55, 0.05, 1.45)
    assert int(vg.classification()[iz2, iy2, ix2]) == 1


def test_3d_voxel_export_ply_and_isometric_render(tmp_path: Path) -> None:
    vg = VoxelGrid(
        VoxelGridConfig(
            x_bounds=(-2.0, 2.0),
            y_bounds=(-2.0, 2.0),
            z_bounds=(0.0, 2.5),
            resolution_m=0.10,
        )
    )
    ix, iy, iz = vg.world_to_voxel(0.5, 0.5, 1.2)
    vg.log_odds[iz, iy, ix] = 3.0
    vg.color_sum[iz, iy, ix] = [210.0, 90.0, 45.0]
    vg.color_count[iz, iy, ix] = 1

    ply_path = vg.export_ply(tmp_path / "test_voxels.ply")
    assert ply_path.exists()
    lines = ply_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "ply"
    assert "element vertex 1" in lines
    assert lines[-1].endswith("210 90 45")

    iso = vg.render_isometric_3d(
        trail_world_3d=[(-1.0, -1.0, 1.0), (0.0, 0.0, 0.7), (1.0, 0.5, 1.5)],
        home_pos=(-1.0, -1.0, 0.05),
    )
    assert iso.shape == (540, 720, 3)
    assert iso.dtype == np.uint8

    # Docked floor-slice regression: floor voxels at iz == 0 must not paint crimson
    # across the top-down view when the drone is landed at z = 0.18 m.
    vg.log_odds[0, :, :] = 3.0
    vg.log_odds[1:4, :, :] = -2.0
    vg._inflated_cache.clear()
    slice_img = vg.render_slice_map(drone_pos=np.array([0.0, 0.0, 0.18]), size_px=480)
    top_h = 480 - max(110, int(round(480 * 0.27)))
    top_view = slice_img[:top_h, :, :]
    crimson_pixels = int(
        np.sum(
            (top_view[:, :, 0] == 178)
            & (top_view[:, :, 1] == 42)
            & (top_view[:, :, 2] == 42)
        )
    )
    assert crimson_pixels == 0


def test_multilevel_3d_slam_exploration_crosses_portals_and_rth_headless(
    tmp_path: Path,
) -> None:
    res = run_explore_demo(
        gui=False,
        layout="multilevel",
        duration_sec=115.0,
        pose_source="slam",
        enable_3d=True,
        enable_rth=True,
        save_map_prefix=tmp_path / "multilevel",
    )
    assert res.collisions == 0
    assert res.voxel_occupied_count > 100
    assert res.voxel_ply_path is not None and res.voxel_ply_path.exists()
    assert res.voxel_iso_png_path is not None and res.voxel_iso_png_path.exists()
    # Must show vertical 3D maneuvering (ducking under archway or climbing through window).
    assert (res.max_flight_z_m - res.min_flight_z_m) >= 0.45
    assert res.coverage_ratio >= 0.75
    assert res.returned_home is True
    assert res.home_error_m is not None and res.home_error_m < 0.45


def test_multilevel_25d_blocked_where_3d_succeeds() -> None:
    res = run_explore_demo(
        gui=False,
        layout="multilevel",
        duration_sec=35.0,
        pose_source="slam",
        enable_3d=False,
        enable_rth=False,
    )
    assert res.collisions == 0
    assert res.coverage_ratio < 0.65
