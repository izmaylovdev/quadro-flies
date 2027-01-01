"""Headless tests for 2D occupancy mapping, COLMAP export, and frontier exploration."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pybullet as p

from quadro_flies.envs.room_aviary import RoomAviary, RoomConfig
from quadro_flies.mapping import (
    ColmapExportConfig,
    ColmapExporter,
    OccupancyGrid,
    OccupancyGridConfig,
    backproject_depth_to_world,
    world_to_colmap_pose,
    wxyz_to_rotation_matrix,
)
from quadro_flies.sensors.pov_camera import CameraConfig, CameraFrame, DronePOVCamera
from quadro_flies.sim.explore_demo import run_explore_demo
from quadro_flies.sim.pov_demo import parse_manual_inputs


def test_geometry_colmap_pose_and_projection_roundtrip() -> None:
    env = RoomAviary(
        gui=False,
        config=RoomConfig(start_xyz=(-1.2, 0.0, 1.0), terminate_on_goal=False),
    )
    cam = DronePOVCamera(CameraConfig(width=160, height=120, stabilize_horizon=True))
    try:
        env.reset(seed=42)
        state = env._getDroneStateVector(0)
        pos = state[0:3]
        quat = np.array(p.getQuaternionFromEuler([0.0, 0.0, 0.35]), dtype=np.float64)
        frame = cam.capture(env.CLIENT, pos, quat, timestamp_sec=0.0)

        q_wxyz, t_cw = world_to_colmap_pose(frame.camera_pos, frame.camera_quat)
        assert abs(float(np.linalg.norm(q_wxyz)) - 1.0) < 1e-9
        assert q_wxyz[0] >= 0.0

        r_cw = wxyz_to_rotation_matrix(q_wxyz)
        recovered_cam_center = -r_cw.T @ t_cw
        assert np.allclose(recovered_cam_center, frame.camera_pos, atol=1e-6)

        pts_w, depths, vs, us = backproject_depth_to_world(
            depth_m=frame.depth_m,
            intrinsics=frame.intrinsics,
            camera_pos=frame.camera_pos,
            camera_quat=frame.camera_quat,
            row_stride=12,
            col_stride=16,
        )
        # Re-project every sampled 3D world point using K @ (R_cw @ P_w + t_cw).
        k = frame.intrinsics
        for r_i, v in enumerate(vs):
            for c_i, u in enumerate(us):
                z = float(depths[r_i, c_i])
                if z <= 0.1 or z >= 9.0:
                    continue
                p_c = r_cw @ pts_w[r_i, c_i] + t_cw
                assert abs(float(p_c[2]) - z) < 1e-4
                u_proj = k[0, 0] * (p_c[0] / p_c[2]) + k[0, 2]
                v_proj = k[1, 1] * (p_c[1] / p_c[2]) + k[1, 2]
                assert abs(float(u_proj) - (float(u) + 0.5)) < 1e-3
                assert abs(float(v_proj) - (float(v) + 0.5)) < 1e-3
    finally:
        env.close()


def test_occupancy_grid_maps_walls_and_ignores_floor() -> None:
    env = RoomAviary(
        gui=False,
        config=RoomConfig(start_xyz=(-1.2, 0.0, 1.0), terminate_on_goal=False),
    )
    cam = DronePOVCamera(CameraConfig(width=160, height=120, stabilize_horizon=True))
    grid = OccupancyGrid(
        OccupancyGridConfig(
            x_bounds=(-2.7, 2.7),
            y_bounds=(-2.7, 2.7),
            resolution_m=0.05,
        )
    )
    try:
        env.reset(seed=42)
        drone_pos = np.array([-1.2, 0.0, 1.0], dtype=np.float64)
        for yaw in np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False):
            quat = np.array(p.getQuaternionFromEuler([0.0, 0.0, float(yaw)]), dtype=np.float64)
            frame = cam.capture(env.CLIENT, drone_pos, quat, timestamp_sec=0.0)
            for _ in range(3):
                grid.update(frame)

        cls = grid.classification()
        # Drone's immediate neighborhood must be free (no floor false-positives).
        cx, cy = grid.world_to_cell(-1.2, 0.0)
        assert cls[cy, cx] == 0
        patch = cls[cy - 4 : cy + 5, cx - 4 : cx + 5]
        assert not np.any(patch == 1)

        # The -X perimeter wall (x ~ -2.5) should have occupied cells nearby.
        wx0, wy0 = grid.world_to_cell(-2.65, -0.8)
        wx1, wy1 = grid.world_to_cell(-2.35, 0.8)
        wall_slice = cls[wy0 : wy1 + 1, wx0 : wx1 + 1]
        assert int(np.sum(wall_slice == 1)) >= 4

        cov = grid.coverage_ratio(env.config.x_bounds, env.config.y_bounds)
        assert cov >= 0.45
    finally:
        env.close()


def test_frontiers_inflation_and_astar_routes_around_wall() -> None:
    grid = OccupancyGrid(
        OccupancyGridConfig(
            x_bounds=(-2.0, 2.0),
            y_bounds=(-2.0, 2.0),
            resolution_m=0.10,
        )
    )
    # Mark left and bottom regions as known free, keep upper-right unknown.
    ix_free_max, iy_free_max = grid.world_to_cell(1.5, 1.5)
    grid.log_odds[:iy_free_max, :ix_free_max] = -2.0
    # Leave a corner unknown so frontiers exist.
    ux0, uy0 = grid.world_to_cell(0.6, 0.6)
    grid.log_odds[uy0:, ux0:] = 0.0

    # Place a vertical dividing wall across x = 0.0 from y = -1.8 to y = 0.4 (gap at top).
    wall_ix, _ = grid.world_to_cell(0.0, 0.0)
    _, wall_y0 = grid.world_to_cell(0.0, -1.8)
    _, wall_y1 = grid.world_to_cell(0.0, 0.4)
    grid.log_odds[wall_y0 : wall_y1 + 1, wall_ix] = 3.0

    robot_radius = 0.25
    inflated = grid.inflated_obstacles(robot_radius_m=robot_radius)
    # A cell 0.15 m to the right of the wall must be inside the inflated halo.
    adj_ix, adj_iy = grid.world_to_cell(0.15, -0.5)
    assert bool(inflated[adj_iy, adj_ix])

    frontiers = grid.find_frontiers(robot_radius_m=robot_radius, min_cluster_cells=3)
    assert len(frontiers) >= 1

    path = grid.plan_path_astar(
        start_world=(-1.0, -0.8),
        goal_world=(1.0, -0.8),
        robot_radius_m=robot_radius,
    )
    assert path is not None and len(path) >= 2
    # Verify path routes above the wall (y > 0.4) and avoids inflated cells.
    assert max(pt[1] for pt in path) > 0.45
    for wx, wy in path:
        px, py = grid.world_to_cell(wx, wy)
        assert not bool(inflated[py, px])


def test_colmap_exporter_format_and_keyframe_filtering(tmp_path: Path) -> None:
    out_dir = tmp_path / "colmap"
    exporter = ColmapExporter(
        output_dir=out_dir,
        config=ColmapExportConfig(min_translation_m=0.20, min_rotation_deg=12.0),
    )

    k = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rgb = np.full((120, 160, 3), 120, dtype=np.uint8)
    depth = np.full((120, 160), 2.0, dtype=np.float32)

    q0 = np.array(p.getQuaternionFromEuler([0.0, 0.0, 0.0]), dtype=np.float64)
    q_rot = np.array(p.getQuaternionFromEuler([0.0, 0.0, math.radians(20.0)]), dtype=np.float64)

    f1 = CameraFrame(rgb, depth, 0.0, np.array([0.0, 0.0, 1.0]), q0, k)
    f_dup = CameraFrame(rgb, depth, 0.1, np.array([0.05, 0.0, 1.0]), q0, k)
    f_moved = CameraFrame(rgb, depth, 0.2, np.array([0.35, 0.0, 1.0]), q0, k)
    f_rotated = CameraFrame(rgb, depth, 0.3, np.array([0.35, 0.0, 1.0]), q_rot, k)

    assert exporter.maybe_add_frame(f1) is True
    assert exporter.maybe_add_frame(f_dup) is False
    assert exporter.maybe_add_frame(f_moved) is True
    assert exporter.maybe_add_frame(f_rotated) is True

    summary = exporter.finalize()
    assert summary.num_keyframes == 3
    assert summary.num_points3d > 0
    assert len(list((out_dir / "images").glob("*.png"))) == 3

    cam_data = [
        line
        for line in summary.cameras_txt.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    assert len(cam_data) == 1
    assert cam_data[0].startswith("1 PINHOLE 160 120 ")

    img_lines = [
        line
        for line in summary.images_txt.read_text(encoding="utf-8").splitlines()
        if not line.startswith("#")
    ]
    # 2 lines per image (pose line + blank POINTS2D line).
    assert len(img_lines) == 6
    assert img_lines[0].endswith(" 1 frame_000001.png")
    assert img_lines[1] == ""

    assert summary.points3d_txt.exists()
    assert summary.ply_path.exists()
    assert "format ascii 1.0" in summary.ply_path.read_text(encoding="utf-8")


def test_manual_spin_keys_and_backward_s_key() -> None:
    inp_s = parse_manual_inputs({}, ord("s"))
    assert inp_s.body_dir == (-1.0, 0.0, 0.0)
    assert inp_s.from_cv_pulse is True

    for ch in ("h", "z"):
        inp_l = parse_manual_inputs({}, ord(ch))
        assert inp_l.yaw_dir == 1.0
        assert inp_l.from_cv_yaw_pulse is True
        inp_pb_l = parse_manual_inputs({ord(ch): p.KEY_IS_DOWN}, -1)
        assert inp_pb_l.yaw_dir == 1.0
        assert inp_pb_l.from_pb_yaw_hold is True

    for ch in ("k", "c"):
        inp_r = parse_manual_inputs({}, ord(ch))
        assert inp_r.yaw_dir == -1.0
        assert inp_r.from_cv_yaw_pulse is True
        inp_pb_r = parse_manual_inputs({ord(ch): p.KEY_IS_DOWN}, -1)
        assert inp_pb_r.yaw_dir == -1.0
        assert inp_pb_r.from_pb_yaw_hold is True


def test_explore_demo_headless_default_room(tmp_path: Path) -> None:
    colmap_dir = tmp_path / "colmap_default"
    map_prefix = tmp_path / "slam_default"
    result = run_explore_demo(
        gui=False,
        layout="default",
        duration_sec=35.0,
        save_map_prefix=map_prefix,
        export_colmap_dir=colmap_dir,
    )
    assert result.collisions == 0
    assert result.coverage_ratio >= 0.92
    assert result.keyframes_exported >= 20
    assert result.map_png_path is not None and result.map_png_path.exists()
    assert result.map_npz_path is not None and result.map_npz_path.exists()
    assert (colmap_dir / "sparse" / "0" / "cameras.txt").exists()
    assert (colmap_dir / "sparse" / "0" / "images.txt").exists()
    assert (colmap_dir / "sparse" / "0" / "points3D.txt").exists()
    assert (colmap_dir / "sparse_cloud.ply").exists()


def test_explore_demo_headless_cluttered_room() -> None:
    result = run_explore_demo(
        gui=False,
        layout="cluttered",
        duration_sec=30.0,
    )
    assert result.collisions == 0
    assert result.coverage_ratio >= 0.70
