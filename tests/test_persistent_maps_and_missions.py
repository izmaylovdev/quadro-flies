"""Headless tests for Milestone 7: persistent maps, relocalization & missions."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from quadro_flies.envs.room_aviary import ArucoMarkerSpec, RoomAviary, RoomConfig
from quadro_flies.mapping.map_bundle import (
    NamedWaypoint,
    SavedKeyframe,
    SlamMapBundle,
)
from quadro_flies.mapping.occupancy_grid import (
    OccupancyGrid,
    OccupancyGridConfig,
    yaw_from_quaternion,
)
from quadro_flies.mapping.pose_graph import Pose2D, wrap_angle
from quadro_flies.mapping.relocalizer import VisualRelocalizer
from quadro_flies.mapping.voxel_grid import VoxelGrid, VoxelGridConfig
from quadro_flies.sensors.pov_camera import CameraConfig, DronePOVCamera
from quadro_flies.sim.explore_demo import make_room_config, run_explore_demo
from quadro_flies.sim.mission_demo import (
    DEFAULT_KIDNAPPED_SPAWNS,
    DEFAULT_SEARCH_MARKERS,
    run_mission_demo,
)
from quadro_flies.sim.pov_demo import INNER_PID_FREQ, PID_SUBSTEPS, VISION_FREQ, step_pid_substeps
from quadro_flies.vision.aruco_detector import ArucoTargetDetector


@pytest.fixture(scope="module")
def default_map_bundle_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Explore 'default' once and reuse its saved SLAM map bundle across tests."""
    out_dir = tmp_path_factory.mktemp("m7_default_bundle")
    res = run_explore_demo(
        gui=False,
        layout="default",
        duration_sec=36.0,
        pose_source="slam",
        enable_rth=False,
        save_bundle_dir=out_dir,
    )
    assert res.bundle_dir is not None
    assert (res.bundle_dir / "manifest.json").exists()
    assert res.slam_keyframes >= 10
    return res.bundle_dir


def test_map_bundle_roundtrip_25d_and_3d(tmp_path: Path) -> None:
    grid_cfg = OccupancyGridConfig(x_bounds=(-2.0, 2.0), y_bounds=(-2.0, 2.0), resolution_m=0.10)
    grid = OccupancyGrid(config=grid_cfg)
    grid.log_odds[5, 8] = 2.5
    grid.max_height_m[5, 8] = 0.72
    grid.height_hits[5, 8] = 4

    vox_cfg = VoxelGridConfig(
        x_bounds=(-2.0, 2.0),
        y_bounds=(-2.0, 2.0),
        z_bounds=(0.0, 2.0),
        resolution_m=0.20,
    )
    vg = VoxelGrid(config=vox_cfg)
    vg.log_odds[2, 3, 4] = 3.1
    vg.color_sum[2, 3, 4] = np.array([120.0, 180.0, 240.0], dtype=np.float32)
    vg.color_count[2, 3, 4] = 2

    rng = np.random.default_rng(7)
    kfs = [
        SavedKeyframe(
            kf_id=0,
            pose=Pose2D(0.1, -0.2, 0.5),
            z_m=1.0,
            orb_kp_xy=rng.uniform(0, 200, (12, 2)).astype(np.float32),
            orb_desc=rng.integers(0, 256, (12, 32), dtype=np.uint8),
            orb_pts3d_cam=rng.uniform(-1, 2, (12, 3)).astype(np.float64),
            orb_valid_3d=np.ones((12,), dtype=bool),
        ),
        SavedKeyframe(
            kf_id=1,
            pose=Pose2D(0.6, 0.3, -0.7),
            z_m=1.1,
            orb_kp_xy=np.zeros((0, 2), dtype=np.float32),
            orb_desc=None,
            orb_pts3d_cam=np.zeros((0, 3), dtype=np.float64),
            orb_valid_3d=np.zeros((0,), dtype=bool),
        ),
    ]
    wps = {
        "home": NamedWaypoint("home", (-1.0, 0.0, 1.0)),
        "study": NamedWaypoint("study", (1.0, 1.0, 1.0), 45.0),
    }

    bundle = SlamMapBundle(
        layout="default",
        home_xyz=(-1.0, 0.0, 1.0),
        room_x_bounds=(-2.0, 2.0),
        room_y_bounds=(-2.0, 2.0),
        room_z_bounds=(0.0, 2.0),
        grid=grid,
        voxel_grid=vg,
        keyframes=kfs,
        named_waypoints=wps,
    )
    bundle_dir = tmp_path / "bundle_rt"
    bundle.save(bundle_dir)

    assert (bundle_dir / "manifest.json").exists()
    assert (bundle_dir / "grid_25d.npz").exists()
    assert (bundle_dir / "voxel_3d.npz").exists()
    assert (bundle_dir / "keyframes.npz").exists()
    assert (bundle_dir / "map_preview.png").exists()

    loaded = SlamMapBundle.load(bundle_dir)
    assert loaded.layout == "default"
    assert loaded.home_xyz == (-1.0, 0.0, 1.0)
    assert np.allclose(loaded.grid.log_odds, grid.log_odds)
    assert np.allclose(loaded.grid.max_height_m, grid.max_height_m, equal_nan=True)
    assert np.array_equal(loaded.grid.height_hits, grid.height_hits)
    assert loaded.voxel_grid is not None
    assert np.allclose(loaded.voxel_grid.log_odds, vg.log_odds)
    assert np.allclose(loaded.voxel_grid.color_sum, vg.color_sum)
    assert np.array_equal(loaded.voxel_grid.color_count, vg.color_count)
    assert len(loaded.keyframes) == 2
    assert np.array_equal(loaded.keyframes[0].orb_desc, kfs[0].orb_desc)
    assert np.allclose(loaded.keyframes[0].orb_pts3d_cam, kfs[0].orb_pts3d_cam)
    assert loaded.keyframes[1].orb_desc is None
    assert set(loaded.named_waypoints.keys()) == {"home", "study"}
    assert loaded.named_waypoints["study"].yaw_deg == 45.0


def test_aruco_marker_pybullet_detection_and_3d_localization() -> None:
    target_pos = (0.20, 0.0, 1.0)
    for start_xyz, start_yaw in [((-1.0, 0.0, 1.0), 0.0), ((1.4, 0.0, 1.0), math.pi)]:
        cfg = RoomConfig(
            start_xyz=start_xyz,
            start_yaw_rad=start_yaw,
            obstacles=(),
            aruco_markers=(ArucoMarkerSpec(marker_id=7, position=target_pos, yaw_deg=0.0),),
        )
        env = RoomAviary(gui=False, config=cfg)
        cam = DronePOVCamera(CameraConfig(width=240, height=180))
        det = ArucoTargetDetector()
        try:
            env.reset(seed=0)
            st = env._getDroneStateVector(0)
            fr = cam.capture(env.CLIENT, st[0:3], st[3:7], 0.0, use_hardware_opengl=False)
            results = det.detect(
                rgb=fr.rgb,
                depth_m=fr.depth_m,
                intrinsics=fr.intrinsics,
                camera_pos=fr.camera_pos,
                camera_quat=fr.camera_quat,
            )
            assert len(results) == 1
            hit = results[0]
            assert hit.marker_id == 7
            err_3d = math.sqrt(sum((a - b) ** 2 for a, b in zip(hit.world_xyz, target_pos)))
            assert err_3d < 0.15
        finally:
            env.close()


def test_kidnapped_robot_visual_relocalization(default_map_bundle_dir: Path) -> None:
    bundle = SlamMapBundle.load(default_map_bundle_dir)
    reloc = VisualRelocalizer(bundle=bundle)
    spawn_xyz, spawn_yaw_deg = DEFAULT_KIDNAPPED_SPAWNS["default"]
    base_cfg = make_room_config("default", episode_len_sec=40.0)
    cfg = RoomConfig(
        x_bounds=base_cfg.x_bounds,
        y_bounds=base_cfg.y_bounds,
        z_bounds=base_cfg.z_bounds,
        start_xyz=spawn_xyz,
        start_yaw_rad=math.radians(spawn_yaw_deg),
        terminate_on_goal=False,
        episode_len_sec=40.0,
        include_walls=True,
        enable_textures=True,
        show_home_pad=True,
        obstacles=base_cfg.obstacles,
    )
    env = RoomAviary(gui=False, ctrl_freq=INNER_PID_FREQ, config=cfg)
    cam = DronePOVCamera(CameraConfig(width=240, height=180))
    vision_dt = 1.0 / float(VISION_FREQ)
    locked_pos_err = None
    locked_yaw_err = None
    try:
        env.reset(seed=42)
        st = env._getDroneStateVector(0)
        prev_yaw = yaw_from_quaternion(st[3:7])
        target_yaw = prev_yaw
        for step in range(int(VISION_FREQ * 12)):
            st = env._getDroneStateVector(0)
            gt_pos = st[0:3]
            gt_quat = st[3:7]
            gt_yaw = yaw_from_quaternion(gt_quat)
            dyaw = 0.0 if step == 0 else wrap_angle(gt_yaw - prev_yaw)
            prev_yaw = gt_yaw
            fr = cam.capture(
                env.CLIENT, gt_pos, gt_quat, step * vision_dt, use_hardware_opengl=False
            )
            res = reloc.update_kidnapped(
                rgb=fr.rgb,
                depth_m=fr.depth_m,
                intrinsics=fr.intrinsics,
                baro_z=float(gt_pos[2]),
                imu_delta_yaw=dyaw,
                timestamp_sec=step * vision_dt,
                run_matching=(step % 2 == 0),
            )
            if res.localized and res.pose is not None:
                locked_pos_err = math.hypot(
                    res.pose.x - float(gt_pos[0]), res.pose.y - float(gt_pos[1])
                )
                locked_yaw_err = math.degrees(abs(wrap_angle(res.pose.yaw - gt_yaw)))
                break
            target_yaw = wrap_angle(target_yaw + 1.05 * vision_dt)
            env.set_target_yaw(target_yaw)
            step_pid_substeps(env, np.zeros((1, 4), dtype=np.float32), PID_SUBSTEPS)
    finally:
        env.close()

    assert reloc.localized
    assert locked_pos_err is not None and locked_pos_err < 0.35
    assert locked_yaw_err is not None and locked_yaw_err < 15.0


def test_patrol_mission_kidnapped_with_rth(
    default_map_bundle_dir: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "patrol_out"
    res = run_mission_demo(
        map_bundle_dir=default_map_bundle_dir,
        mission_type="patrol",
        gui=False,
        duration_sec=80.0,
        kidnapped=True,
        waypoint_names=("center", "northeast"),
        output_dir=out_dir,
    )
    assert res.relocalized
    assert len(res.waypoints_visited) >= 2
    assert len(res.photos_saved) >= 2
    assert res.collisions == 0
    assert res.returned_home
    assert res.home_error_m < 0.40
    assert res.report_json_path is not None and res.report_json_path.exists()
    assert res.mission_map_png_path is not None and res.mission_map_png_path.exists()


def test_search_and_find_aruco_mission(
    default_map_bundle_dir: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "search_out"
    _, marker_gt_xyz, _ = DEFAULT_SEARCH_MARKERS["default"]
    res = run_mission_demo(
        map_bundle_dir=default_map_bundle_dir,
        mission_type="search",
        gui=False,
        duration_sec=80.0,
        kidnapped=True,
        target_ids=(7,),
        output_dir=out_dir,
    )
    assert res.relocalized
    assert 7 in res.found_targets
    est_xyz = res.found_targets[7].world_xyz
    err_3d = math.sqrt(sum((a - b) ** 2 for a, b in zip(est_xyz, marker_gt_xyz)))
    assert err_3d < 0.35
    assert res.collisions == 0
    assert res.returned_home
    assert res.report_json_path is not None and res.report_json_path.exists()
    report = json.loads(res.report_json_path.read_text(encoding="utf-8"))
    assert "7" in report["found_targets"]
    assert res.mission_map_png_path is not None and res.mission_map_png_path.exists()
