"""Tests for COLMAP parsing, Umeyama Sim(3) alignment, unique textures, and pycolmap SfM."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pybullet as p
import pytest

from quadro_flies.envs.textures import (
    generate_unique_obstacle_texture,
    generate_unique_wall_texture,
)
from quadro_flies.mapping import (
    ColmapExportConfig,
    ColmapExporter,
    ColmapImagePose,
    ColmapVerifyConfig,
    align_poses_sim3,
    evaluate_poses_against_gt,
    load_colmap_cameras_txt,
    load_colmap_images_txt,
    render_trajectory_comparison,
    rotation_matrix_to_wxyz,
    run_colmap_verification,
    umeyama_sim3,
)
from quadro_flies.sensors.pov_camera import CameraFrame
from quadro_flies.sim.explore_demo import run_explore_demo


def test_umeyama_sim3_recovers_scale_rotation_translation() -> None:
    rng = np.random.default_rng(7)
    dst = rng.uniform(-2.0, 2.0, size=(25, 3))

    # Known transform: dst = s * R @ src + t
    true_scale = 2.7
    angle = math.radians(37.0)
    true_rot = np.array(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    true_t = np.array([0.85, -1.25, 0.40], dtype=np.float64)

    # Invert to synthesize src points with tiny measurement noise.
    src = ((dst - true_t) / true_scale) @ true_rot
    src += rng.normal(0.0, 1e-4, size=src.shape)

    sim3 = umeyama_sim3(src, dst, estimate_scale=True)
    assert abs(sim3.scale - true_scale) < 1e-2
    assert abs(float(np.linalg.det(sim3.rotation)) - 1.0) < 1e-6
    assert np.allclose(sim3.rotation, true_rot, atol=1e-2)
    assert np.allclose(sim3.translation, true_t, atol=1e-2)

    aligned = sim3.scale * (src @ sim3.rotation.T) + sim3.translation
    rmse = float(np.sqrt(np.mean(np.sum((aligned - dst) ** 2, axis=1))))
    assert rmse < 1e-2


def test_align_poses_sim3_resolves_collinear_roll_ambiguity() -> None:
    # Perfectly collinear 1D flight along X: position-only Umeyama cannot resolve roll around X.
    true_scale = 0.25
    # Arbitrary 3D rotation around all axes.
    rx, ry, rz = math.radians(18.0), math.radians(-12.0), math.radians(42.0)
    rot_x = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    rot_y = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    rot_z = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    true_rot = rot_z @ rot_y @ rot_x
    true_t = np.array([0.5, -0.7, 1.1], dtype=np.float64)

    gt_poses: dict[str, ColmapImagePose] = {}
    est_poses: dict[str, ColmapImagePose] = {}
    for i in range(6):
        name = f"frame_{i:06d}.png"
        c_gt = np.array([-1.0 + 0.4 * i, 0.0, 1.0], dtype=np.float64)
        r_wc_gt = np.eye(3, dtype=np.float64)
        r_cw_gt = r_wc_gt.T
        gt_poses[name] = ColmapImagePose(
            i + 1, name, rotation_matrix_to_wxyz(r_cw_gt), -r_cw_gt @ c_gt, r_cw_gt, c_gt
        )

        # Invert: c_gt = s * R @ c_est + t, R_wc_gt = R @ R_wc_est
        c_est = ((c_gt - true_t) / true_scale) @ true_rot
        r_wc_est = true_rot.T @ r_wc_gt
        r_cw_est = r_wc_est.T
        est_poses[name] = ColmapImagePose(
            i + 1, name, rotation_matrix_to_wxyz(r_cw_est), -r_cw_est @ c_est, r_cw_est, c_est
        )

    sim3 = align_poses_sim3(est_poses, gt_poses, sorted(gt_poses))
    assert abs(sim3.scale - true_scale) < 1e-6
    assert np.allclose(sim3.rotation, true_rot, atol=1e-6)
    assert np.allclose(sim3.translation, true_t, atol=1e-6)


def test_colmap_txt_parsers_and_pose_metrics(tmp_path: Path) -> None:
    out_dir = tmp_path / "ds"
    exporter = ColmapExporter(
        out_dir,
        config=ColmapExportConfig(min_translation_m=0.1, min_rotation_deg=5.0),
    )
    k = np.array([[150.0, 0.0, 120.0], [0.0, 150.0, 90.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rgb = np.full((180, 240, 3), 128, dtype=np.uint8)
    depth = np.full((180, 240), 2.0, dtype=np.float32)

    positions = [
        np.array([-1.0, 0.0, 1.0]),
        np.array([-0.5, 0.2, 1.0]),
        np.array([0.0, 0.5, 1.0]),
        np.array([0.6, 0.1, 1.0]),
    ]
    yaws = [0.0, 0.2, 0.4, 0.6]
    for idx, (pos, yaw) in enumerate(zip(positions, yaws, strict=True)):
        quat = np.array(p.getQuaternionFromEuler([0.0, 0.0, yaw]), dtype=np.float64)
        frame = CameraFrame(rgb, depth, idx * 0.1, pos, quat, k)
        assert exporter.maybe_add_frame(frame) is True

    summary = exporter.finalize()
    cameras = load_colmap_cameras_txt(summary.cameras_txt)
    assert len(cameras) == 1
    cam = cameras[1]
    assert cam.model == "PINHOLE"
    assert (cam.width, cam.height) == (240, 180)
    assert np.allclose(cam.params, (150.0, 150.0, 120.0, 90.0))

    poses = load_colmap_images_txt(summary.images_txt)
    assert len(poses) == 4
    metrics, _ = evaluate_poses_against_gt(poses, poses, align_sim3=True)
    assert metrics.registration_ratio == 1.0
    assert abs(metrics.sim3_scale - 1.0) < 1e-6
    assert metrics.ate_rmse_m < 1e-6
    assert metrics.rot_max_deg < 1e-5

    plot = render_trajectory_comparison(metrics, size_px=360)
    assert plot.ndim == 3 and plot.shape[2] == 3 and plot.shape[1] == 360


def test_unique_wall_and_obstacle_textures_are_distinct() -> None:
    walls = [generate_unique_wall_texture(size=256, seed=i) for i in range(4)]
    for i in range(4):
        assert walls[i].shape == (256, 256, 3)
        assert walls[i].dtype == np.uint8
        assert float(walls[i].std()) > 25.0
        for j in range(i + 1, 4):
            mean_abs_diff = float(
                np.mean(np.abs(walls[i].astype(np.float32) - walls[j].astype(np.float32)))
            )
            assert mean_abs_diff > 15.0

    obs = [generate_unique_obstacle_texture(size=128, seed=i) for i in range(3)]
    for i in range(3):
        assert float(obs[i].std()) > 25.0
        for j in range(i + 1, 3):
            diff = float(np.mean(np.abs(obs[i].astype(np.float32) - obs[j].astype(np.float32))))
            assert diff > 15.0


def test_pycolmap_end_to_end_triangulate_and_sfm(tmp_path: Path) -> None:
    pytest.importorskip("pycolmap")
    dataset_dir = tmp_path / "colmap_m3"
    # Pin Milestone 3's discrete path for deterministic multi-view parallax
    # across the initial 360 deg scan frames.
    exp = run_explore_demo(
        gui=False,
        layout="default",
        duration_sec=30.0,
        width=320,
        height=240,
        export_colmap_dir=dataset_dir,
        pose_source="gt",
        enable_rth=False,
        trajectory_mode="discrete",
    )
    assert exp.collisions == 0
    assert exp.keyframes_exported >= 20

    res = run_colmap_verification(
        dataset_dir=dataset_dir,
        config=ColmapVerifyConfig(mode="both"),
    )
    assert res.report_json.is_file()
    assert res.triangulate is not None
    assert res.triangulate.num_points3d >= 200
    assert res.triangulate.mean_reprojection_error_px < 2.0
    assert res.triangulate.ply_path.is_file()

    assert res.sfm is not None
    assert res.sfm.pose_metrics is not None
    pm = res.sfm.pose_metrics
    assert pm.registration_ratio >= 0.70
    assert res.sfm.num_points3d >= 200
    assert res.sfm.mean_reprojection_error_px < 2.0
    assert pm.ate_rmse_m < 0.15
    assert pm.rot_median_deg < 3.0
    assert res.sfm.ply_path.is_file()
    assert res.comparison_png is not None and res.comparison_png.is_file()
