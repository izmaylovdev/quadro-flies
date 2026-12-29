"""Headless tests for textured RoomAviary, DronePOVCamera, and OpticalFlowDetector."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pybullet as p

from quadro_flies.envs.room_aviary import RoomAviary, RoomConfig
from quadro_flies.envs.textures import generate_wall_texture
from quadro_flies.sensors.pov_camera import CameraConfig, DronePOVCamera
from quadro_flies.sim.pov_demo import run_pov_flow_demo
from quadro_flies.vision.optical_flow import (
    MotionDirection,
    OpticalFlowConfig,
    OpticalFlowDetector,
    compute_rotational_flow,
)


def test_room_walls_textures_and_reset() -> None:
    cfg = RoomConfig(include_walls=True, enable_textures=True)
    env = RoomAviary(gui=False, config=cfg)
    try:
        assert len(env.obstacle_ids) == len(cfg.obstacles)
        assert len(env.wall_ids) == 4
        assert not env._has_collision()

        # Reset must cleanly respawn walls and obstacles with reloaded textures.
        env.reset(seed=7)
        assert len(env.obstacle_ids) == len(cfg.obstacles)
        assert len(env.wall_ids) == 4

        # Place drone against the +X wall and confirm wall collision is detected.
        drone_id = int(env.DRONE_IDS[0])
        x_max = cfg.x_bounds[1]
        p.resetBasePositionAndOrientation(
            drone_id,
            [x_max + 0.01, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            physicsClientId=env.CLIENT,
        )
        p.performCollisionDetection(physicsClientId=env.CLIENT)
        assert env._has_collision()
    finally:
        env.close()


def test_pov_camera_rgb_depth_and_intrinsics() -> None:
    cfg = RoomConfig(start_xyz=(-1.2, 0.0, 1.0), include_walls=True, enable_textures=True)
    env = RoomAviary(gui=False, config=cfg)
    try:
        env.reset(seed=0)
        cam_cfg = CameraConfig(width=160, height=120, fov_deg=70.0, near_m=0.05, far_m=10.0)
        camera = DronePOVCamera(cam_cfg)

        state = env._getDroneStateVector(0)
        frame = camera.capture(
            physics_client_id=env.CLIENT,
            drone_pos=state[0:3],
            drone_quat=state[3:7],
            timestamp_sec=0.0,
            use_hardware_opengl=False,
        )

        assert frame.rgb.shape == (120, 160, 3)
        assert frame.rgb.dtype == np.uint8
        assert float(frame.rgb.std()) > 10.0, "Expected textured scene variance in POV image."

        assert frame.depth_m.shape == (120, 160)
        assert frame.depth_m.dtype == np.float32
        assert np.all(np.isfinite(frame.depth_m))
        assert float(frame.depth_m.min()) >= cam_cfg.near_m - 1e-3
        assert float(frame.depth_m.max()) <= cam_cfg.far_m + 1e-2

        k = frame.intrinsics
        assert k.shape == (3, 3)
        assert np.isclose(k[0, 2], 80.0)
        assert np.isclose(k[1, 2], 60.0)
        assert k[0, 0] > 0.0 and np.isclose(k[0, 0], k[1, 1])
    finally:
        env.close()


def test_optical_flow_synthetic_all_directions() -> None:
    base_full = generate_wall_texture(size=256)
    h, w = 120, 160
    x0, y0 = 48, 68

    def crop_shift(dx_scene: float, dy_scene: float) -> np.ndarray:
        matrix = np.array([[1.0, 0.0, dx_scene], [0.0, 1.0, dy_scene]], dtype=np.float32)
        shifted = cv2.warpAffine(base_full, matrix, (256, 256))
        return shifted[y0 : y0 + h, x0 : x0 + w]

    def crop_zoom(scale: float) -> np.ndarray:
        center = (128.0, 128.0)
        matrix = cv2.getRotationMatrix2D(center, 0.0, scale)
        zoomed = cv2.warpAffine(base_full, matrix, (256, 256))
        return zoomed[y0 : y0 + h, x0 : x0 + w]

    cfg = OpticalFlowConfig(min_motion_px=0.10, forward_gain=1.50, ema_alpha=1.0)
    base_crop = base_full[y0 : y0 + h, x0 : x0 + w]

    cases = [
        (MotionDirection.STATIONARY, base_crop, base_crop),
        (MotionDirection.RIGHT, crop_shift(0, 0), crop_shift(-3.0, 0.0)),
        (MotionDirection.LEFT, crop_shift(0, 0), crop_shift(3.0, 0.0)),
        (MotionDirection.UP, crop_shift(0, 0), crop_shift(0.0, 3.0)),
        (MotionDirection.DOWN, crop_shift(0, 0), crop_shift(0.0, -3.0)),
        (MotionDirection.FORWARD, crop_zoom(1.0), crop_zoom(1.06)),
        (MotionDirection.BACKWARD, crop_zoom(1.06), crop_zoom(1.0)),
    ]

    for expected, prev_img, curr_img in cases:
        detector = OpticalFlowDetector(cfg)
        detector.update(prev_img)
        estimate = detector.update(curr_img)
        assert estimate.direction == expected, (
            f"Expected {expected}, got {estimate.direction} with scores={estimate.scores}"
        )


def test_rotational_flow_identity_and_yaw_sign() -> None:
    cam = DronePOVCamera(CameraConfig(width=160, height=120))
    k = cam.intrinsics_matrix()
    q_zero = np.array(p.getQuaternionFromEuler([0.0, 0.0, 0.0]), dtype=np.float64)
    q_yaw_left = np.array(p.getQuaternionFromEuler([0.0, 0.0, np.deg2rad(2.0)]), dtype=np.float64)

    zero_flow = compute_rotational_flow(120, 160, k, q_zero, q_zero)
    assert np.allclose(zero_flow, 0.0, atol=1e-5)

    # Yawing left (+Z CCW) shifts scene pixels to the RIGHT (+fx).
    yaw_flow = compute_rotational_flow(120, 160, k, q_zero, q_yaw_left)
    assert float(np.mean(yaw_flow[..., 0])) > 1.0


def test_pov_demo_headless_accuracy(tmp_path: Path) -> None:
    result = run_pov_flow_demo(
        gui=False,
        width=160,
        height=120,
        phase_sec=1.5,
        save_frames_dir=tmp_path,
    )
    assert result.total_frames > 0
    assert result.evaluated_frames > 0
    assert result.overall_accuracy >= 0.75, (
        f"Overall accuracy {result.overall_accuracy:.2f} < 0.75; "
        f"per-phase={result.phase_accuracies}"
    )

    meta_path = tmp_path / "metadata.json"
    assert meta_path.is_file()
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    assert len(metadata["frames"]) == result.total_frames
    assert (tmp_path / "frame_0000.png").is_file()
    assert (tmp_path / "overlay_0000.png").is_file()
