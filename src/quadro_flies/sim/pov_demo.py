"""Interactive calibration demo pairing DronePOVCamera with OpticalFlowDetector."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from gym_pybullet_drones.utils.utils import sync

from quadro_flies.envs.room_aviary import RoomAviary, RoomConfig
from quadro_flies.sensors.pov_camera import CameraConfig, DronePOVCamera
from quadro_flies.vision.optical_flow import (
    MotionDirection,
    OpticalFlowConfig,
    OpticalFlowDetector,
    classify_ground_truth_velocity,
    render_flow_overlay,
)

CALIBRATION_PHASES: tuple[tuple[str, tuple[float, float, float, float]], ...] = (
    ("HOVER", (0.0, 0.0, 0.0, 0.0)),
    ("FORWARD", (1.0, 0.0, 0.0, 0.65)),
    ("BACKWARD", (-1.0, 0.0, 0.0, 0.65)),
    ("LEFT", (0.0, 1.0, 0.0, 0.65)),
    ("RIGHT", (0.0, -1.0, 0.0, 0.65)),
    ("UP", (0.0, 0.0, 1.0, 0.65)),
    ("DOWN", (0.0, 0.0, -1.0, 0.65)),
)

WINDOW_NAME = "Drone POV + Optical Flow"


@dataclass(frozen=True)
class PovDemoResult:
    """Summary metrics returned by :func:`run_pov_flow_demo`."""

    total_frames: int
    evaluated_frames: int
    overall_accuracy: float
    phase_accuracies: dict[str, float]
    saved_dir: Path | None


def run_pov_flow_demo(
    gui: bool = True,
    width: int = 160,
    height: int = 120,
    phase_sec: float = 1.5,
    transient_sec: float = 0.40,
    use_imu_derotation: bool = True,
    save_frames_dir: str | Path | None = None,
    camera_config: CameraConfig | None = None,
    flow_config: OpticalFlowConfig | None = None,
) -> PovDemoResult:
    """Fly a scripted 7-phase maneuver and evaluate classical optical flow.

    Compares ``OpticalFlowDetector`` predictions against the simulator's true
    body-frame velocity at every control step. When ``gui=True``, displays
    the live PyBullet 3D room alongside an OpenCV POV + flow-arrows window.
    """
    room_cfg = RoomConfig(
        start_xyz=(-1.2, 0.0, 1.0),
        goal_xyz=(2.2, 2.2, 2.2),  # Keep goal out of the way during calibration.
        episode_len_sec=max(30.0, phase_sec * len(CALIBRATION_PHASES) + 5.0),
        include_walls=True,
        enable_textures=True,
    )
    cam_cfg = camera_config or CameraConfig(width=width, height=height)
    camera = DronePOVCamera(config=cam_cfg)
    detector = OpticalFlowDetector(config=flow_config)

    save_path: Path | None = None
    if save_frames_dir is not None:
        save_path = Path(save_frames_dir)
        save_path.mkdir(parents=True, exist_ok=True)

    env = RoomAviary(gui=gui, config=room_cfg)
    ctrl_freq = int(env.CTRL_FREQ)
    steps_per_phase = max(2, int(round(phase_sec * ctrl_freq)))
    transient_steps = min(steps_per_phase - 1, max(0, int(round(transient_sec * ctrl_freq))))

    phase_hits: dict[str, int] = {name: 0 for name, _ in CALIBRATION_PHASES}
    phase_counts: dict[str, int] = {name: 0 for name, _ in CALIBRATION_PHASES}
    metadata_frames: list[dict[str, object]] = []

    total_frames = 0
    evaluated_frames = 0
    total_hits = 0
    quit_requested = False

    try:
        env.reset(seed=42)
        detector.reset()
        start_time = time.time()
        global_step = 0

        for phase_name, raw_action in CALIBRATION_PHASES:
            if quit_requested:
                break
            action = np.array([raw_action], dtype=np.float32)

            for local_step in range(steps_per_phase):
                _, _, terminated, truncated, _ = env.step(action)
                state = env._getDroneStateVector(0)
                drone_pos = state[0:3]
                drone_quat = state[3:7]
                drone_vel = state[10:13]
                timestamp_sec = global_step / float(ctrl_freq)

                frame = camera.capture(
                    physics_client_id=env.CLIENT,
                    drone_pos=drone_pos,
                    drone_quat=drone_quat,
                    timestamp_sec=timestamp_sec,
                    use_hardware_opengl=False,  # TinyRenderer works reliably across platforms.
                )
                if use_imu_derotation:
                    estimate = detector.update(
                        frame.rgb,
                        camera_quat=frame.camera_quat,
                        intrinsics=frame.intrinsics,
                    )
                else:
                    estimate = detector.update(frame.rgb)
                gt_dir: MotionDirection = classify_ground_truth_velocity(drone_vel, drone_quat)

                if local_step >= transient_steps:
                    phase_counts[phase_name] += 1
                    evaluated_frames += 1
                    if estimate.direction == gt_dir:
                        phase_hits[phase_name] += 1
                        total_hits += 1

                if save_path is not None:
                    raw_name = f"frame_{total_frames:04d}.png"
                    overlay_name = f"overlay_{total_frames:04d}.png"
                    cv2.imwrite(
                        str(save_path / raw_name),
                        cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR),
                    )
                    overlay_rgb = render_flow_overlay(
                        frame.rgb,
                        estimate,
                        gt_direction=gt_dir,
                    )
                    cv2.imwrite(
                        str(save_path / overlay_name),
                        cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR),
                    )
                    metadata_frames.append(
                        {
                            "index": total_frames,
                            "phase": phase_name,
                            "timestamp_sec": round(timestamp_sec, 4),
                            "raw_file": raw_name,
                            "overlay_file": overlay_name,
                            "camera_pos": [round(float(v), 5) for v in frame.camera_pos],
                            "camera_quat_xyzw": [round(float(v), 5) for v in frame.camera_quat],
                            "drone_vel_world": [round(float(v), 5) for v in drone_vel],
                            "pred_direction": estimate.direction.value,
                            "gt_direction": gt_dir.value,
                            "scores": {k: round(float(v), 5) for k, v in estimate.scores.items()},
                        }
                    )

                if gui:
                    overlay_rgb = render_flow_overlay(
                        frame.rgb,
                        estimate,
                        gt_direction=gt_dir,
                    )
                    cv2.imshow(WINDOW_NAME, cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        quit_requested = True
                        break
                    sync(global_step, start_time, env.CTRL_TIMESTEP)

                total_frames += 1
                global_step += 1
                if terminated or truncated:
                    quit_requested = True
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if gui:
            cv2.destroyAllWindows()
        env.close()

    if save_path is not None:
        metadata = {
            "camera_config": {
                "width": cam_cfg.width,
                "height": cam_cfg.height,
                "fov_deg": cam_cfg.fov_deg,
                "near_m": cam_cfg.near_m,
                "far_m": cam_cfg.far_m,
                "offset_body": list(cam_cfg.offset_body),
                "pitch_deg": cam_cfg.pitch_deg,
            },
            "intrinsics_K": camera.intrinsics_matrix().tolist(),
            "frames": metadata_frames,
        }
        (save_path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    phase_accuracies: dict[str, float] = {}
    for name, _ in CALIBRATION_PHASES:
        count = phase_counts[name]
        phase_accuracies[name] = (phase_hits[name] / count) if count > 0 else 0.0

    overall_accuracy = (total_hits / evaluated_frames) if evaluated_frames > 0 else 0.0

    return PovDemoResult(
        total_frames=total_frames,
        evaluated_frames=evaluated_frames,
        overall_accuracy=overall_accuracy,
        phase_accuracies=phase_accuracies,
        saved_dir=save_path,
    )
