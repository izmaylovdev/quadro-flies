"""Interactive calibration demo pairing DronePOVCamera with OpticalFlowDetector."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pybullet as p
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

CALIBRATION_PHASES: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("HOVER", (0.0, 0.0, 0.0)),
    ("FORWARD", (1.0, 0.0, 0.0)),
    ("BACKWARD", (-1.0, 0.0, 0.0)),
    ("LEFT", (0.0, 1.0, 0.0)),
    ("RIGHT", (0.0, -1.0, 0.0)),
    ("UP", (0.0, 0.0, 1.0)),
    ("DOWN", (0.0, 0.0, -1.0)),
)

WINDOW_NAME = "Drone POV + Optical Flow"

# Real embedded flight controllers run a fast inner PID loop (120 Hz here)
# and a slower outer camera/vision loop (30 Hz) to prevent torque limit cycles.
INNER_PID_FREQ = 120
VISION_FREQ = 30
PID_SUBSTEPS = INNER_PID_FREQ // VISION_FREQ


@dataclass(frozen=True)
class PovDemoResult:
    """Summary metrics returned by :func:`run_pov_flow_demo` or manual flight."""

    total_frames: int
    evaluated_frames: int
    overall_accuracy: float
    phase_accuracies: dict[str, float]
    saved_dir: Path | None


@dataclass(frozen=True)
class _ManualInput:
    """Merged keyboard input read from both PyBullet and OpenCV windows."""

    body_dir: tuple[float, float, float] | None = None
    from_pybullet_hold: bool = False
    from_cv_pulse: bool = False
    yaw_delta: float = 0.0
    yaw_dir: float = 0.0
    from_pb_yaw_hold: bool = False
    from_cv_yaw_pulse: bool = False
    hover: bool = False
    toggle_gimbal: bool = False
    reset: bool = False
    quit: bool = False


_CV_ARROW_MAP: dict[int, tuple[float, float, float]] = {
    65362: (1.0, 0.0, 0.0),    # X11 Up Arrow
    63232: (1.0, 0.0, 0.0),    # macOS Up Arrow
    2490368: (1.0, 0.0, 0.0),  # Windows Up Arrow
    65364: (-1.0, 0.0, 0.0),   # X11 Down Arrow
    63233: (-1.0, 0.0, 0.0),   # macOS Down Arrow
    2621440: (-1.0, 0.0, 0.0), # Windows Down Arrow
    65361: (0.0, 1.0, 0.0),    # X11 Left Arrow
    63234: (0.0, 1.0, 0.0),    # macOS Left Arrow
    2424832: (0.0, 1.0, 0.0),  # Windows Left Arrow
    65363: (0.0, -1.0, 0.0),   # X11 Right Arrow
    63235: (0.0, -1.0, 0.0),   # macOS Right Arrow
    2555904: (0.0, -1.0, 0.0), # Windows Right Arrow
}

_ASCII_DIR_MAP: dict[str, tuple[float, float, float]] = {
    "w": (1.0, 0.0, 0.0),
    "s": (-1.0, 0.0, 0.0),
    "a": (0.0, 1.0, 0.0),
    "d": (0.0, -1.0, 0.0),
    "u": (0.0, 0.0, 1.0),
    "j": (0.0, 0.0, -1.0),
}


def parse_manual_inputs(pb_events: dict[int, int], cv_key_ex: int) -> _ManualInput:
    """Merge keyboard events from PyBullet ``getKeyboardEvents`` and OpenCV ``waitKeyEx``."""
    bx = 0.0
    by = 0.0
    bz = 0.0
    yaw_delta = 0.0
    yaw_dir = 0.0
    from_pb_hold = False
    from_pb_yaw_hold = False
    from_cv_yaw_pulse = False
    hover = False
    toggle_gimbal = False
    reset = False
    quit_now = False

    pb_dir_keys = (
        (ord("w"), (1.0, 0.0, 0.0)),
        (p.B3G_UP_ARROW, (1.0, 0.0, 0.0)),
        (ord("s"), (-1.0, 0.0, 0.0)),
        (p.B3G_DOWN_ARROW, (-1.0, 0.0, 0.0)),
        (ord("a"), (0.0, 1.0, 0.0)),
        (p.B3G_LEFT_ARROW, (0.0, 1.0, 0.0)),
        (ord("d"), (0.0, -1.0, 0.0)),
        (p.B3G_RIGHT_ARROW, (0.0, -1.0, 0.0)),
        (ord("u"), (0.0, 0.0, 1.0)),
        (ord("j"), (0.0, 0.0, -1.0)),
    )
    for key_code, (dx, dy, dz) in pb_dir_keys:
        if pb_events.get(key_code, 0) & p.KEY_IS_DOWN:
            bx += dx
            by += dy
            bz += dz
            from_pb_hold = True

    if (pb_events.get(ord("h"), 0) & p.KEY_IS_DOWN) or (
        pb_events.get(ord("z"), 0) & p.KEY_IS_DOWN
    ):
        yaw_delta += 0.06
        yaw_dir += 1.0
        from_pb_yaw_hold = True
    if (pb_events.get(ord("k"), 0) & p.KEY_IS_DOWN) or (
        pb_events.get(ord("c"), 0) & p.KEY_IS_DOWN
    ):
        yaw_delta -= 0.06
        yaw_dir -= 1.0
        from_pb_yaw_hold = True

    if pb_events.get(ord(" "), 0) & p.KEY_WAS_TRIGGERED:
        hover = True
    if pb_events.get(ord("g"), 0) & p.KEY_WAS_TRIGGERED:
        toggle_gimbal = True
    if pb_events.get(ord("r"), 0) & p.KEY_WAS_TRIGGERED:
        reset = True
    if (pb_events.get(ord("q"), 0) & p.KEY_WAS_TRIGGERED) or (
        pb_events.get(27, 0) & p.KEY_WAS_TRIGGERED
    ):
        quit_now = True

    body_dir: tuple[float, float, float] | None = None
    from_cv_pulse = False
    if from_pb_hold:
        norm = float(np.sqrt(bx * bx + by * by + bz * bz))
        if norm > 0.0:
            body_dir = (bx / norm, by / norm, bz / norm)

    if cv_key_ex != -1:
        low = cv_key_ex & 0xFF
        if cv_key_ex in _CV_ARROW_MAP:
            arrow_dir = _CV_ARROW_MAP[cv_key_ex]
            if not from_pb_hold:
                body_dir = arrow_dir
                from_cv_pulse = True
        elif low == 27:
            quit_now = True
        elif 32 <= low < 127:
            ch = chr(low).lower()
            if ch == "q":
                quit_now = True
            elif ch == " ":
                hover = True
            elif ch == "g":
                toggle_gimbal = True
            elif ch == "r":
                reset = True
            elif ch in ("h", "z"):
                yaw_delta += 0.08
                if not from_pb_yaw_hold:
                    yaw_dir = 1.0
                    from_cv_yaw_pulse = True
            elif ch in ("k", "c"):
                yaw_delta -= 0.08
                if not from_pb_yaw_hold:
                    yaw_dir = -1.0
                    from_cv_yaw_pulse = True
            elif ch in _ASCII_DIR_MAP and not from_pb_hold:
                body_dir = _ASCII_DIR_MAP[ch]
                from_cv_pulse = True

    if from_pb_yaw_hold:
        yaw_dir = float(np.sign(yaw_dir))

    return _ManualInput(
        body_dir=body_dir,
        from_pybullet_hold=from_pb_hold and body_dir is not None,
        from_cv_pulse=from_cv_pulse,
        yaw_delta=yaw_delta,
        yaw_dir=yaw_dir,
        from_pb_yaw_hold=from_pb_yaw_hold and yaw_dir != 0.0,
        from_cv_yaw_pulse=from_cv_yaw_pulse,
        hover=hover,
        toggle_gimbal=toggle_gimbal,
        reset=reset,
        quit=quit_now,
    )


def _format_cmd_label(body_dir: np.ndarray) -> str:
    if float(np.linalg.norm(body_dir)) < 0.05:
        return "HOVER"
    parts: list[str] = []
    if body_dir[0] > 0.2:
        parts.append("FWD")
    elif body_dir[0] < -0.2:
        parts.append("BACK")
    if body_dir[1] > 0.2:
        parts.append("LEFT")
    elif body_dir[1] < -0.2:
        parts.append("RIGHT")
    if body_dir[2] > 0.2:
        parts.append("UP")
    elif body_dir[2] < -0.2:
        parts.append("DOWN")
    return "+".join(parts) if parts else "HOVER"


def _ramp_factor(local_step: int, total_steps: int, ramp_steps: int) -> float:
    """Smooth linear ramp-up at phase start and ramp-down at phase end."""
    if ramp_steps <= 0 or total_steps <= 1:
        return 1.0
    up = (local_step + 1) / float(ramp_steps)
    down = (total_steps - local_step) / float(ramp_steps)
    return float(max(0.0, min(1.0, up, down)))


def step_pid_substeps(
    env: RoomAviary,
    action: np.ndarray,
    substeps: int = PID_SUBSTEPS,
) -> tuple[bool, bool]:
    """Advance the inner PID loop ``substeps`` times for one outer vision frame."""
    terminated = False
    truncated = False
    for _ in range(substeps):
        _, _, term, trunc, _ = env.step(action)
        terminated = bool(term)
        truncated = bool(trunc)
        if terminated or truncated:
            break
    return terminated, truncated


_step_pid_substeps = step_pid_substeps


def _write_metadata(
    save_path: Path,
    cam_cfg: CameraConfig,
    intrinsics: np.ndarray,
    frames: list[dict[str, object]],
) -> None:
    metadata = {
        "camera_config": {
            "width": cam_cfg.width,
            "height": cam_cfg.height,
            "fov_deg": cam_cfg.fov_deg,
            "near_m": cam_cfg.near_m,
            "far_m": cam_cfg.far_m,
            "offset_body": list(cam_cfg.offset_body),
            "pitch_deg": cam_cfg.pitch_deg,
            "stabilize_horizon": cam_cfg.stabilize_horizon,
        },
        "intrinsics_K": intrinsics.tolist(),
        "frames": frames,
    }
    (save_path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def run_pov_flow_demo(
    gui: bool = True,
    width: int = 240,
    height: int = 180,
    phase_sec: float = 2.0,
    pause_sec: float = 0.6,
    ramp_sec: float = 0.35,
    transient_sec: float = 0.35,
    speed_scale: float = 0.50,
    stabilize_horizon: bool = True,
    use_imu_derotation: bool = True,
    wait_on_finish: bool = True,
    loop: bool = False,
    save_frames_dir: str | Path | None = None,
    camera_config: CameraConfig | None = None,
    flow_config: OpticalFlowConfig | None = None,
) -> PovDemoResult:
    """Fly a smooth 7-phase maneuver and evaluate classical optical flow.

    Runs a 120 Hz inner PID loop with a 30 Hz camera/optical-flow outer loop,
    gentle velocity ramping, and brief hover pauses between maneuvers. When
    ``gui=True``, the windows stay open after completion (press ``r`` to
    replay, ``g`` to toggle the 2-axis horizon gimbal, or ``q``/``Esc`` to quit).
    """
    speed_scale = float(np.clip(speed_scale, 0.05, 1.0))
    room_cfg = RoomConfig(
        start_xyz=(-1.2, 0.0, 1.0),
        goal_xyz=(2.2, 2.2, 2.2),  # Keep goal out of the way during calibration.
        episode_len_sec=3600.0 if (gui and (wait_on_finish or loop)) else max(
            45.0, (phase_sec + pause_sec) * len(CALIBRATION_PHASES) + 10.0
        ),
        include_walls=True,
        enable_textures=True,
    )
    cam_cfg = camera_config or CameraConfig(
        width=width,
        height=height,
        stabilize_horizon=stabilize_horizon,
    )
    camera = DronePOVCamera(config=cam_cfg)
    detector = OpticalFlowDetector(config=flow_config)

    save_path: Path | None = None
    if save_frames_dir is not None:
        save_path = Path(save_frames_dir)
        save_path.mkdir(parents=True, exist_ok=True)

    env = RoomAviary(gui=gui, ctrl_freq=INNER_PID_FREQ, config=room_cfg)
    vision_dt = 1.0 / float(VISION_FREQ)
    steps_per_phase = max(4, int(round(phase_sec * VISION_FREQ)))
    pause_steps = max(0, int(round(pause_sec * VISION_FREQ)))
    ramp_steps = min(steps_per_phase // 3, max(0, int(round(ramp_sec * VISION_FREQ))))
    transient_steps = min(steps_per_phase - 1, max(0, int(round(transient_sec * VISION_FREQ))))

    phase_hits: dict[str, int] = {name: 0 for name, _ in CALIBRATION_PHASES}
    phase_counts: dict[str, int] = {name: 0 for name, _ in CALIBRATION_PHASES}
    metadata_frames: list[dict[str, object]] = []

    total_frames = 0
    evaluated_frames = 0
    total_hits = 0
    quit_requested = False

    def _gimbal_label() -> str:
        return "ON" if camera.config.stabilize_horizon else "OFF (Rigid FPV)"

    def _step_and_render(
        action_vec: np.ndarray,
        phase_label: str,
        display_flow: np.ndarray | None,
        vision_step: int,
        start_time: float,
        record_eval: bool,
        phase_key: str | None,
        footer: str,
    ) -> tuple[np.ndarray, bool, bool]:
        nonlocal total_frames, evaluated_frames, total_hits, quit_requested
        terminated, truncated = _step_pid_substeps(env, action_vec, PID_SUBSTEPS)
        state = env._getDroneStateVector(0)
        drone_pos = state[0:3]
        drone_quat = state[3:7]
        drone_vel = state[10:13]
        timestamp_sec = vision_step * vision_dt

        frame = camera.capture(
            physics_client_id=env.CLIENT,
            drone_pos=drone_pos,
            drone_quat=drone_quat,
            timestamp_sec=timestamp_sec,
            use_hardware_opengl=False,
        )
        if use_imu_derotation:
            estimate = detector.update(
                frame.rgb,
                camera_quat=frame.camera_quat,
                intrinsics=frame.intrinsics,
            )
        else:
            estimate = detector.update(frame.rgb)

        if display_flow is None or display_flow.shape != estimate.flow_xy.shape:
            next_display_flow = estimate.flow_xy.copy()
        else:
            next_display_flow = 0.35 * estimate.flow_xy + 0.65 * display_flow

        gt_dir: MotionDirection = classify_ground_truth_velocity(drone_vel, frame.camera_quat)

        if record_eval and phase_key is not None:
            phase_counts[phase_key] += 1
            evaluated_frames += 1
            if estimate.direction == gt_dir:
                phase_hits[phase_key] += 1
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
                display_flow=next_display_flow,
                footer_text=footer,
            )
            cv2.imwrite(
                str(save_path / overlay_name),
                cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR),
            )
            metadata_frames.append(
                {
                    "index": total_frames,
                    "phase": phase_label,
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
                display_flow=next_display_flow,
                footer_text=footer,
            )
            cv2.imshow(WINDOW_NAME, cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
            pb_events = (
                p.getKeyboardEvents(physicsClientId=env.CLIENT)
                if p.isConnected(env.CLIENT)
                else {}
            )
            inp = parse_manual_inputs(pb_events, cv2.waitKeyEx(1))
            if inp.quit or not p.isConnected(env.CLIENT):
                quit_requested = True
            elif vision_step > 0 and cv2.getWindowProperty(
                WINDOW_NAME, cv2.WND_PROP_VISIBLE
            ) < 1:
                quit_requested = True
            elif inp.toggle_gimbal:
                camera.set_stabilize_horizon(not camera.config.stabilize_horizon)
                detector.reset()
                next_display_flow = np.zeros_like(next_display_flow)
            sync(vision_step, start_time, vision_dt)

        total_frames += 1
        return next_display_flow, terminated, truncated

    try:
        while not quit_requested:
            env.reset(seed=42)
            detector.reset()
            display_flow: np.ndarray | None = None
            start_time = time.time()
            vision_step = 0
            # Reset metrics per replay when looping/replaying interactively.
            if loop or (gui and wait_on_finish):
                phase_hits = {name: 0 for name, _ in CALIBRATION_PHASES}
                phase_counts = {name: 0 for name, _ in CALIBRATION_PHASES}
                evaluated_frames = 0
                total_hits = 0

            for phase_idx, (phase_name, direction_vec) in enumerate(CALIBRATION_PHASES):
                if quit_requested:
                    break
                is_hover = phase_name == "HOVER"
                eval_start = transient_steps if is_hover else max(ramp_steps, transient_steps)
                eval_end = (
                    steps_per_phase
                    if is_hover
                    else max(eval_start + 1, steps_per_phase - ramp_steps)
                )

                for local_step in range(steps_per_phase):
                    ramp = (
                        0.0
                        if is_hover
                        else _ramp_factor(local_step, steps_per_phase, ramp_steps)
                    )
                    cmd_speed = 0.0 if is_hover else speed_scale * ramp
                    action = np.array(
                        [[direction_vec[0], direction_vec[1], direction_vec[2], cmd_speed]],
                        dtype=np.float32,
                    )
                    in_eval = eval_start <= local_step < eval_end
                    footer = (
                        f"Phase: {phase_name} | Gimbal: {_gimbal_label()} | "
                        f"G: toggle | Q: quit"
                    )
                    display_flow, terminated, truncated = _step_and_render(
                        action_vec=action,
                        phase_label=phase_name,
                        display_flow=display_flow,
                        vision_step=vision_step,
                        start_time=start_time,
                        record_eval=in_eval,
                        phase_key=phase_name,
                        footer=footer,
                    )
                    vision_step += 1
                    if quit_requested or terminated or truncated:
                        if terminated or truncated:
                            quit_requested = True
                        break

                # Gentle hover settle between active phases (never after the last phase).
                if (
                    not quit_requested
                    and not is_hover
                    and pause_steps > 0
                    and phase_idx < len(CALIBRATION_PHASES) - 1
                ):
                    hover_action = np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
                    for _ in range(pause_steps):
                        footer = (
                            f"Settling... | Gimbal: {_gimbal_label()} | G: toggle | Q: quit"
                        )
                        display_flow, terminated, truncated = _step_and_render(
                            action_vec=hover_action,
                            phase_label="SETTLE",
                            display_flow=display_flow,
                            vision_step=vision_step,
                            start_time=start_time,
                            record_eval=False,
                            phase_key=None,
                            footer=footer,
                        )
                        vision_step += 1
                        if quit_requested or terminated or truncated:
                            if terminated or truncated:
                                quit_requested = True
                            break

            if not gui or quit_requested:
                break
            if loop:
                continue
            if not wait_on_finish:
                break

            # Hold steady in hover after finishing so windows stay open for inspection.
            replay_requested = False
            hover_action = np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
            while not quit_requested and not replay_requested:
                footer = f"Done! R: replay | G: gimbal ({_gimbal_label()}) | Q/Esc: quit"
                terminated, truncated = _step_pid_substeps(env, hover_action, PID_SUBSTEPS)
                state = env._getDroneStateVector(0)
                frame = camera.capture(
                    physics_client_id=env.CLIENT,
                    drone_pos=state[0:3],
                    drone_quat=state[3:7],
                    timestamp_sec=vision_step * vision_dt,
                    use_hardware_opengl=False,
                )
                if use_imu_derotation:
                    estimate = detector.update(
                        frame.rgb,
                        camera_quat=frame.camera_quat,
                        intrinsics=frame.intrinsics,
                    )
                else:
                    estimate = detector.update(frame.rgb)
                gt_dir = classify_ground_truth_velocity(state[10:13], frame.camera_quat)
                overlay_rgb = render_flow_overlay(
                    frame.rgb,
                    estimate,
                    gt_direction=gt_dir,
                    display_flow=estimate.flow_xy,
                    footer_text=footer,
                )
                cv2.imshow(WINDOW_NAME, cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
                pb_events = (
                    p.getKeyboardEvents(physicsClientId=env.CLIENT)
                    if p.isConnected(env.CLIENT)
                    else {}
                )
                inp = parse_manual_inputs(pb_events, cv2.waitKeyEx(1))
                if inp.quit or not p.isConnected(env.CLIENT):
                    quit_requested = True
                elif cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    quit_requested = True
                elif inp.reset:
                    replay_requested = True
                elif inp.toggle_gimbal:
                    camera.set_stabilize_horizon(not camera.config.stabilize_horizon)
                    detector.reset()
                sync(vision_step, start_time, vision_dt)
                vision_step += 1
                if terminated or truncated:
                    break
            if not replay_requested:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if gui:
            cv2.destroyAllWindows()
        env.close()

    if save_path is not None:
        _write_metadata(save_path, camera.config, camera.intrinsics_matrix(), metadata_frames)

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


def run_pov_manual_flight(
    width: int = 240,
    height: int = 180,
    speed_scale: float = 0.50,
    stabilize_horizon: bool = True,
    use_imu_derotation: bool = True,
    save_frames_dir: str | Path | None = None,
    camera_config: CameraConfig | None = None,
    flow_config: OpticalFlowConfig | None = None,
) -> PovDemoResult:
    """Fly the drone interactively with the keyboard while viewing live optical flow.

    Uses a 120 Hz inner PID loop and 30 Hz vision loop so lateral flight and
    heading changes stay rock-solid smooth without yaw oscillation.

    Controls (focus the OpenCV POV window):
    - ``W`` / ``S``: forward / backward
    - ``A`` / ``D``: strafe left / right
    - ``U`` / ``J``: up / down
    - ``H`` / ``K``: turn left / right
    - ``Space``: hover immediately
    - ``G``: toggle 2-axis horizon gimbal ON/OFF
    - ``R``: reset drone to start position
    - ``Q`` / ``Esc``: quit
    """
    speed_scale = float(np.clip(speed_scale, 0.1, 1.0))
    room_cfg = RoomConfig(
        start_xyz=(-1.2, 0.0, 1.0),
        goal_xyz=(2.2, 2.2, 2.2),
        episode_len_sec=600.0,
        include_walls=True,
        enable_textures=True,
    )
    cam_cfg = camera_config or CameraConfig(
        width=width,
        height=height,
        stabilize_horizon=stabilize_horizon,
    )
    camera = DronePOVCamera(config=cam_cfg)
    detector = OpticalFlowDetector(config=flow_config)

    save_path: Path | None = None
    if save_frames_dir is not None:
        save_path = Path(save_frames_dir)
        save_path.mkdir(parents=True, exist_ok=True)

    env = RoomAviary(gui=True, ctrl_freq=INNER_PID_FREQ, config=room_cfg)
    vision_dt = 1.0 / float(VISION_FREQ)
    # Longer than Linux's ~500 ms initial OS key-repeat delay to prevent stutter.
    hold_sec = 0.65

    metadata_frames: list[dict[str, object]] = []
    total_frames = 0
    evaluated_frames = 0
    total_hits = 0

    try:
        env.reset(seed=42)
        detector.reset()
        start_time = time.time()
        vision_step = 0
        display_flow: np.ndarray | None = None

        active_body = np.zeros(3, dtype=np.float64)
        cv_body_dir = np.zeros(3, dtype=np.float64)
        smoothed_world_vel = np.zeros(3, dtype=np.float64)
        desired_yaw = 0.0
        current_target_yaw = 0.0
        active_yaw_dir = 0.0
        cv_yaw_dir = 0.0
        last_cv_cmd_time = 0.0
        last_cv_yaw_time = 0.0
        manual_yaw_rate = 1.5

        while True:
            if not p.isConnected(env.CLIENT):
                break
            state = env._getDroneStateVector(0)
            _, _, yaw = p.getEulerFromQuaternion(state[3:7])
            cos_y = float(np.cos(yaw))
            sin_y = float(np.sin(yaw))

            # Smoothly interpolate target yaw to avoid jerky turns.
            desired_yaw += active_yaw_dir * manual_yaw_rate * vision_dt
            current_target_yaw += 0.35 * (desired_yaw - current_target_yaw)
            env.set_target_yaw(current_target_yaw)

            # Rotate body-frame command (+X forward, +Y left, +Z up) into world frame.
            target_world_vel = np.array(
                [
                    active_body[0] * cos_y - active_body[1] * sin_y,
                    active_body[0] * sin_y + active_body[1] * cos_y,
                    active_body[2],
                ],
                dtype=np.float64,
            ) * speed_scale

            smoothed_world_vel = 0.25 * target_world_vel + 0.75 * smoothed_world_vel
            mag = float(np.linalg.norm(smoothed_world_vel))
            if mag < 0.02:
                action = np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
            else:
                unit_dir = smoothed_world_vel / mag
                action = np.array(
                    [[unit_dir[0], unit_dir[1], unit_dir[2], min(1.0, mag)]],
                    dtype=np.float32,
                )

            terminated, truncated = _step_pid_substeps(env, action, PID_SUBSTEPS)
            state = env._getDroneStateVector(0)
            frame = camera.capture(
                physics_client_id=env.CLIENT,
                drone_pos=state[0:3],
                drone_quat=state[3:7],
                timestamp_sec=vision_step * vision_dt,
                use_hardware_opengl=False,
            )
            if use_imu_derotation:
                estimate = detector.update(
                    frame.rgb,
                    camera_quat=frame.camera_quat,
                    intrinsics=frame.intrinsics,
                )
            else:
                estimate = detector.update(frame.rgb)

            if display_flow is None or display_flow.shape != estimate.flow_xy.shape:
                display_flow = estimate.flow_xy.copy()
            else:
                display_flow = 0.35 * estimate.flow_xy + 0.65 * display_flow

            gt_dir = classify_ground_truth_velocity(state[10:13], frame.camera_quat)
            evaluated_frames += 1
            if estimate.direction == gt_dir:
                total_hits += 1

            gimbal_txt = "ON" if camera.config.stabilize_horizon else "OFF"
            cmd_label = _format_cmd_label(active_body)
            footer = (
                f"Cmd: {cmd_label} | WASD/Arrows | U/J: up/dn | H/K: turn | "
                f"G: gimbal({gimbal_txt}) | Q: quit"
            )
            overlay_rgb = render_flow_overlay(
                frame.rgb,
                estimate,
                gt_direction=gt_dir,
                display_flow=display_flow,
                footer_text=footer,
            )

            if save_path is not None:
                raw_name = f"frame_{total_frames:04d}.png"
                overlay_name = f"overlay_{total_frames:04d}.png"
                cv2.imwrite(
                    str(save_path / raw_name),
                    cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR),
                )
                cv2.imwrite(
                    str(save_path / overlay_name),
                    cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR),
                )
                metadata_frames.append(
                    {
                        "index": total_frames,
                        "phase": "MANUAL",
                        "timestamp_sec": round(vision_step * vision_dt, 4),
                        "raw_file": raw_name,
                        "overlay_file": overlay_name,
                        "camera_pos": [round(float(v), 5) for v in frame.camera_pos],
                        "camera_quat_xyzw": [round(float(v), 5) for v in frame.camera_quat],
                        "drone_vel_world": [round(float(v), 5) for v in state[10:13]],
                        "pred_direction": estimate.direction.value,
                        "gt_direction": gt_dir.value,
                        "scores": {k: round(float(v), 5) for k, v in estimate.scores.items()},
                    }
                )

            cv2.imshow(WINDOW_NAME, cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
            cv_key_ex = cv2.waitKeyEx(1)
            pb_events = (
                p.getKeyboardEvents(physicsClientId=env.CLIENT)
                if p.isConnected(env.CLIENT)
                else {}
            )
            inp = parse_manual_inputs(pb_events, cv_key_ex)
            now = time.time()
            total_frames += 1
            vision_step += 1

            if inp.quit or not p.isConnected(env.CLIENT):
                break
            if vision_step > 1 and cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
            if inp.hover:
                active_body[:] = 0.0
                cv_body_dir[:] = 0.0
                smoothed_world_vel[:] = 0.0
                active_yaw_dir = 0.0
                cv_yaw_dir = 0.0
                desired_yaw = yaw
            elif inp.toggle_gimbal:
                camera.set_stabilize_horizon(not camera.config.stabilize_horizon)
                detector.reset()
                display_flow = np.zeros_like(display_flow)
            elif inp.reset or terminated or truncated:
                env.reset(seed=42)
                detector.reset()
                display_flow = None
                active_body[:] = 0.0
                cv_body_dir[:] = 0.0
                smoothed_world_vel[:] = 0.0
                desired_yaw = 0.0
                current_target_yaw = 0.0
                active_yaw_dir = 0.0
                cv_yaw_dir = 0.0
            else:
                if inp.from_pb_yaw_hold:
                    active_yaw_dir = inp.yaw_dir
                    cv_yaw_dir = 0.0
                elif inp.from_cv_yaw_pulse:
                    cv_yaw_dir = inp.yaw_dir
                    active_yaw_dir = cv_yaw_dir
                    last_cv_yaw_time = now
                elif (now - last_cv_yaw_time) <= hold_sec and cv_yaw_dir != 0.0:
                    active_yaw_dir = cv_yaw_dir
                else:
                    active_yaw_dir = 0.0
                    cv_yaw_dir = 0.0

                if inp.from_pybullet_hold and inp.body_dir is not None:
                    active_body = np.array(inp.body_dir, dtype=np.float64)
                    cv_body_dir[:] = 0.0
                elif inp.from_cv_pulse and inp.body_dir is not None:
                    cv_body_dir = np.array(inp.body_dir, dtype=np.float64)
                    last_cv_cmd_time = now
                    active_body = cv_body_dir.copy()
                elif (now - last_cv_cmd_time) <= hold_sec:
                    active_body = cv_body_dir.copy()
                else:
                    active_body[:] = 0.0

            sync(vision_step, start_time, vision_dt)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        env.close()

    if save_path is not None:
        _write_metadata(save_path, camera.config, camera.intrinsics_matrix(), metadata_frames)

    overall_accuracy = (total_hits / evaluated_frames) if evaluated_frames > 0 else 0.0
    return PovDemoResult(
        total_frames=total_frames,
        evaluated_frames=evaluated_frames,
        overall_accuracy=overall_accuracy,
        phase_accuracies={"MANUAL": overall_accuracy},
        saved_dir=save_path,
    )
