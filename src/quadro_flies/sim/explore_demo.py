"""Autonomous robot-vacuum SLAM mapping and COLMAP export runner."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pybullet as p
from gym_pybullet_drones.utils.utils import sync

from quadro_flies.control.vacuum_explorer import (
    ExplorerConfig,
    ExplorerState,
    VacuumExplorer,
)
from quadro_flies.envs.room_aviary import ObstacleBox, RoomAviary, RoomConfig
from quadro_flies.mapping.colmap_export import ColmapExportConfig, ColmapExporter
from quadro_flies.mapping.occupancy_grid import (
    FrontierCluster,
    OccupancyGrid,
    OccupancyGridConfig,
    yaw_from_quaternion,
)
from quadro_flies.sensors.pov_camera import CameraConfig, DronePOVCamera
from quadro_flies.sim.pov_demo import (
    INNER_PID_FREQ,
    PID_SUBSTEPS,
    VISION_FREQ,
    _format_cmd_label,
    parse_manual_inputs,
    step_pid_substeps,
)
from quadro_flies.vision.optical_flow import (
    FlowEstimate,
    OpticalFlowDetector,
    classify_ground_truth_velocity,
    render_flow_overlay,
)

EXPLORE_WINDOW_NAME = "quadro-flies SLAM Explorer (POV | 2D Map)"


@dataclass(frozen=True)
class ExploreResult:
    """Summary returned by :func:`run_explore_demo`."""

    total_frames: int
    coverage_ratio: float
    collisions: int
    completed: bool
    keyframes_exported: int
    final_state: ExplorerState
    map_png_path: Path | None
    map_npz_path: Path | None
    colmap_dir: Path | None


def make_room_config(layout: str, episode_len_sec: float) -> RoomConfig:
    """Build a preset :class:`RoomConfig` for autonomous SLAM exploration."""
    if layout == "default":
        return RoomConfig(
            start_xyz=(-1.2, 0.0, 1.0),
            goal_xyz=(2.2, 2.2, 2.2),
            terminate_on_goal=False,
            episode_len_sec=episode_len_sec,
            include_walls=True,
            enable_textures=True,
        )
    if layout == "cluttered":
        return RoomConfig(
            start_xyz=(-1.6, -1.2, 1.0),
            goal_xyz=(2.2, 2.2, 2.2),
            terminate_on_goal=False,
            episode_len_sec=episode_len_sec,
            include_walls=True,
            enable_textures=True,
            obstacles=(
                ObstacleBox(position=(-0.3, 0.5, 1.0), half_extents=(0.15, 0.85, 1.0)),
                ObstacleBox(position=(0.9, -0.6, 1.0), half_extents=(0.22, 0.22, 1.0)),
                ObstacleBox(position=(-0.9, 1.1, 1.0), half_extents=(0.18, 0.18, 1.0)),
                ObstacleBox(position=(1.2, 1.1, 1.0), half_extents=(0.20, 0.20, 1.0)),
            ),
        )
    raise ValueError(f"Unknown layout {layout!r}; expected 'default' or 'cluttered'.")


def render_explore_dashboard(
    pov_rgb: np.ndarray,
    estimate: FlowEstimate,
    gt_direction,
    display_flow: np.ndarray,
    grid: OccupancyGrid,
    drone_pos: np.ndarray,
    drone_yaw: float,
    trail_world: Sequence[tuple[float, float]],
    frontiers: Sequence[FrontierCluster],
    planned_path: Sequence[tuple[float, float]],
    mode_label: str,
    state_label: str,
    coverage_ratio: float,
    ahead_depth_m: float,
    keyframes_exported: int,
    robot_radius_m: float = 0.28,
    fov_deg: float = 70.0,
    panel_height: int = 480,
) -> np.ndarray:
    """Compose a side-by-side RGB dashboard: POV + Optical Flow | 2D SLAM Map."""
    left_raw = render_flow_overlay(
        pov_rgb,
        estimate,
        gt_direction=gt_direction,
        display_flow=display_flow,
    )
    lh, lw = left_raw.shape[:2]
    left_w = max(1, int(round(lw * (panel_height / float(lh)))))
    left = cv2.resize(left_raw, (left_w, panel_height), interpolation=cv2.INTER_LINEAR)

    right = grid.render_map(
        drone_pos=drone_pos,
        drone_yaw=drone_yaw,
        trail_world=trail_world,
        frontiers=frontiers,
        planned_path=planned_path,
        robot_radius_m=robot_radius_m,
        fov_deg=fov_deg,
        size_px=panel_height,
    )

    body = np.hstack([left, right])
    total_w = body.shape[1]

    header = np.full((34, total_w, 3), (28, 32, 38), dtype=np.uint8)
    header_txt = (
        f"Mode: {mode_label} | State: {state_label} | "
        f"Coverage: {coverage_ratio * 100:5.1f}% | "
        f"Ahead: {ahead_depth_m:4.2f}m | Keyframes: {keyframes_exported}"
    )
    cv2.putText(
        header,
        header_txt,
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )

    footer = np.full((30, total_w, 3), (28, 32, 38), dtype=np.uint8)
    footer_txt = (
        "M: Auto/Manual | WASD/Arrows | U/J: Up/Dn | H/K or Z/C: Spin | "
        "P: Save map | G: Gimbal | R: Reset | Q/Esc: Quit"
    )
    cv2.putText(
        footer,
        footer_txt,
        (12, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (200, 208, 218),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([header, body, footer])


def run_explore_demo(
    gui: bool = True,
    manual_start: bool = False,
    layout: str = "default",
    duration_sec: float = 45.0,
    speed_scale: float = 0.80,
    width: int = 240,
    height: int = 180,
    resolution_m: float = 0.05,
    save_map_prefix: str | Path | None = None,
    export_colmap_dir: str | Path | None = None,
    wait_on_finish: bool = True,
    stabilize_horizon: bool = True,
) -> ExploreResult:
    """Run autonomous frontier-based SLAM mapping with optional COLMAP export."""
    speed_scale = float(np.clip(speed_scale, 0.1, 1.0))
    episode_len_sec = 3600.0 if (gui and wait_on_finish) else max(60.0, duration_sec + 15.0)
    room_cfg = make_room_config(layout=layout, episode_len_sec=episode_len_sec)
    cam_cfg = CameraConfig(
        width=width,
        height=height,
        stabilize_horizon=stabilize_horizon,
    )
    camera = DronePOVCamera(config=cam_cfg)
    detector = OpticalFlowDetector()

    grid_cfg = OccupancyGridConfig(
        x_bounds=(room_cfg.x_bounds[0] - 0.2, room_cfg.x_bounds[1] + 0.2),
        y_bounds=(room_cfg.y_bounds[0] - 0.2, room_cfg.y_bounds[1] + 0.2),
        resolution_m=resolution_m,
    )
    grid = OccupancyGrid(config=grid_cfg)

    explorer_cfg = ExplorerConfig(
        cruise_z_m=1.0,
        cruise_speed_scale=speed_scale,
        room_x_bounds=room_cfg.x_bounds,
        room_y_bounds=room_cfg.y_bounds,
    )
    explorer = VacuumExplorer(config=explorer_cfg)

    exporter: ColmapExporter | None = None
    if export_colmap_dir is not None:
        exporter = ColmapExporter(
            output_dir=export_colmap_dir,
            config=ColmapExportConfig(),
        )

    env = RoomAviary(gui=gui, ctrl_freq=INNER_PID_FREQ, config=room_cfg)
    vision_dt = 1.0 / float(VISION_FREQ)
    max_vision_steps = max(1, int(round(duration_sec * VISION_FREQ)))

    manual_mode = bool(manual_start and gui)
    total_frames = 0
    collisions = 0
    completed = False
    last_state = ExplorerState.INITIAL_SCAN
    last_coverage = 0.0
    last_pos = np.array(room_cfg.start_xyz, dtype=np.float64)
    last_yaw = 0.0
    trail: list[tuple[float, float]] = []
    map_png_path: Path | None = None
    map_npz_path: Path | None = None
    colmap_dir: Path | None = None

    def _save_map_snapshot(prefix: str | Path) -> tuple[Path, Path]:
        return grid.save(
            prefix,
            drone_pos=last_pos,
            drone_yaw=last_yaw,
            trail_world=trail,
        )

    try:
        env.reset(seed=42)
        detector.reset()
        grid.reset()
        state = env._getDroneStateVector(0)
        last_yaw = yaw_from_quaternion(state[3:7])
        last_pos = state[0:3].copy()
        explorer.reset(initial_yaw=last_yaw)
        env.set_target_yaw(last_yaw)

        display_flow: np.ndarray | None = None
        start_time = time.time()
        vision_step = 0
        hold_sec = 0.65
        active_body = np.zeros(3, dtype=np.float64)
        cv_body_dir = np.zeros(3, dtype=np.float64)
        smoothed_world_vel = np.zeros(3, dtype=np.float64)
        desired_manual_yaw = last_yaw
        current_manual_yaw = last_yaw
        active_yaw_dir = 0.0
        cv_yaw_dir = 0.0
        last_cv_cmd_time = 0.0
        last_cv_yaw_time = 0.0
        manual_yaw_rate = 1.5
        active_path: Sequence[tuple[float, float]] = ()
        frontiers: Sequence[FrontierCluster] = ()
        ahead_depth = 0.0
        in_collision_prev = False
        quit_requested = False

        while not quit_requested:
            if gui and not p.isConnected(env.CLIENT):
                break
            if not gui and vision_step >= max_vision_steps:
                break
            if (
                gui
                and not wait_on_finish
                and not manual_mode
                and vision_step >= max_vision_steps
            ):
                break

            # Execute one outer vision cycle (4 inner PID substeps at 120 Hz).
            state = env._getDroneStateVector(0)
            drone_pos = state[0:3]
            drone_quat = state[3:7]
            drone_yaw = yaw_from_quaternion(drone_quat)
            last_pos = drone_pos.copy()
            last_yaw = drone_yaw

            frame = camera.capture(
                physics_client_id=env.CLIENT,
                drone_pos=drone_pos,
                drone_quat=drone_quat,
                timestamp_sec=vision_step * vision_dt,
                use_hardware_opengl=False,
            )
            grid.update(frame, pitch_deg=camera.config.pitch_deg)
            if exporter is not None:
                exporter.maybe_add_frame(frame, pitch_deg=camera.config.pitch_deg)

            estimate = detector.update(
                frame.rgb,
                camera_quat=frame.camera_quat,
                intrinsics=frame.intrinsics,
            )
            if display_flow is None or display_flow.shape != estimate.flow_xy.shape:
                display_flow = estimate.flow_xy.copy()
            else:
                display_flow = 0.35 * estimate.flow_xy + 0.65 * display_flow

            if not trail or math.hypot(
                float(drone_pos[0]) - trail[-1][0],
                float(drone_pos[1]) - trail[-1][1],
            ) >= 0.08:
                trail.append((float(drone_pos[0]), float(drone_pos[1])))

            if manual_mode:
                cos_y = math.cos(drone_yaw)
                sin_y = math.sin(drone_yaw)
                desired_manual_yaw += active_yaw_dir * manual_yaw_rate * vision_dt
                current_manual_yaw += 0.35 * (desired_manual_yaw - current_manual_yaw)
                env.set_target_yaw(current_manual_yaw)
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
                    action = np.zeros((1, 4), dtype=np.float32)
                else:
                    unit = smoothed_world_vel / mag
                    action = np.array(
                        [[unit[0], unit[1], unit[2], min(1.0, mag)]],
                        dtype=np.float32,
                    )
                last_coverage = grid.coverage_ratio(room_cfg.x_bounds, room_cfg.y_bounds)
                ahead_depth = float(np.percentile(frame.depth_m, 5))
                active_path = ()
                frontiers = ()
                last_state = ExplorerState.PLAN_FRONTIER
                mode_label = "MANUAL"
                cmd_label = _format_cmd_label(active_body)
                if active_yaw_dir > 0.0:
                    spin_tag = "SPIN_L"
                    cmd_label = spin_tag if cmd_label == "HOVER" else f"{cmd_label}+{spin_tag}"
                elif active_yaw_dir < 0.0:
                    spin_tag = "SPIN_R"
                    cmd_label = spin_tag if cmd_label == "HOVER" else f"{cmd_label}+{spin_tag}"
                state_label = f"{cmd_label} Yaw:{math.degrees(drone_yaw):+.0f}d"
            else:
                cmd = explorer.step(
                    frame=frame,
                    drone_pos=drone_pos,
                    drone_yaw=drone_yaw,
                    grid=grid,
                    dt=vision_dt,
                )
                action = cmd.action
                env.set_target_yaw(cmd.target_yaw)
                active_path = cmd.active_path
                frontiers = cmd.frontiers
                ahead_depth = cmd.min_depth_ahead_m
                last_coverage = cmd.coverage_ratio
                last_state = cmd.state
                if cmd.state == ExplorerState.COMPLETE:
                    completed = True
                mode_label = "AUTO"
                state_label = cmd.state.value

            terminated, truncated = step_pid_substeps(env, action, PID_SUBSTEPS)
            in_collision = env._has_collision()
            if in_collision and not in_collision_prev:
                collisions += 1
            in_collision_prev = in_collision

            total_frames += 1
            vision_step += 1

            if gui:
                gt_dir = classify_ground_truth_velocity(state[10:13], frame.camera_quat)
                dashboard_rgb = render_explore_dashboard(
                    pov_rgb=frame.rgb,
                    estimate=estimate,
                    gt_direction=gt_dir,
                    display_flow=display_flow,
                    grid=grid,
                    drone_pos=drone_pos,
                    drone_yaw=drone_yaw,
                    trail_world=trail,
                    frontiers=frontiers,
                    planned_path=active_path,
                    mode_label=mode_label,
                    state_label=state_label,
                    coverage_ratio=last_coverage,
                    ahead_depth_m=ahead_depth,
                    keyframes_exported=exporter.num_keyframes if exporter is not None else 0,
                    robot_radius_m=explorer_cfg.robot_radius_m,
                    fov_deg=camera.config.fov_deg,
                )
                cv2.imshow(
                    EXPLORE_WINDOW_NAME,
                    cv2.cvtColor(dashboard_rgb, cv2.COLOR_RGB2BGR),
                )
                cv_key_ex = cv2.waitKeyEx(1)
                pb_events = (
                    p.getKeyboardEvents(physicsClientId=env.CLIENT)
                    if p.isConnected(env.CLIENT)
                    else {}
                )
                inp = parse_manual_inputs(pb_events, cv_key_ex)
                low_ch = chr(cv_key_ex & 0xFF).lower() if 32 <= (cv_key_ex & 0xFF) < 127 else ""
                toggle_manual = (low_ch == "m") or bool(
                    pb_events.get(ord("m"), 0) & p.KEY_WAS_TRIGGERED
                )
                save_now = (low_ch == "p") or bool(
                    pb_events.get(ord("p"), 0) & p.KEY_WAS_TRIGGERED
                )

                if inp.quit or not p.isConnected(env.CLIENT):
                    quit_requested = True
                elif (
                    vision_step > 1
                    and cv2.getWindowProperty(EXPLORE_WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
                ):
                    quit_requested = True
                elif toggle_manual:
                    manual_mode = not manual_mode
                    active_body[:] = 0.0
                    cv_body_dir[:] = 0.0
                    smoothed_world_vel[:] = 0.0
                    active_yaw_dir = 0.0
                    cv_yaw_dir = 0.0
                    desired_manual_yaw = drone_yaw
                    current_manual_yaw = drone_yaw
                    if not manual_mode:
                        explorer.reset(initial_yaw=drone_yaw)
                        explorer.state = ExplorerState.PLAN_FRONTIER
                elif save_now:
                    snap_prefix = save_map_prefix or Path("slam_map_snapshot")
                    map_png_path, map_npz_path = _save_map_snapshot(snap_prefix)
                elif inp.toggle_gimbal:
                    camera.set_stabilize_horizon(not camera.config.stabilize_horizon)
                    detector.reset()
                    display_flow = np.zeros_like(display_flow)
                elif inp.reset:
                    env.reset(seed=42)
                    detector.reset()
                    grid.reset()
                    trail.clear()
                    collisions = 0
                    completed = False
                    state = env._getDroneStateVector(0)
                    ryaw = yaw_from_quaternion(state[3:7])
                    explorer.reset(initial_yaw=ryaw)
                    desired_manual_yaw = ryaw
                    current_manual_yaw = ryaw
                    active_yaw_dir = 0.0
                    cv_yaw_dir = 0.0
                    env.set_target_yaw(ryaw)
                    active_body[:] = 0.0
                    cv_body_dir[:] = 0.0
                    smoothed_world_vel[:] = 0.0
                elif manual_mode:
                    now = time.time()
                    if inp.hover:
                        active_body[:] = 0.0
                        cv_body_dir[:] = 0.0
                        smoothed_world_vel[:] = 0.0
                        active_yaw_dir = 0.0
                        cv_yaw_dir = 0.0
                        desired_manual_yaw = drone_yaw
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
                            active_body[:] = inp.body_dir
                            cv_body_dir[:] = 0.0
                        elif inp.from_cv_pulse and inp.body_dir is not None:
                            cv_body_dir[:] = inp.body_dir
                            active_body[:] = inp.body_dir
                            last_cv_cmd_time = now
                        elif (now - last_cv_cmd_time) <= hold_sec and np.any(cv_body_dir):
                            active_body[:] = cv_body_dir
                        else:
                            active_body[:] = 0.0
                            cv_body_dir[:] = 0.0

                sync(vision_step, start_time, vision_dt)
            else:
                if terminated or truncated:
                    break
                if completed:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if gui:
            cv2.destroyAllWindows()
        env.close()

    if save_map_prefix is not None:
        map_png_path, map_npz_path = _save_map_snapshot(save_map_prefix)

    keyframes_exported = 0
    if exporter is not None:
        summary = exporter.finalize()
        keyframes_exported = summary.num_keyframes
        colmap_dir = summary.output_dir

    return ExploreResult(
        total_frames=total_frames,
        coverage_ratio=last_coverage,
        collisions=collisions,
        completed=completed,
        keyframes_exported=keyframes_exported,
        final_state=last_state,
        map_png_path=map_png_path,
        map_npz_path=map_npz_path,
        colmap_dir=colmap_dir,
    )
