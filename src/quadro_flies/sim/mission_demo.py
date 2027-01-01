"""Autonomous Patrol & Search/Find missions on a persistent SLAM map bundle."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pybullet as p
from gym_pybullet_drones.utils.utils import sync

from quadro_flies.control.mission_controller import (
    MissionConfig,
    MissionController,
    MissionState,
    MissionType,
)
from quadro_flies.envs.room_aviary import ArucoMarkerSpec, RoomAviary, RoomConfig
from quadro_flies.mapping.map_bundle import NamedWaypoint, SlamMapBundle
from quadro_flies.mapping.occupancy_grid import OccupancyGrid, yaw_from_quaternion
from quadro_flies.mapping.pose_graph import Pose2D, wrap_angle
from quadro_flies.mapping.relocalizer import RelocalizerConfig, VisualRelocalizer
from quadro_flies.mapping.slam_frontend import SlamConfig, VisualSlamSystem
from quadro_flies.mapping.slam_metrics import (
    SlamDriftMetrics,
    compute_slam_drift_metrics,
)
from quadro_flies.mapping.visual_odometry import VOConfig
from quadro_flies.mapping.voxel_grid import VoxelGrid
from quadro_flies.sensors.pov_camera import CameraConfig, DronePOVCamera
from quadro_flies.sim.explore_demo import make_room_config
from quadro_flies.sim.pov_demo import (
    INNER_PID_FREQ,
    PID_SUBSTEPS,
    VISION_FREQ,
    step_pid_substeps,
)
from quadro_flies.vision.aruco_detector import (
    ArucoDetection,
    ArucoTargetDetector,
    TrackedArucoTarget,
    render_aruco_overlay,
)
from quadro_flies.vision.optical_flow import (
    OpticalFlowDetector,
    classify_ground_truth_velocity,
    render_flow_overlay,
)

MISSION_WINDOW_NAME = "quadro-flies Mission Runner (POV | Saved Map)"

DEFAULT_KIDNAPPED_SPAWNS: dict[str, tuple[tuple[float, float, float], float]] = {
    "apartment": ((-1.55, -0.30, 1.0), 135.0),
    "default": ((-0.40, -0.90, 1.0), 120.0),
    "cluttered": ((-1.50, 0.40, 1.0), -65.0),
    "furniture": ((-1.30, 0.85, 1.0), -110.0),
    "multilevel": ((-1.45, -1.00, 1.0), 140.0),
}

DEFAULT_SEARCH_MARKERS: dict[str, tuple[str, tuple[float, float, float], float]] = {
    "apartment": ("study", (2.25, 1.45, 1.0), 180.0),
    "default": ("northeast", (2.20, 1.30, 1.0), 180.0),
    "cluttered": ("northeast", (2.20, 1.60, 1.0), 180.0),
    "furniture": ("east_room", (2.25, -1.10, 1.0), 180.0),
    "multilevel": ("east_high", (2.35, 1.10, 1.45), 180.0),
}

ROOM_MARKER_PLACEMENTS: dict[str, dict[str, tuple[tuple[float, float, float], float]]] = {
    "apartment": {
        "living_room": ((-0.42, -0.40, 1.0), 180.0),
        "hallway": ((0.55, 0.90, 1.0), -90.0),
        "bedroom": ((2.10, -1.35, 1.0), 180.0),
        "study": ((2.25, 1.45, 1.0), 180.0),
    },
    "default": {
        "center": ((0.95, 0.0, 1.0), 180.0),
        "northeast": ((2.20, 1.30, 1.0), 180.0),
        "southeast": ((2.20, -1.30, 1.0), 180.0),
    },
}


@dataclass(frozen=True)
class MissionResult:
    """Summary returned by :func:`run_mission_demo`."""

    mission_type: MissionType
    layout: str
    final_state: MissionState
    completed: bool
    collisions: int
    total_frames: int
    kidnapped: bool
    relocalized: bool
    relocalization_time_sec: float | None
    relocalization_pos_err_m: float | None
    relocalization_yaw_err_deg: float | None
    waypoints_visited: tuple[str, ...]
    photos_saved: tuple[Path, ...]
    found_targets: dict[int, TrackedArucoTarget]
    returned_home: bool
    home_error_m: float
    drift_metrics: SlamDriftMetrics | None
    report_json_path: Path | None
    mission_map_png_path: Path | None


def _draw_map_overlays(
    base_rgb: np.ndarray,
    bundle: SlamMapBundle,
    active_wp_name: str | None,
    visited_names: Sequence[str],
    planned_path: Sequence[tuple[float, float]],
    trail_world: Sequence[tuple[float, float]],
    gt_trail_world: Sequence[tuple[float, float]],
    found_targets: dict[int, TrackedArucoTarget],
    drone_pos: np.ndarray | None,
    drone_yaw: float,
    gt_drone_pos: np.ndarray | None,
    localized: bool,
    panel_height: int,
) -> np.ndarray:
    out = base_rgb.copy()
    canvas_w = out.shape[1]
    if bundle.voxel_grid is not None:
        map_h = int(round(panel_height * 0.68))
        x_min = bundle.voxel_grid.x_min
        y_min = bundle.voxel_grid.y_min
        span_x = bundle.voxel_grid.nx * bundle.voxel_grid.resolution
        span_y = bundle.voxel_grid.ny * bundle.voxel_grid.resolution
    else:
        map_h = out.shape[0]
        x_min = bundle.grid.x_min
        y_min = bundle.grid.y_min
        span_x = bundle.grid.nx * bundle.grid.resolution
        span_y = bundle.grid.ny * bundle.grid.resolution

    def _to_px(x: float, y: float) -> tuple[int, int]:
        px = int(round(((float(x) - x_min) / span_x) * canvas_w))
        py = int(round((1.0 - (float(y) - y_min) / span_y) * map_h))
        return px, py

    if len(gt_trail_world) >= 2:
        pts = np.array([_to_px(x, y) for x, y in gt_trail_world], dtype=np.int32)
        cv2.polylines(out, [pts], False, (45, 115, 230), 2, cv2.LINE_AA)
    if len(trail_world) >= 2:
        t_col = (235, 115, 25) if len(gt_trail_world) >= 2 else (45, 115, 230)
        pts = np.array([_to_px(x, y) for x, y in trail_world], dtype=np.int32)
        cv2.polylines(out, [pts], False, t_col, 2, cv2.LINE_AA)
    if len(planned_path) >= 2:
        pts = np.array([_to_px(x, y) for x, y in planned_path], dtype=np.int32)
        cv2.polylines(out, [pts], False, (35, 185, 75), 2, cv2.LINE_AA)

    visited_set = set(visited_names)
    for name, wp in bundle.named_waypoints.items():
        if name == "home":
            continue
        p_px = _to_px(wp.xyz[0], wp.xyz[1])
        if name in visited_set:
            col = (40, 200, 95)
        elif name == active_wp_name:
            col = (250, 200, 35)
        else:
            col = (150, 158, 170)
        cv2.circle(out, p_px, 6, col, -1, cv2.LINE_AA)
        cv2.circle(out, p_px, 6, (25, 25, 25), 1, cv2.LINE_AA)
        cv2.putText(
            out,
            name,
            (p_px[0] + 8, p_px[1] + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (20, 22, 28),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            name,
            (p_px[0] + 8, p_px[1] + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )

    for mid, tgt in found_targets.items():
        tp = _to_px(tgt.world_xyz[0], tgt.world_xyz[1])
        cv2.drawMarker(out, tp, (220, 45, 220), cv2.MARKER_STAR, 14, 2)
        cv2.putText(
            out,
            f"ID:{mid}",
            (tp[0] + 8, tp[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (245, 110, 245),
            1,
            cv2.LINE_AA,
        )

    if localized and drone_pos is not None:
        dp = _to_px(float(drone_pos[0]), float(drone_pos[1]))
        tip = _to_px(
            float(drone_pos[0]) + 0.35 * math.cos(drone_yaw),
            float(drone_pos[1]) + 0.35 * math.sin(drone_yaw),
        )
        cv2.arrowedLine(out, dp, tip, (250, 200, 30), 2, tipLength=0.45)
        cv2.circle(out, dp, 5, (250, 200, 30), -1, cv2.LINE_AA)

    if gt_drone_pos is not None:
        gp = _to_px(float(gt_drone_pos[0]), float(gt_drone_pos[1]))
        cv2.circle(out, gp, 6, (45, 115, 230), 2, cv2.LINE_AA)

    return out


def render_mission_dashboard(
    pov_rgb: np.ndarray,
    estimate,
    gt_direction,
    display_flow: np.ndarray,
    aruco_detections: Sequence[ArucoDetection],
    bundle: SlamMapBundle,
    state_label: str,
    active_wp_name: str | None,
    visited_names: Sequence[str],
    planned_path: Sequence[tuple[float, float]],
    planned_path_3d: Sequence[tuple[float, float, float]],
    trail_world: Sequence[tuple[float, float]],
    gt_trail_world: Sequence[tuple[float, float]],
    found_targets: dict[int, TrackedArucoTarget],
    drone_pos: np.ndarray | None,
    drone_yaw: float,
    gt_drone_pos: np.ndarray | None,
    localized: bool,
    mission_type: MissionType,
    pose_source: str,
    ahead_depth_m: float,
    panel_height: int = 480,
) -> np.ndarray:
    """Compose side-by-side mission dashboard: POV + ArUco | Saved Map."""
    left_raw = render_flow_overlay(
        pov_rgb,
        estimate,
        gt_direction=gt_direction,
        display_flow=display_flow,
    )
    if aruco_detections:
        left_raw = render_aruco_overlay(left_raw, aruco_detections)
    lh, lw = left_raw.shape[:2]
    left_w = max(1, int(round(lw * (panel_height / float(lh)))))
    left = cv2.resize(left_raw, (left_w, panel_height), interpolation=cv2.INTER_LINEAR)

    home_xy = (float(bundle.home_xyz[0]), float(bundle.home_xyz[1]))
    if bundle.voxel_grid is not None:
        base_right = bundle.voxel_grid.render_slice_map(
            drone_pos=drone_pos if localized else None,
            drone_yaw=drone_yaw,
            planned_path_3d=planned_path_3d,
            home_pos=home_xy,
            size_px=panel_height,
        )
    else:
        base_right = bundle.grid.render_map(
            home_pos=home_xy,
            size_px=panel_height,
        )

    right = _draw_map_overlays(
        base_rgb=base_right,
        bundle=bundle,
        active_wp_name=active_wp_name,
        visited_names=visited_names,
        planned_path=planned_path,
        trail_world=trail_world,
        gt_trail_world=gt_trail_world,
        found_targets=found_targets,
        drone_pos=drone_pos,
        drone_yaw=drone_yaw,
        gt_drone_pos=gt_drone_pos,
        localized=localized,
        panel_height=panel_height,
    )

    body = np.hstack([left, right])
    total_w = body.shape[1]
    header = np.full((34, total_w, 3), (28, 32, 38), dtype=np.uint8)
    wp_txt = active_wp_name or "-"
    loc_txt = "LOCKED" if localized else "SEARCHING"
    header_txt = (
        f"Mission: {mission_type.value.upper()} [{pose_source.upper()}] | "
        f"State: {state_label} | Loc: {loc_txt} | WP: {wp_txt} | "
        f"Ahead: {ahead_depth_m:4.2f}m | Targets: {len(found_targets)}"
    )
    cv2.putText(
        header,
        header_txt,
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )
    footer = np.full((28, total_w, 3), (28, 32, 38), dtype=np.uint8)
    cv2.putText(
        footer,
        "Q/Esc: Quit | Saved map loaded (zero-ML visual relocalization + ArUco)",
        (12, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (200, 208, 218),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([header, body, footer])


def _resolve_search_markers(
    layout: str,
    target_ids: Sequence[int],
    target_room: str | None,
) -> list[ArucoMarkerSpec]:
    markers: list[ArucoMarkerSpec] = []
    layout_rooms = ROOM_MARKER_PLACEMENTS.get(layout, {})
    default_room, default_pos, default_yaw = DEFAULT_SEARCH_MARKERS.get(
        layout,
        ("target", (1.2, 0.0, 1.0), 180.0),
    )
    room_key = target_room if target_room in layout_rooms else default_room
    for idx, mid in enumerate(target_ids):
        if room_key in layout_rooms and idx == 0:
            pos, yaw_deg = layout_rooms[room_key]
        else:
            pos, yaw_deg = default_pos, default_yaw
        markers.append(
            ArucoMarkerSpec(
                marker_id=int(mid),
                position=pos,
                yaw_deg=yaw_deg,
                size_m=0.42,
                label=room_key,
            )
        )
    return markers


def run_mission_demo(
    map_bundle_dir: str | Path,
    mission_type: str | MissionType = MissionType.PATROL,
    gui: bool = True,
    duration_sec: float = 95.0,
    speed_scale: float = 0.80,
    width: int = 240,
    height: int = 180,
    waypoint_names: Sequence[str] | None = None,
    target_ids: Sequence[int] = (7,),
    target_room: str | None = None,
    kidnapped: bool = False,
    spawn_xyz: tuple[float, float, float] | None = None,
    spawn_yaw_deg: float | None = None,
    pose_source: str = "slam",
    enable_rth: bool = True,
    output_dir: str | Path | None = None,
    wait_on_finish: bool = True,
    relocalizer_config: RelocalizerConfig | None = None,
    min_target_confirmations: int = 2,
) -> MissionResult:
    """Load a saved :class:`SlamMapBundle` and execute an autonomous mission."""
    m_type = MissionType(mission_type)
    if pose_source not in ("slam", "gt"):
        raise ValueError(f"Unknown pose_source {pose_source!r}; expected 'slam' or 'gt'.")

    bundle = SlamMapBundle.load(map_bundle_dir)
    speed_scale = float(np.clip(speed_scale, 0.1, 1.0))
    out_root = Path(output_dir) if output_dir is not None else None
    photos_dir: Path | None = None
    if out_root is not None:
        out_root.mkdir(parents=True, exist_ok=True)
        photos_dir = out_root / "photos"
        photos_dir.mkdir(parents=True, exist_ok=True)

    # Resolve ordered waypoint list (exclude 'home' unless explicitly requested).
    selected_wps: list[NamedWaypoint] = []
    if waypoint_names:
        for name in waypoint_names:
            if name in bundle.named_waypoints:
                selected_wps.append(bundle.named_waypoints[name])
    else:
        selected_wps = [
            wp for name, wp in bundle.named_waypoints.items() if name != "home"
        ]

    # Build RoomConfig matching the saved layout.
    episode_len_sec = 3600.0 if (gui and wait_on_finish) else max(60.0, duration_sec + 20.0)
    base_room = make_room_config(layout=bundle.layout, episode_len_sec=episode_len_sec)
    if kidnapped:
        def_xyz, def_yaw_deg = DEFAULT_KIDNAPPED_SPAWNS.get(
            bundle.layout,
            (base_room.start_xyz, 120.0),
        )
        eff_start_xyz = def_xyz if spawn_xyz is None else spawn_xyz
        eff_start_yaw = math.radians(def_yaw_deg if spawn_yaw_deg is None else spawn_yaw_deg)
    else:
        eff_start_xyz = bundle.home_xyz if spawn_xyz is None else spawn_xyz
        eff_start_yaw = math.radians(0.0 if spawn_yaw_deg is None else spawn_yaw_deg)

    aruco_markers: tuple[ArucoMarkerSpec, ...] = ()
    if m_type == MissionType.SEARCH:
        aruco_markers = tuple(
            _resolve_search_markers(bundle.layout, target_ids=target_ids, target_room=target_room)
        )

    room_cfg = RoomConfig(
        x_bounds=base_room.x_bounds,
        y_bounds=base_room.y_bounds,
        z_bounds=base_room.z_bounds,
        start_xyz=eff_start_xyz,
        start_yaw_rad=eff_start_yaw,
        goal_xyz=base_room.goal_xyz,
        goal_radius=base_room.goal_radius,
        terminate_on_goal=False,
        episode_len_sec=episode_len_sec,
        include_walls=base_room.include_walls,
        wall_thickness=base_room.wall_thickness,
        enable_textures=base_room.enable_textures,
        hold_yaw=True,
        show_home_pad=True,
        home_pad_radius=base_room.home_pad_radius,
        obstacles=base_room.obstacles,
        aruco_markers=aruco_markers,
    )

    cam_cfg = CameraConfig(width=width, height=height, stabilize_horizon=True)
    camera = DronePOVCamera(config=cam_cfg)
    flow_detector = OpticalFlowDetector()
    aruco_detector = ArucoTargetDetector()
    relocalizer = VisualRelocalizer(bundle=bundle, config=relocalizer_config)

    slam: VisualSlamSystem | None = None
    if pose_source == "slam":
        slam = VisualSlamSystem(
            config=SlamConfig(
                enable_loop_closure=False,
                vo_config=VOConfig(camera_offset_body=cam_cfg.offset_body),
                grid_config=bundle.grid.config,
            )
        )

    use_3d = bundle.voxel_grid is not None
    controller = MissionController(
        config=MissionConfig(
            mission_type=m_type,
            cruise_z_m=float(bundle.home_xyz[2]),
            cruise_speed_scale=speed_scale,
            robot_radius_m=(0.26 if use_3d else 0.28),
            robot_radius_z_m=0.30,
            enable_return_to_home=enable_rth,
            stop_on_find=(m_type == MissionType.SEARCH),
        )
    )

    need_reloc = bool(kidnapped and pose_source == "slam")
    env = RoomAviary(gui=gui, ctrl_freq=INNER_PID_FREQ, config=room_cfg)
    vision_dt = 1.0 / float(VISION_FREQ)
    max_vision_steps = max(1, int(round(duration_sec * VISION_FREQ)))

    total_frames = 0
    collisions = 0
    completed = False
    relocalized = not need_reloc
    reloc_time_sec: float | None = None if need_reloc else 0.0
    reloc_pos_err_m: float | None = None
    reloc_yaw_err_deg: float | None = None
    photos_saved: list[Path] = []
    target_photo_saved = False
    trail: list[tuple[float, float]] = []
    gt_trail: list[tuple[float, float]] = []
    est_history: list[tuple[float, float, float]] = []
    gt_history: list[tuple[float, float, float]] = []
    last_state = MissionState.RELOCALIZE if need_reloc else MissionState.PLAN_WAYPOINT
    last_gt_pos = np.array(eff_start_xyz, dtype=np.float64)
    grid: OccupancyGrid = bundle.grid
    voxel_grid: VoxelGrid | None = bundle.voxel_grid
    active_wp_name: str | None = None
    planned_path: tuple[tuple[float, float], ...] = ()
    planned_path_3d: tuple[tuple[float, float, float], ...] = ()
    last_est_pos: np.ndarray | None = None if need_reloc else np.array(eff_start_xyz, dtype=float)
    last_est_yaw = 0.0 if need_reloc else eff_start_yaw
    reloc_local_yaw = 0.0

    try:
        env.reset(seed=42)
        flow_detector.reset()
        aruco_detector.reset()
        relocalizer.reset()
        state = env._getDroneStateVector(0)
        init_gt_pos = state[0:3].copy()
        init_gt_yaw = yaw_from_quaternion(state[3:7])
        last_gt_pos = init_gt_pos.copy()
        prev_gt_yaw = init_gt_yaw
        if slam is not None and not need_reloc:
            slam.reset(initial_pos=init_gt_pos, initial_yaw=init_gt_yaw)
        controller.reset(
            waypoints=selected_wps,
            home_xyz=bundle.home_xyz,
            initial_yaw=(0.0 if need_reloc else init_gt_yaw),
            need_relocalization=need_reloc,
        )
        env.set_target_yaw(init_gt_yaw)

        display_flow: np.ndarray | None = None
        start_time = time.time()
        vision_step = 0
        in_collision_prev = False
        quit_requested = False

        while not quit_requested:
            if gui and not p.isConnected(env.CLIENT):
                break
            if not gui and vision_step >= max_vision_steps:
                break
            if gui and not wait_on_finish and vision_step >= max_vision_steps:
                break

            now_sec = vision_step * vision_dt
            state = env._getDroneStateVector(0)
            gt_pos = state[0:3]
            gt_quat = state[3:7]
            gt_yaw = yaw_from_quaternion(gt_quat)
            last_gt_pos = gt_pos.copy()
            imu_dyaw = 0.0 if vision_step == 0 else wrap_angle(gt_yaw - prev_gt_yaw)
            prev_gt_yaw = gt_yaw

            frame = camera.capture(
                physics_client_id=env.CLIENT,
                drone_pos=gt_pos,
                drone_quat=gt_quat,
                timestamp_sec=now_sec,
                use_hardware_opengl=False,
            )

            # Localization step: kidnapped relocalization vs VO + periodic map anchor.
            if need_reloc and not relocalized:
                reloc_local_yaw = wrap_angle(reloc_local_yaw + imu_dyaw)
                run_match = (vision_step % 2 == 0)
                rel_res = relocalizer.update_kidnapped(
                    rgb=frame.rgb,
                    depth_m=frame.depth_m,
                    intrinsics=frame.intrinsics,
                    baro_z=float(gt_pos[2]),
                    imu_delta_yaw=imu_dyaw,
                    timestamp_sec=now_sec,
                    run_matching=run_match,
                )
                if rel_res.localized and rel_res.pose is not None:
                    relocalized = True
                    reloc_time_sec = now_sec
                    rec_pos = np.array(
                        [rel_res.pose.x, rel_res.pose.y, float(gt_pos[2])],
                        dtype=np.float64,
                    )
                    rec_yaw = rel_res.pose.yaw
                    reloc_pos_err_m = math.hypot(
                        float(rec_pos[0] - gt_pos[0]),
                        float(rec_pos[1] - gt_pos[1]),
                    )
                    reloc_yaw_err_deg = math.degrees(abs(wrap_angle(rec_yaw - gt_yaw)))
                    if slam is not None:
                        slam.reset(initial_pos=rec_pos, initial_yaw=rec_yaw)
                        slam_res = slam.step(
                            rgb=frame.rgb,
                            depth_m=frame.depth_m,
                            intrinsics=frame.intrinsics,
                            imu_delta_yaw=0.0,
                            baro_z=float(gt_pos[2]),
                            timestamp_sec=now_sec,
                            pitch_deg=camera.config.pitch_deg,
                        )
                        est_pos = slam_res.drone_pos
                        est_yaw = slam_res.drone_yaw
                        est_cam_pos = slam_res.camera_pos
                        est_cam_quat = slam_res.camera_quat
                    else:
                        est_pos = rec_pos
                        est_yaw = rec_yaw
                        est_cam_pos = frame.camera_pos
                        est_cam_quat = frame.camera_quat
                    last_est_pos = est_pos.copy()
                    last_est_yaw = est_yaw
                    controller.notify_relocalized(est_yaw)
                else:
                    est_pos = np.array([0.0, 0.0, float(gt_pos[2])], dtype=np.float64)
                    est_yaw = reloc_local_yaw
                    est_cam_pos = frame.camera_pos
                    est_cam_quat = frame.camera_quat
            elif slam is not None:
                slam_res = slam.step(
                    rgb=frame.rgb,
                    depth_m=frame.depth_m,
                    intrinsics=frame.intrinsics,
                    imu_delta_yaw=imu_dyaw,
                    baro_z=float(gt_pos[2]),
                    timestamp_sec=now_sec,
                    pitch_deg=camera.config.pitch_deg,
                )
                est_pos = slam_res.drone_pos
                est_yaw = slam_res.drone_yaw
                est_cam_pos = slam_res.camera_pos
                est_cam_quat = slam_res.camera_quat
                if vision_step % 12 == 0:
                    anchor = relocalizer.try_map_anchor(
                        rgb=frame.rgb,
                        depth_m=frame.depth_m,
                        intrinsics=frame.intrinsics,
                        baro_z=float(gt_pos[2]),
                        current_pose=Pose2D(float(est_pos[0]), float(est_pos[1]), float(est_yaw)),
                        timestamp_sec=now_sec,
                    )
                    if anchor is not None:
                        alpha_xy = 0.40
                        alpha_yaw = 0.15
                        bx = (1.0 - alpha_xy) * float(est_pos[0]) + alpha_xy * anchor.pose.x
                        by = (1.0 - alpha_xy) * float(est_pos[1]) + alpha_xy * anchor.pose.y
                        byaw = wrap_angle(
                            float(est_yaw)
                            + alpha_yaw * wrap_angle(anchor.pose.yaw - float(est_yaw))
                        )
                        slam.vo.apply_pose_correction(bx, by, byaw)
                        est_pos = np.array([bx, by, float(gt_pos[2])], dtype=np.float64)
                        est_yaw = byaw
                last_est_pos = est_pos.copy()
                last_est_yaw = est_yaw
            else:
                est_pos = gt_pos.copy()
                est_yaw = gt_yaw
                est_cam_pos = frame.camera_pos
                est_cam_quat = frame.camera_quat
                last_est_pos = est_pos.copy()
                last_est_yaw = est_yaw

            if relocalized:
                est_history.append((float(est_pos[0]), float(est_pos[1]), float(est_yaw)))
                gt_history.append((float(gt_pos[0]), float(gt_pos[1]), float(gt_yaw)))
                if not trail or math.hypot(
                    float(est_pos[0]) - trail[-1][0],
                    float(est_pos[1]) - trail[-1][1],
                ) >= 0.08:
                    trail.append((float(est_pos[0]), float(est_pos[1])))
                if not gt_trail or math.hypot(
                    float(gt_pos[0]) - gt_trail[-1][0],
                    float(gt_pos[1]) - gt_trail[-1][1],
                ) >= 0.08:
                    gt_trail.append((float(gt_pos[0]), float(gt_pos[1])))

            # ArUco target detection in Search mode (using estimated camera pose).
            aruco_dets: list[ArucoDetection] = []
            if m_type == MissionType.SEARCH and relocalized:
                aruco_dets = aruco_detector.detect(
                    rgb=frame.rgb,
                    depth_m=frame.depth_m,
                    intrinsics=frame.intrinsics,
                    camera_pos=est_cam_pos,
                    camera_quat=est_cam_quat,
                    pitch_deg=camera.config.pitch_deg,
                    timestamp_sec=now_sec,
                    target_ids=target_ids,
                )
                confirmed = aruco_detector.confirmed_targets(min_sightings=min_target_confirmations)
                if all(int(tid) in confirmed for tid in target_ids):
                    if not target_photo_saved and photos_dir is not None and aruco_dets:
                        ann = render_aruco_overlay(frame.rgb, aruco_dets)
                        p_path = photos_dir / f"target_{aruco_dets[0].marker_id}.png"
                        cv2.imwrite(str(p_path), cv2.cvtColor(ann, cv2.COLOR_RGB2BGR))
                        photos_saved.append(p_path)
                        target_photo_saved = True
                    controller.notify_targets_found()

            flow_est = flow_detector.update(
                frame.rgb,
                camera_quat=frame.camera_quat,
                intrinsics=frame.intrinsics,
            )
            if display_flow is None or display_flow.shape != flow_est.flow_xy.shape:
                display_flow = flow_est.flow_xy.copy()
            else:
                display_flow = 0.35 * flow_est.flow_xy + 0.65 * display_flow

            cmd = controller.step(
                frame=frame,
                drone_pos=est_pos,
                drone_yaw=est_yaw,
                grid=grid,
                dt=vision_dt,
                voxel_grid=voxel_grid,
            )
            if cmd.capture_photo_tag and photos_dir is not None:
                p_path = photos_dir / f"{cmd.capture_photo_tag}.png"
                cv2.imwrite(str(p_path), cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))
                photos_saved.append(p_path)

            if need_reloc and not relocalized:
                # During blind relocalization, rotate relative to current body yaw.
                action = cmd.action
                env.set_target_yaw(wrap_angle(gt_yaw + wrap_angle(cmd.target_yaw - est_yaw)))
            elif slam is not None:
                yaw_diff = wrap_angle(gt_yaw - est_yaw)
                c_d, s_d = math.cos(yaw_diff), math.sin(yaw_diff)
                vx_e, vy_e = float(cmd.action[0, 0]), float(cmd.action[0, 1])
                action = cmd.action.copy()
                action[0, 0] = c_d * vx_e - s_d * vy_e
                action[0, 1] = s_d * vx_e + c_d * vy_e
                env.set_target_yaw(wrap_angle(gt_yaw + wrap_angle(cmd.target_yaw - est_yaw)))
            else:
                action = cmd.action
                env.set_target_yaw(cmd.target_yaw)

            active_wp_name = cmd.active_waypoint_name
            planned_path = cmd.active_path
            planned_path_3d = cmd.active_path_3d
            last_state = cmd.state
            if cmd.state == MissionState.COMPLETE:
                completed = True

            terminated, truncated = step_pid_substeps(env, action, PID_SUBSTEPS)
            in_collision = env._has_collision()
            if in_collision and not in_collision_prev:
                collisions += 1
            in_collision_prev = in_collision

            total_frames += 1
            vision_step += 1

            if gui:
                gt_dir = classify_ground_truth_velocity(state[10:13], frame.camera_quat)
                dash = render_mission_dashboard(
                    pov_rgb=frame.rgb,
                    estimate=flow_est,
                    gt_direction=gt_dir,
                    display_flow=display_flow,
                    aruco_detections=aruco_dets,
                    bundle=bundle,
                    state_label=last_state.value,
                    active_wp_name=active_wp_name,
                    visited_names=controller.waypoints_visited,
                    planned_path=planned_path,
                    planned_path_3d=planned_path_3d,
                    trail_world=trail,
                    gt_trail_world=gt_trail,
                    found_targets=aruco_detector.tracked_targets,
                    drone_pos=last_est_pos,
                    drone_yaw=last_est_yaw,
                    gt_drone_pos=gt_pos,
                    localized=relocalized,
                    mission_type=m_type,
                    pose_source=pose_source,
                    ahead_depth_m=cmd.min_depth_ahead_m,
                )
                cv2.imshow(MISSION_WINDOW_NAME, cv2.cvtColor(dash, cv2.COLOR_RGB2BGR))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or not p.isConnected(env.CLIENT):
                    quit_requested = True
                elif (
                    vision_step > 1
                    and cv2.getWindowProperty(MISSION_WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
                ):
                    quit_requested = True
                sync(vision_step, start_time, vision_dt)
            else:
                if terminated or truncated or completed or last_state == MissionState.FAILED:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if gui:
            cv2.destroyAllWindows()
        env.close()

    drift_metrics: SlamDriftMetrics | None = None
    if pose_source == "slam" and est_history and gt_history:
        drift_metrics = compute_slam_drift_metrics(
            est_xyyaw=np.asarray(est_history, dtype=np.float64),
            gt_xyyaw=np.asarray(gt_history, dtype=np.float64),
            rpe_delta=15,
            num_keyframes=len(bundle.keyframes),
            num_loop_closures=0,
        )

    home_error_m = math.hypot(
        float(last_gt_pos[0]) - float(bundle.home_xyz[0]),
        float(last_gt_pos[1]) - float(bundle.home_xyz[1]),
    )
    found_targets = dict(aruco_detector.tracked_targets)

    report_json_path: Path | None = None
    mission_map_png_path: Path | None = None
    if out_root is not None:
        home_xy = (float(bundle.home_xyz[0]), float(bundle.home_xyz[1]))
        if bundle.voxel_grid is not None:
            base_map = bundle.voxel_grid.render_slice_map(
                drone_pos=last_est_pos,
                drone_yaw=last_est_yaw,
                home_pos=home_xy,
                size_px=560,
            )
        else:
            base_map = bundle.grid.render_map(home_pos=home_xy, size_px=560)
        final_map = _draw_map_overlays(
            base_rgb=base_map,
            bundle=bundle,
            active_wp_name=None,
            visited_names=controller.waypoints_visited,
            planned_path=(),
            trail_world=trail,
            gt_trail_world=gt_trail,
            found_targets=found_targets,
            drone_pos=last_est_pos,
            drone_yaw=last_est_yaw,
            gt_drone_pos=last_gt_pos,
            localized=relocalized,
            panel_height=560,
        )
        mission_map_png_path = out_root / "mission_map.png"
        cv2.imwrite(str(mission_map_png_path), cv2.cvtColor(final_map, cv2.COLOR_RGB2BGR))

        report = {
            "mission_type": m_type.value,
            "layout": bundle.layout,
            "final_state": last_state.value,
            "completed": completed,
            "collisions": collisions,
            "total_frames": total_frames,
            "kidnapped": kidnapped,
            "relocalized": relocalized,
            "relocalization_time_sec": reloc_time_sec,
            "relocalization_pos_err_m": reloc_pos_err_m,
            "relocalization_yaw_err_deg": reloc_yaw_err_deg,
            "waypoints_visited": list(controller.waypoints_visited),
            "photos_saved": [str(pth) for pth in photos_saved],
            "found_targets": {
                str(mid): {
                    "marker_id": tgt.marker_id,
                    "world_xyz": list(tgt.world_xyz),
                    "sightings": tgt.sightings,
                    "first_seen_sec": tgt.first_seen_sec,
                    "best_depth_m": tgt.best_depth_m,
                }
                for mid, tgt in found_targets.items()
            },
            "returned_home": bool(controller.docked_home),
            "home_error_m": home_error_m,
            "ate_rmse_m": None if drift_metrics is None else drift_metrics.ate_rmse_m,
        }
        report_json_path = out_root / "mission_report.json"
        report_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return MissionResult(
        mission_type=m_type,
        layout=bundle.layout,
        final_state=last_state,
        completed=completed,
        collisions=collisions,
        total_frames=total_frames,
        kidnapped=kidnapped,
        relocalized=relocalized,
        relocalization_time_sec=reloc_time_sec,
        relocalization_pos_err_m=reloc_pos_err_m,
        relocalization_yaw_err_deg=reloc_yaw_err_deg,
        waypoints_visited=tuple(controller.waypoints_visited),
        photos_saved=tuple(photos_saved),
        found_targets=found_targets,
        returned_home=bool(controller.docked_home),
        home_error_m=home_error_m,
        drift_metrics=drift_metrics,
        report_json_path=report_json_path,
        mission_map_png_path=mission_map_png_path,
    )
