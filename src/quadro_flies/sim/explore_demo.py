"""Autonomous robot-vacuum SLAM mapping and COLMAP export runner."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pybullet as p
from gym_pybullet_drones.utils.utils import sync

from quadro_flies.control.battery import BatteryConfig, BatteryMonitor
from quadro_flies.control.trajectory import TrajectoryMetrics, compute_trajectory_metrics
from quadro_flies.control.vacuum_explorer import (
    ExplorerConfig,
    ExplorerState,
    VacuumExplorer,
)
from quadro_flies.envs.room_aviary import (
    DynamicObstacleSpec,
    ObstacleBox,
    RoomAviary,
    RoomConfig,
)
from quadro_flies.mapping.colmap_export import ColmapExportConfig, ColmapExporter
from quadro_flies.mapping.ekf import DroneStateEKF, EKFConfig
from quadro_flies.mapping.map_bundle import (
    DEFAULT_LAYOUT_WAYPOINTS,
    NamedWaypoint,
    SavedKeyframe,
    SlamMapBundle,
    build_saved_keyframes_from_slam,
)
from quadro_flies.mapping.occupancy_grid import (
    FrontierCluster,
    OccupancyGrid,
    OccupancyGridConfig,
    yaw_from_quaternion,
)
from quadro_flies.mapping.pose_graph import Pose2D, wrap_angle
from quadro_flies.mapping.slam_frontend import SlamConfig, VisualSlamSystem
from quadro_flies.mapping.slam_metrics import (
    SlamDriftMetrics,
    compute_slam_drift_metrics,
    render_slam_drift_plot,
)
from quadro_flies.mapping.visual_odometry import (
    VOConfig,
    _euler_to_quat_xyzw,
    _euler_to_rot_matrix,
)
from quadro_flies.mapping.voxel_grid import (
    FrontierCluster3D,
    VoxelGrid,
    VoxelGridConfig,
)
from quadro_flies.sensors.noise_models import SensorNoiseConfig, SensorNoiseModel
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
    pose_source: str = "slam"
    drift_metrics: SlamDriftMetrics | None = None
    slam_keyframes: int = 0
    loop_closures: int = 0
    trajectory_png_path: Path | None = None
    returned_home: bool = False
    home_error_m: float | None = None
    max_flight_z_m: float = 0.0
    low_obstacle_cells: int = 0
    voxel_occupied_count: int = 0
    min_flight_z_m: float = 0.0
    voxel_ply_path: Path | None = None
    voxel_iso_png_path: Path | None = None
    bundle_dir: Path | None = None
    battery_remaining_pct: float = 100.0
    low_battery_rth_triggered: bool = False
    ekf_enabled: bool = False
    ekf_final_gyro_bias_deg_s: float = 0.0
    trajectory_metrics: TrajectoryMetrics | None = None


def make_dynamic_obstacles(layout: str) -> tuple[DynamicObstacleSpec, ...]:
    """Return obstacle-free kinematic patrol specs for the requested room preset."""
    if layout == "default":
        return (
            DynamicObstacleSpec(
                name="walker",
                waypoints=((0.10, -1.55, 0.80), (0.10, 1.55, 0.80)),
                half_extents=(0.14, 0.14, 0.80),
                speed_m_s=0.38,
            ),
        )
    if layout == "apartment":
        return (
            DynamicObstacleSpec(
                name="hallway_walker",
                waypoints=((0.60, -1.45, 0.80), (0.60, 1.45, 0.80)),
                half_extents=(0.14, 0.14, 0.80),
                speed_m_s=0.40,
            ),
        )
    if layout == "furniture":
        return (
            DynamicObstacleSpec(
                name="west_walker",
                waypoints=((-0.95, -1.45, 0.80), (-0.95, 1.45, 0.80)),
                half_extents=(0.14, 0.14, 0.80),
                speed_m_s=0.38,
            ),
        )
    if layout == "cluttered":
        return (
            DynamicObstacleSpec(
                name="corridor_walker",
                waypoints=((0.28, -1.45, 0.80), (0.28, 1.45, 0.80)),
                half_extents=(0.14, 0.14, 0.80),
                speed_m_s=0.38,
            ),
        )
    if layout == "multilevel":
        return (
            DynamicObstacleSpec(
                name="west_walker",
                waypoints=((-0.80, -1.35, 0.80), (-0.80, 1.35, 0.80)),
                half_extents=(0.14, 0.14, 0.80),
                speed_m_s=0.38,
            ),
        )
    return ()


def make_room_config(
    layout: str,
    episode_len_sec: float,
    dynamic_obstacles: bool = False,
) -> RoomConfig:
    """Build a preset :class:`RoomConfig` for autonomous SLAM exploration."""
    dyn_obs = make_dynamic_obstacles(layout) if dynamic_obstacles else ()
    if layout == "default":
        return RoomConfig(
            start_xyz=(-1.2, 0.0, 1.0),
            goal_xyz=(2.2, 2.2, 2.2),
            terminate_on_goal=False,
            episode_len_sec=episode_len_sec,
            include_walls=True,
            enable_textures=True,
            show_home_pad=True,
            dynamic_obstacles=dyn_obs,
        )
    if layout == "cluttered":
        return RoomConfig(
            start_xyz=(-1.6, -1.2, 1.0),
            goal_xyz=(2.2, 2.2, 2.2),
            terminate_on_goal=False,
            episode_len_sec=episode_len_sec,
            include_walls=True,
            enable_textures=True,
            show_home_pad=True,
            obstacles=(
                ObstacleBox(position=(-0.3, 0.5, 1.0), half_extents=(0.15, 0.85, 1.0)),
                ObstacleBox(position=(0.9, -0.6, 1.0), half_extents=(0.22, 0.22, 1.0)),
                ObstacleBox(position=(-0.9, 1.1, 1.0), half_extents=(0.18, 0.18, 1.0)),
                ObstacleBox(position=(1.2, 1.1, 1.0), half_extents=(0.20, 0.20, 1.0)),
            ),
            dynamic_obstacles=dyn_obs,
        )
    if layout == "furniture":
        return RoomConfig(
            start_xyz=(-1.6, 0.0, 1.0),
            goal_xyz=(2.2, 2.2, 2.2),
            terminate_on_goal=False,
            episode_len_sec=episode_len_sec,
            include_walls=True,
            enable_textures=True,
            show_home_pad=True,
            obstacles=(
                # Full-height North and South dividing walls leaving a 2.0 m central gap.
                ObstacleBox(position=(0.0, 1.75, 1.25), half_extents=(0.18, 0.75, 1.25)),
                ObstacleBox(position=(0.0, -1.75, 1.25), half_extents=(0.18, 0.75, 1.25)),
                # Low coffee-table barrier (0.55 m) blocking flat 2D navigation.
                ObstacleBox(position=(0.0, 0.0, 0.275), half_extents=(0.30, 1.00, 0.275)),
                # Medium desk (0.88 m) in the East half requiring automatic altitude climb.
                ObstacleBox(position=(1.25, 0.10, 0.44), half_extents=(0.35, 0.55, 0.44)),
            ),
            dynamic_obstacles=dyn_obs,
        )
    if layout == "apartment":
        return RoomConfig(
            x_bounds=(-3.5, 3.5),
            y_bounds=(-2.5, 2.5),
            start_xyz=(-2.4, -1.1, 1.0),
            goal_xyz=(3.2, 2.2, 2.2),
            terminate_on_goal=False,
            episode_len_sec=episode_len_sec,
            include_walls=True,
            enable_textures=True,
            show_home_pad=True,
            obstacles=(
                # Central divider at x=-0.20 with a 1.30 m doorway (y in [-0.65, +0.65]).
                ObstacleBox(position=(-0.20, 1.575, 1.25), half_extents=(0.08, 0.925, 1.25)),
                ObstacleBox(position=(-0.20, -1.575, 1.25), half_extents=(0.08, 0.925, 1.25)),
                # East room divider separating SE Bedroom and NE Study with a 1.37 m hallway.
                ObstacleBox(position=(2.375, 0.15, 1.25), half_extents=(1.125, 0.08, 1.25)),
                # Low furniture across all three rooms.
                ObstacleBox(position=(-1.80, 0.55, 0.27), half_extents=(0.45, 0.35, 0.27)),
                ObstacleBox(position=(-2.50, 1.55, 0.24), half_extents=(0.35, 0.25, 0.24)),
                ObstacleBox(position=(2.35, -1.35, 0.30), half_extents=(0.55, 0.45, 0.30)),
                ObstacleBox(position=(2.40, 1.45, 0.42), half_extents=(0.45, 0.35, 0.42)),
            ),
            dynamic_obstacles=dyn_obs,
        )
    if layout == "multilevel":
        return RoomConfig(
            x_bounds=(-3.0, 3.0),
            y_bounds=(-2.5, 2.5),
            z_bounds=(0.0, 2.5),
            start_xyz=(-2.0, -1.0, 1.0),
            goal_xyz=(2.4, 1.6, 1.5),
            terminate_on_goal=False,
            episode_len_sec=episode_len_sec,
            include_walls=True,
            enable_textures=True,
            show_home_pad=True,
            obstacles=(
                # Partition wall along x = 0.0: solid pillars flanking two 3D portals.
                ObstacleBox(position=(0.0, -2.125, 1.25), half_extents=(0.10, 0.375, 1.25)),
                ObstacleBox(position=(0.0, 0.0, 1.25), half_extents=(0.10, 0.45, 1.25)),
                ObstacleBox(position=(0.0, 2.125, 1.25), half_extents=(0.10, 0.375, 1.25)),
                # South Archway (y in [-1.75, -0.45], open z in [0.0, 1.10]): overhead lintel.
                ObstacleBox(position=(0.0, -1.10, 1.80), half_extents=(0.10, 0.65, 0.70)),
                # North Elevated Window (y in [+0.45, +1.75], open z in [1.05, 2.05]): sill+lintel.
                ObstacleBox(position=(0.0, 1.10, 0.525), half_extents=(0.10, 0.65, 0.525)),
                ObstacleBox(position=(0.0, 1.10, 2.275), half_extents=(0.10, 0.65, 0.225)),
                # West low coffee table (0.65 m).
                ObstacleBox(position=(-1.60, 1.05, 0.325), half_extents=(0.40, 0.35, 0.325)),
                # East floating overhang shelf (z in [1.15, 1.35]) open above and below.
                ObstacleBox(position=(2.55, 0.0, 1.25), half_extents=(0.45, 0.60, 0.10)),
                # East low workbench (0.60 m).
                ObstacleBox(position=(1.50, -1.25, 0.30), half_extents=(0.40, 0.35, 0.30)),
            ),
            dynamic_obstacles=dyn_obs,
        )
    raise ValueError(
        f"Unknown layout {layout!r}; expected 'default', 'cluttered', "
        "'furniture', 'apartment', or 'multilevel'."
    )


@dataclass(frozen=True)
class ExploreView:
    """Live state handed to an ``on_view`` callback after every vision step.

    The renderers read the live maps, so call them only from inside the callback.
    """

    pov_rgb: np.ndarray
    timestamp_sec: float
    state_label: str
    coverage_ratio: float
    drone_pos: np.ndarray
    pose_error_m: float | None
    keyframes: int
    loop_closures: int
    collisions: int
    render_map: Callable[[int], np.ndarray]
    drone_yaw: float
    trail: Sequence[tuple[float, float, float]]
    voxels: Callable[[], tuple[np.ndarray, np.ndarray]] | None  # occupied points and colours
    voxel_size_m: float


def render_explore_map(
    grid: OccupancyGrid,
    voxel_grid: VoxelGrid | None,
    frontiers: Sequence[FrontierCluster],
    planned_path: Sequence[tuple[float, float]],
    frontiers_3d: Sequence[FrontierCluster3D],
    planned_path_3d: Sequence[tuple[float, float, float]],
    robot_radius_m: float,
    size_px: int = 480,
    **common: Any,
) -> np.ndarray:
    """Render the 3D map's altitude slice when there is one, else the 2D/2.5D map."""
    if voxel_grid is not None:
        return voxel_grid.render_slice_map(
            frontiers_3d=frontiers_3d,
            planned_path_3d=planned_path_3d,
            robot_radius_xy_m=robot_radius_m,
            size_px=size_px,
            **common,
        )
    return grid.render_map(
        frontiers=frontiers,
        planned_path=planned_path,
        robot_radius_m=robot_radius_m,
        size_px=size_px,
        **common,
    )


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
    pose_source_label: str = "GT",
    ate_live_m: float | None = None,
    loop_closures: int = 0,
    gt_trail_world: Sequence[tuple[float, float]] = (),
    gt_drone_pos: np.ndarray | None = None,
    loop_closure_segments: Sequence[tuple[tuple[float, float], tuple[float, float]]] = (),
    home_pos: tuple[float, float] | None = None,
    altitude_m: float | None = None,
    voxel_grid: VoxelGrid | None = None,
    frontiers_3d: Sequence[FrontierCluster3D] = (),
    planned_path_3d: Sequence[tuple[float, float, float]] = (),
    dynamic_obstacles: Sequence[tuple[float, float]] = (),
    battery_pct: float | None = None,
    battery_voltage_v: float | None = None,
    low_battery_triggered: bool = False,
    lookahead_point: tuple[float, float] | None = None,
) -> np.ndarray:
    """Compose a side-by-side RGB dashboard: POV + Optical Flow | 2D/2.5D/3D SLAM Map."""
    left_raw = render_flow_overlay(
        pov_rgb,
        estimate,
        gt_direction=gt_direction,
        display_flow=display_flow,
    )
    lh, lw = left_raw.shape[:2]
    left_w = max(1, int(round(lw * (panel_height / float(lh)))))
    left = cv2.resize(left_raw, (left_w, panel_height), interpolation=cv2.INTER_LINEAR)

    right = render_explore_map(
        grid=grid,
        drone_pos=drone_pos,
        drone_yaw=drone_yaw,
        trail_world=trail_world,
        frontiers=frontiers,
        planned_path=planned_path,
        robot_radius_m=robot_radius_m,
        fov_deg=fov_deg,
        size_px=panel_height,
        gt_trail_world=gt_trail_world,
        gt_drone_pos=gt_drone_pos,
        loop_closure_segments=loop_closure_segments,
        home_pos=home_pos,
        dynamic_obstacles=dynamic_obstacles,
        voxel_grid=voxel_grid,
        frontiers_3d=frontiers_3d,
        planned_path_3d=planned_path_3d,
        lookahead_point=lookahead_point,
    )

    body = np.hstack([left, right])
    total_w = body.shape[1]

    header = np.full((34, total_w, 3), (28, 32, 38), dtype=np.uint8)
    header_txt = (
        f"Mode: {mode_label} [{pose_source_label}] | State: {state_label} | "
        f"Cov: {coverage_ratio * 100:5.1f}% | "
        f"Ahead: {ahead_depth_m:4.2f}m"
    )
    if altitude_m is not None:
        header_txt += f" | Alt: {altitude_m:4.2f}m"
    if ate_live_m is not None:
        header_txt += f" | ATE: {ate_live_m:.3f}m | Loops: {loop_closures}"
    else:
        header_txt += f" | KF: {keyframes_exported}"
    if battery_pct is not None and battery_voltage_v is not None:
        bat_badge = " LOW-BAT" if low_battery_triggered else ""
        header_txt += f" | BAT: {battery_pct:3.0f}% ({battery_voltage_v:.2f}V){bat_badge}"
    cv2.putText(
        header,
        header_txt,
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )

    footer = np.full((30, total_w, 3), (28, 32, 38), dtype=np.uint8)
    footer_txt = (
        "M: Auto/Manual | B: Home | WASD/Arrows | U/J: Up/Dn | H/K or Z/C: Spin | "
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
    pose_source: str = "slam",
    imu_yaw_drift_deg_s: float = 0.0,
    vo_config: VOConfig | None = None,
    slam_config: SlamConfig | None = None,
    enable_25d: bool = True,
    enable_rth: bool = True,
    enable_3d: bool | None = None,
    voxel_resolution_m: float = 0.10,
    save_voxel_ply: str | Path | None = None,
    save_bundle_dir: str | Path | None = None,
    sensor_noise: str | SensorNoiseConfig = "none",
    enable_ekf: bool | None = None,
    battery_hover_sec: float = 240.0,
    dynamic_obstacles: bool = False,
    trajectory_mode: str = "min_snap",
    on_view: Callable[[ExploreView], bool] | None = None,
) -> ExploreResult:
    """Run autonomous frontier-based SLAM mapping with optional COLMAP export."""
    if pose_source not in ("slam", "vo", "gt"):
        raise ValueError(
            f"Unknown pose_source {pose_source!r}; expected 'slam', 'vo', or 'gt'."
        )
    traj_mode = str(trajectory_mode).replace("-", "_").lower()
    if traj_mode not in ("min_snap", "cubic", "discrete"):
        raise ValueError(
            f"Unknown trajectory_mode {trajectory_mode!r}; "
            "expected 'min-snap', 'cubic', or 'discrete'."
        )
    noise_cfg = (
        sensor_noise
        if isinstance(sensor_noise, SensorNoiseConfig)
        else SensorNoiseConfig.from_preset(sensor_noise)
    )
    noise_model = SensorNoiseModel(noise_cfg)
    use_ekf = (
        (not noise_model.is_clean) if enable_ekf is None else bool(enable_ekf)
    ) and pose_source in ("slam", "vo")
    ekf: DroneStateEKF | None = DroneStateEKF(EKFConfig()) if use_ekf else None
    battery = BatteryMonitor(BatteryConfig(nominal_hover_sec=float(battery_hover_sec)))

    use_3d = (layout == "multilevel") if enable_3d is None else bool(enable_3d)
    speed_scale = float(np.clip(speed_scale, 0.1, 1.0))
    episode_len_sec = 3600.0 if (gui and wait_on_finish) else max(60.0, duration_sec + 15.0)
    room_cfg = make_room_config(
        layout=layout,
        episode_len_sec=episode_len_sec,
        dynamic_obstacles=dynamic_obstacles,
    )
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
        enable_25d=enable_25d,
        enable_dynamic_clearing=dynamic_obstacles,
        floor_z_max_m=(0.14 if noise_model.is_clean else 0.24),
    )
    grid = OccupancyGrid(config=grid_cfg)

    voxel_cfg: VoxelGridConfig | None = None
    voxel_grid: VoxelGrid | None = None
    if use_3d:
        voxel_cfg = VoxelGridConfig(
            x_bounds=(room_cfg.x_bounds[0] - 0.2, room_cfg.x_bounds[1] + 0.2),
            y_bounds=(room_cfg.y_bounds[0] - 0.2, room_cfg.y_bounds[1] + 0.2),
            z_bounds=room_cfg.z_bounds,
            resolution_m=float(voxel_resolution_m),
            robot_radius_xy_m=0.26,
            robot_radius_z_m=0.30,
            enable_dynamic_clearing=dynamic_obstacles,
        )
        voxel_grid = VoxelGrid(config=voxel_cfg)

    explorer_cfg = ExplorerConfig(
        cruise_z_m=1.0,
        cruise_speed_scale=speed_scale,
        robot_radius_m=(0.26 if use_3d else 0.28),
        robot_radius_z_m=0.30,
        room_x_bounds=room_cfg.x_bounds,
        room_y_bounds=room_cfg.y_bounds,
        enable_return_to_home=enable_rth,
        target_coverage=(0.90 if use_3d else 0.97),
        enable_dynamic_avoidance=dynamic_obstacles,
        enable_smooth_pursuit=(traj_mode != "discrete"),
        spline_type=("cubic" if traj_mode == "cubic" else "min_snap"),
    )
    explorer = VacuumExplorer(config=explorer_cfg)

    slam: VisualSlamSystem | None = None
    if pose_source in ("slam", "vo"):
        eff_vo_cfg = vo_config or VOConfig(camera_offset_body=cam_cfg.offset_body)
        if slam_config is None:
            eff_slam_cfg = SlamConfig(
                enable_loop_closure=(pose_source == "slam"),
                vo_config=eff_vo_cfg,
                grid_config=grid_cfg,
                capture_3d_scan=use_3d,
                voxel_config=voxel_cfg,
            )
        else:
            eff_slam_cfg = SlamConfig(
                enable_loop_closure=(pose_source == "slam") and slam_config.enable_loop_closure,
                kf_min_translation_m=slam_config.kf_min_translation_m,
                kf_min_rotation_deg=slam_config.kf_min_rotation_deg,
                max_keyframes=slam_config.max_keyframes,
                orb_nfeatures=slam_config.orb_nfeatures,
                lowe_ratio=slam_config.lowe_ratio,
                loop_min_kf_gap=slam_config.loop_min_kf_gap,
                loop_search_radius_m=slam_config.loop_search_radius_m,
                loop_min_matches=slam_config.loop_min_matches,
                loop_min_inliers=slam_config.loop_min_inliers,
                loop_min_inlier_ratio=slam_config.loop_min_inlier_ratio,
                loop_max_rel_dist_m=slam_config.loop_max_rel_dist_m,
                loop_max_tilt_deg=slam_config.loop_max_tilt_deg,
                loop_max_dz_m=slam_config.loop_max_dz_m,
                loop_cooldown_kfs=slam_config.loop_cooldown_kfs,
                vo_config=eff_vo_cfg,
                grid_config=grid_cfg,
                capture_3d_scan=use_3d,
                voxel_config=voxel_cfg,
            )
        slam = VisualSlamSystem(config=eff_slam_cfg)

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
    last_gt_pos = np.array(room_cfg.start_xyz, dtype=np.float64)
    trail: list[tuple[float, float]] = []
    trail_3d: list[tuple[float, float, float]] = []
    gt_trail: list[tuple[float, float]] = []
    est_history: list[tuple[float, float, float]] = []
    gt_history: list[tuple[float, float, float]] = []
    gt_positions_xyz: list[tuple[float, float, float]] = []
    nav_mask: list[bool] = []
    cte_samples: list[float] = []
    last_lookahead_xy: tuple[float, float] | None = None
    map_png_path: Path | None = None
    map_npz_path: Path | None = None
    trajectory_png_path: Path | None = None
    voxel_ply_path: Path | None = None
    voxel_iso_png_path: Path | None = None
    bundle_dir: Path | None = None
    colmap_dir: Path | None = None
    imu_drift_rad_s = math.radians(float(imu_yaw_drift_deg_s))
    cam_offset_xy = (float(cam_cfg.offset_body[0]), float(cam_cfg.offset_body[1]))
    home_xy = (float(room_cfg.start_xyz[0]), float(room_cfg.start_xyz[1]))
    max_flight_z = float(room_cfg.start_xyz[2])
    min_flight_z = float(room_cfg.start_xyz[2])
    bundle_dir: Path | None = None
    gt_saved_kfs: list[SavedKeyframe] = []
    gt_kf_helper: VisualSlamSystem | None = None
    if save_bundle_dir is not None and slam is None:
        gt_kf_helper = VisualSlamSystem(
            config=SlamConfig(
                enable_loop_closure=False,
                vo_config=VOConfig(camera_offset_body=cam_cfg.offset_body),
                grid_config=grid_cfg,
            )
        )

    def _save_map_snapshot(prefix: str | Path) -> tuple[Path, Path]:
        if voxel_grid is not None:
            nonlocal voxel_ply_path, voxel_iso_png_path
            png_p, iso_p, ply_p, npz_p = voxel_grid.save(
                prefix,
                drone_pos=last_pos,
                drone_yaw=last_yaw,
                trail_world=trail,
                trail_world_3d=trail_3d,
                home_pos=home_xy,
                room_x_bounds=room_cfg.x_bounds,
                room_y_bounds=room_cfg.y_bounds,
                ply_path_override=save_voxel_ply,
            )
            voxel_ply_path = ply_p
            voxel_iso_png_path = iso_p
            return png_p, npz_p
        if slam is not None:
            pref = Path(prefix)
            pref.parent.mkdir(parents=True, exist_ok=True)
            png_path = pref.with_suffix(".png")
            npz_path = pref.with_suffix(".npz")
            rgb = grid.render_map(
                drone_pos=last_pos,
                drone_yaw=last_yaw,
                trail_world=trail,
                gt_trail_world=gt_trail,
                gt_drone_pos=last_gt_pos,
                loop_closure_segments=slam.loop_closure_segments(),
                home_pos=home_xy,
            )
            cv2.imwrite(str(png_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            np.savez_compressed(
                npz_path,
                log_odds=grid.log_odds,
                max_height_m=grid.max_height_m,
                x_bounds=np.array(grid.config.x_bounds, dtype=np.float64),
                y_bounds=np.array(grid.config.y_bounds, dtype=np.float64),
                resolution_m=np.array([grid.resolution], dtype=np.float64),
            )
            return png_path, npz_path
        return grid.save(
            prefix,
            drone_pos=last_pos,
            drone_yaw=last_yaw,
            trail_world=trail,
            home_pos=home_xy,
        )

    try:
        env.reset(seed=42)
        detector.reset()
        grid.reset()
        if voxel_grid is not None:
            voxel_grid.reset()
        noise_model.reset()
        battery.reset()
        state = env._getDroneStateVector(0)
        init_gt_yaw = yaw_from_quaternion(state[3:7])
        init_gt_pos = state[0:3].copy()
        last_yaw = init_gt_yaw
        last_pos = init_gt_pos.copy()
        last_gt_pos = init_gt_pos.copy()
        prev_gt_yaw: float | None = None
        prev_gt_vel: np.ndarray | None = None
        last_bat_pct = 100.0
        last_bat_v = battery.config.cell_v_full
        low_bat_triggered = False
        low_bat_rth_sent = False
        est_home_dist = 0.0
        if slam is not None:
            slam.reset(initial_pos=init_gt_pos, initial_yaw=init_gt_yaw)
        if ekf is not None:
            ekf.reset(initial_pos=init_gt_pos, initial_yaw=init_gt_yaw)
        home_xy = (float(init_gt_pos[0]), float(init_gt_pos[1]))
        explorer.reset(initial_yaw=init_gt_yaw, home_xy=home_xy)
        env.set_target_yaw(init_gt_yaw)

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
        active_path_3d: Sequence[tuple[float, float, float]] = ()
        frontiers_3d: Sequence[FrontierCluster3D] = ()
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
            gt_pos = state[0:3]
            gt_quat = state[3:7]
            gt_vel = state[10:13]
            gt_yaw = yaw_from_quaternion(gt_quat)
            last_gt_pos = gt_pos.copy()
            max_flight_z = max(max_flight_z, float(gt_pos[2]))
            min_flight_z = min(min_flight_z, float(gt_pos[2]))

            raw_frame = camera.capture(
                physics_client_id=env.CLIENT,
                drone_pos=gt_pos,
                drone_quat=gt_quat,
                timestamp_sec=vision_step * vision_dt,
                use_hardware_opengl=False,
            )
            frame = noise_model.corrupt_frame(raw_frame)
            imu_baro = noise_model.sample_imu_baro(
                gt_vel_world=gt_vel,
                gt_yaw=gt_yaw,
                gt_z=float(gt_pos[2]),
                dt=vision_dt,
                prev_gt_vel_world=prev_gt_vel,
                prev_gt_yaw=prev_gt_yaw,
                extra_gyro_drift_rad_s=imu_drift_rad_s,
            )
            prev_gt_yaw = gt_yaw
            prev_gt_vel = gt_vel.copy()

            loop_closed_now = False
            if slam is not None:
                if ekf is not None:
                    ekf.predict(imu_baro.accel_body_m_s2, imu_baro.gyro_z_rad_s, vision_dt)
                    ekf.update_barometer(imu_baro.baro_z_m)
                    imu_dyaw_for_slam = (
                        0.0
                        if vision_step == 0
                        else (imu_baro.gyro_z_rad_s - ekf.state.gyro_bias_z) * vision_dt
                    )
                    baro_z_for_slam = imu_baro.baro_z_m
                else:
                    imu_dyaw_for_slam = imu_baro.delta_yaw_rad
                    baro_z_for_slam = imu_baro.baro_z_m

                slam_res = slam.step(
                    rgb=frame.rgb,
                    depth_m=frame.depth_m,
                    intrinsics=frame.intrinsics,
                    imu_delta_yaw=imu_dyaw_for_slam,
                    baro_z=baro_z_for_slam,
                    timestamp_sec=vision_step * vision_dt,
                    pitch_deg=camera.config.pitch_deg,
                )
                loop_closed_now = slam_res.loop_closed
                if ekf is not None:
                    if loop_closed_now:
                        ekf.update_loop_closure(
                            float(slam_res.drone_pos[0]),
                            float(slam_res.drone_pos[1]),
                            float(slam_res.drone_yaw),
                        )
                    elif slam_res.vo_estimate.visual_yaw is not None:
                        ekf.update_vo_pose(
                            slam_res.vo_estimate.drone_pos,
                            slam_res.vo_estimate.visual_yaw,
                            used_fallback=slam_res.vo_estimate.used_fallback,
                            inliers=slam_res.vo_estimate.num_inliers,
                            include_z=False,
                        )
                    else:
                        ekf.update_vo_position(
                            slam_res.vo_estimate.drone_pos,
                            used_fallback=slam_res.vo_estimate.used_fallback,
                            inliers=slam_res.vo_estimate.num_inliers,
                            include_z=False,
                        )
                    ekf_st = ekf.state
                    est_pos = ekf_st.pos
                    est_yaw = ekf_st.yaw
                    r_wb_e = _euler_to_rot_matrix(0.0, 0.0, est_yaw)
                    est_cam_pos = est_pos + r_wb_e @ np.array(
                        cam_cfg.offset_body, dtype=np.float64
                    )
                    est_cam_quat = _euler_to_quat_xyzw(0.0, 0.0, est_yaw)
                else:
                    est_pos = slam_res.drone_pos
                    est_yaw = slam_res.drone_yaw
                    est_cam_pos = slam_res.camera_pos
                    est_cam_quat = slam_res.camera_quat

                if loop_closed_now:
                    grid.rebuild_from_keyframes(
                        slam.keyframes,
                        camera_offset_xy=cam_offset_xy,
                    )
                    if voxel_grid is not None:
                        voxel_grid.rebuild_from_keyframes(
                            slam.keyframes,
                            camera_offset_body=cam_cfg.offset_body,
                        )
                    trail = slam.keyframe_trail_xy()
                    trail_3d = [
                        (float(kf.pose.x), float(kf.pose.y), float(kf.z_m))
                        for kf in slam.keyframes
                    ]
                    explorer.notify_map_updated()
                else:
                    grid.update(
                        frame,
                        pitch_deg=camera.config.pitch_deg,
                        camera_pos=est_cam_pos,
                        camera_quat=est_cam_quat,
                    )
                    if voxel_grid is not None:
                        voxel_grid.update(
                            frame,
                            pitch_deg=camera.config.pitch_deg,
                            camera_pos=est_cam_pos,
                            camera_quat=est_cam_quat,
                        )
                est_history.append((float(est_pos[0]), float(est_pos[1]), float(est_yaw)))
                gt_history.append((float(gt_pos[0]), float(gt_pos[1]), float(gt_yaw)))
                if not gt_trail or math.hypot(
                    float(gt_pos[0]) - gt_trail[-1][0],
                    float(gt_pos[1]) - gt_trail[-1][1],
                ) >= 0.08:
                    gt_trail.append((float(gt_pos[0]), float(gt_pos[1])))
                drone_pos = est_pos
                drone_yaw = est_yaw
            else:
                grid.update(frame, pitch_deg=camera.config.pitch_deg)
                if voxel_grid is not None:
                    voxel_grid.update(frame, pitch_deg=camera.config.pitch_deg)
                if gt_kf_helper is not None:
                    cur_p2 = Pose2D(float(gt_pos[0]), float(gt_pos[1]), float(gt_yaw))
                    prev_ok = not gt_saved_kfs
                    if not prev_ok:
                        last_k = gt_saved_kfs[-1]
                        d_move = math.hypot(cur_p2.x - last_k.pose.x, cur_p2.y - last_k.pose.y)
                        d_z = abs(float(gt_pos[2]) - last_k.z_m)
                        d_yaw = abs(math.degrees(wrap_angle(cur_p2.yaw - last_k.pose.yaw)))
                        prev_ok = d_move >= 0.25 or d_z >= 0.25 or d_yaw >= 20.0
                    if prev_ok:
                        gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
                        orb_xy, orb_desc, orb_pts3d, orb_valid = (
                            gt_kf_helper._extract_orb_features(
                                gray=gray,
                                depth_m=frame.depth_m,
                                intrinsics=frame.intrinsics,
                            )
                        )
                        gt_saved_kfs.append(
                            SavedKeyframe(
                                kf_id=len(gt_saved_kfs),
                                pose=cur_p2,
                                z_m=float(gt_pos[2]),
                                orb_kp_xy=orb_xy,
                                orb_desc=orb_desc,
                                orb_pts3d_cam=orb_pts3d,
                                orb_valid_3d=orb_valid,
                            )
                        )
                drone_pos = gt_pos
                drone_yaw = gt_yaw

            last_pos = drone_pos.copy()
            last_yaw = drone_yaw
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
            if not trail_3d or math.sqrt(
                (float(drone_pos[0]) - trail_3d[-1][0]) ** 2
                + (float(drone_pos[1]) - trail_3d[-1][1]) ** 2
                + (float(drone_pos[2]) - trail_3d[-1][2]) ** 2
            ) >= 0.08:
                trail_3d.append((float(drone_pos[0]), float(drone_pos[1]), float(drone_pos[2])))

            if manual_mode:
                cos_y = math.cos(gt_yaw)
                sin_y = math.sin(gt_yaw)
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
                last_coverage = (
                    voxel_grid.coverage_ratio_3d(room_cfg.x_bounds, room_cfg.y_bounds)
                    if voxel_grid is not None
                    else grid.coverage_ratio(room_cfg.x_bounds, room_cfg.y_bounds)
                )
                d_fin = frame.depth_m[np.isfinite(frame.depth_m)]
                ahead_depth = float(np.percentile(d_fin, 5)) if d_fin.size > 0 else 10.0
                active_path = ()
                frontiers = ()
                active_path_3d = ()
                frontiers_3d = ()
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
                prox_ring = (
                    env.read_proximity_ring(max_range_m=2.0)
                    if env.dynamic_obstacle_ids
                    else None
                )
                cmd = explorer.step(
                    frame=frame,
                    drone_pos=drone_pos,
                    drone_yaw=drone_yaw,
                    grid=grid,
                    dt=vision_dt,
                    voxel_grid=voxel_grid,
                    proximity_ring_m=prox_ring,
                )
                if slam is not None:
                    # Rotate explorer command from estimated frame into physical frame.
                    yaw_diff = wrap_angle(gt_yaw - drone_yaw)
                    c_d, s_d = math.cos(yaw_diff), math.sin(yaw_diff)
                    vx_e, vy_e = float(cmd.action[0, 0]), float(cmd.action[0, 1])
                    action = cmd.action.copy()
                    action[0, 0] = c_d * vx_e - s_d * vy_e
                    action[0, 1] = s_d * vx_e + c_d * vy_e
                    env.set_target_yaw(wrap_angle(gt_yaw + wrap_angle(cmd.target_yaw - drone_yaw)))
                else:
                    action = cmd.action
                    env.set_target_yaw(cmd.target_yaw)
                active_path = cmd.active_path
                frontiers = cmd.frontiers
                active_path_3d = cmd.active_path_3d
                frontiers_3d = cmd.frontiers_3d
                last_lookahead_xy = (
                    None
                    if cmd.lookahead_point is None
                    else (float(cmd.lookahead_point[0]), float(cmd.lookahead_point[1]))
                )
                ahead_depth = cmd.min_depth_ahead_m
                last_coverage = cmd.coverage_ratio
                last_state = cmd.state
                if cmd.cross_track_error_m is not None and cmd.state in (
                    ExplorerState.NAVIGATE,
                    ExplorerState.RETURN_HOME,
                ):
                    cte_samples.append(float(cmd.cross_track_error_m))
                if cmd.state == ExplorerState.COMPLETE:
                    completed = True
                mode_label = "AUTO"
                state_label = cmd.state.value

            gt_positions_xyz.append((float(gt_pos[0]), float(gt_pos[1]), float(gt_pos[2])))
            nav_mask.append(
                (not manual_mode)
                and last_state in (ExplorerState.NAVIGATE, ExplorerState.RETURN_HOME)
            )

            # Battery update & automatic Low-Battery Return-to-Home trigger.
            if battery.enabled:
                if vision_step % 15 == 0:
                    direct_d = math.hypot(
                        float(drone_pos[0]) - home_xy[0],
                        float(drone_pos[1]) - home_xy[1],
                    )
                    if voxel_grid is not None:
                        p_home3 = voxel_grid.plan_path_astar_3d(
                            (float(drone_pos[0]), float(drone_pos[1]), float(drone_pos[2])),
                            (home_xy[0], home_xy[1], float(explorer_cfg.cruise_z_m)),
                            robot_radius_xy_m=explorer_cfg.robot_radius_m,
                            robot_radius_z_m=explorer_cfg.robot_radius_z_m,
                        )
                        if p_home3 and len(p_home3) >= 2:
                            est_home_dist = sum(
                                math.sqrt(
                                    (p_home3[i][0] - p_home3[i - 1][0]) ** 2
                                    + (p_home3[i][1] - p_home3[i - 1][1]) ** 2
                                    + (p_home3[i][2] - p_home3[i - 1][2]) ** 2
                                )
                                for i in range(1, len(p_home3))
                            )
                        else:
                            est_home_dist = 1.25 * direct_d
                    else:
                        p_home = grid.plan_path_astar(
                            (float(drone_pos[0]), float(drone_pos[1])),
                            home_xy,
                            robot_radius_m=explorer_cfg.robot_radius_m,
                        )
                        if p_home and len(p_home) >= 2:
                            est_home_dist = sum(
                                math.hypot(
                                    p_home[i][0] - p_home[i - 1][0],
                                    p_home[i][1] - p_home[i - 1][1],
                                )
                                for i in range(1, len(p_home))
                            )
                        else:
                            est_home_dist = 1.25 * direct_d
                bat_state = battery.step(
                    vel_world=gt_vel,
                    dt=vision_dt,
                    return_path_length_m=est_home_dist,
                    is_docked=bool(explorer.docked_home),
                )
                last_bat_pct = bat_state.remaining_pct
                last_bat_v = bat_state.voltage_v
                low_bat_triggered = bat_state.low_battery_triggered
                if (
                    bat_state.should_return_home
                    and not low_bat_rth_sent
                    and enable_rth
                    and not manual_mode
                ):
                    explorer.command_return_home()
                    low_bat_rth_sent = True

            terminated, truncated = step_pid_substeps(env, action, PID_SUBSTEPS)
            in_collision = env._has_collision()
            if in_collision and not in_collision_prev:
                collisions += 1
            in_collision_prev = in_collision

            total_frames += 1
            vision_step += 1

            if gui:
                gt_dir = classify_ground_truth_velocity(state[10:13], frame.camera_quat)
                ate_live = (
                    math.hypot(float(drone_pos[0] - gt_pos[0]), float(drone_pos[1] - gt_pos[1]))
                    if slam is not None
                    else None
                )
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
                    pose_source_label=(
                        f"{pose_source.upper()}+EKF" if ekf is not None else pose_source.upper()
                    ),
                    ate_live_m=ate_live,
                    loop_closures=len(slam.loop_events) if slam is not None else 0,
                    gt_trail_world=gt_trail if slam is not None else (),
                    gt_drone_pos=gt_pos if slam is not None else None,
                    loop_closure_segments=slam.loop_closure_segments() if slam is not None else (),
                    home_pos=home_xy,
                    altitude_m=float(gt_pos[2]),
                    voxel_grid=voxel_grid,
                    frontiers_3d=frontiers_3d,
                    planned_path_3d=active_path_3d,
                    dynamic_obstacles=[
                        (pos[0], pos[1]) for _, pos in env.get_dynamic_obstacle_positions()
                    ],
                    battery_pct=(last_bat_pct if battery.enabled else None),
                    battery_voltage_v=(last_bat_v if battery.enabled else None),
                    low_battery_triggered=low_bat_triggered,
                    lookahead_point=last_lookahead_xy,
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
                rth_now = (low_ch == "b") or bool(
                    pb_events.get(ord("b"), 0) & p.KEY_WAS_TRIGGERED
                )

                if inp.quit or not p.isConnected(env.CLIENT):
                    quit_requested = True
                elif (
                    vision_step > 1
                    and cv2.getWindowProperty(EXPLORE_WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
                ):
                    quit_requested = True
                elif rth_now:
                    manual_mode = False
                    active_body[:] = 0.0
                    cv_body_dir[:] = 0.0
                    smoothed_world_vel[:] = 0.0
                    active_yaw_dir = 0.0
                    cv_yaw_dir = 0.0
                    explorer.command_return_home()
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
                        explorer.reset(initial_yaw=drone_yaw, home_xy=home_xy)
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
                    if voxel_grid is not None:
                        voxel_grid.reset()
                    trail.clear()
                    trail_3d.clear()
                    gt_trail.clear()
                    est_history.clear()
                    gt_history.clear()
                    collisions = 0
                    completed = False
                    noise_model.reset()
                    battery.reset()
                    state = env._getDroneStateVector(0)
                    rpos = state[0:3].copy()
                    ryaw = yaw_from_quaternion(state[3:7])
                    prev_gt_yaw = None
                    prev_gt_vel = None
                    low_bat_triggered = False
                    low_bat_rth_sent = False
                    if slam is not None:
                        slam.reset(initial_pos=rpos, initial_yaw=ryaw)
                    if ekf is not None:
                        ekf.reset(initial_pos=rpos, initial_yaw=ryaw)
                    home_xy = (float(rpos[0]), float(rpos[1]))
                    explorer.reset(initial_yaw=ryaw, home_xy=home_xy)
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
                if on_view is not None:
                    map_view = partial(
                        render_explore_map,
                        grid,
                        voxel_grid,
                        frontiers,
                        active_path,
                        frontiers_3d,
                        active_path_3d,
                        explorer_cfg.robot_radius_m,
                        drone_pos=drone_pos,
                        drone_yaw=drone_yaw,
                        trail_world=trail,
                        fov_deg=camera.config.fov_deg,
                        gt_trail_world=gt_trail if slam is not None else (),
                        gt_drone_pos=gt_pos if slam is not None else None,
                        loop_closure_segments=(
                            slam.loop_closure_segments() if slam is not None else ()
                        ),
                        home_pos=home_xy,
                    )
                    view = ExploreView(
                        pov_rgb=frame.rgb,
                        timestamp_sec=frame.timestamp_sec,
                        state_label=state_label,
                        coverage_ratio=last_coverage,
                        drone_pos=drone_pos.copy(),
                        pose_error_m=(
                            float(np.linalg.norm(drone_pos[:2] - gt_pos[:2]))
                            if slam is not None
                            else None
                        ),
                        keyframes=len(slam.keyframes) if slam is not None else 0,
                        loop_closures=len(slam.loop_events) if slam is not None else 0,
                        collisions=collisions,
                        render_map=map_view,
                        drone_yaw=float(drone_yaw),
                        trail=trail_3d,
                        voxels=(
                            voxel_grid.occupied_points_and_colors
                            if voxel_grid is not None
                            else None
                        ),
                        voxel_size_m=voxel_grid.resolution if voxel_grid is not None else 0.0,
                    )
                    if not on_view(view):
                        break
                    sync(vision_step, start_time, vision_dt)
                if terminated or truncated:
                    break
                if completed:
                    break
    except KeyboardInterrupt:
        if on_view is not None:
            raise
    finally:
        if gui:
            cv2.destroyAllWindows()
        env.close()

    drift_metrics: SlamDriftMetrics | None = None
    slam_keyframes = len(slam.keyframes) if slam is not None else 0
    loop_closures = len(slam.loop_events) if slam is not None else 0
    if slam is not None and est_history and gt_history:
        est_arr = np.asarray(est_history, dtype=np.float64)
        gt_arr = np.asarray(gt_history, dtype=np.float64)
        drift_metrics = compute_slam_drift_metrics(
            est_xyyaw=est_arr,
            gt_xyyaw=gt_arr,
            rpe_delta=15,
            num_keyframes=slam_keyframes,
            num_loop_closures=loop_closures,
        )

    if save_map_prefix is not None:
        map_png_path, map_npz_path = _save_map_snapshot(save_map_prefix)
        if slam is not None and drift_metrics is not None:
            pref = Path(save_map_prefix)
            traj_path = pref.with_name(f"{pref.stem}_trajectory.png")
            traj_rgb = render_slam_drift_plot(
                est_xyyaw=np.asarray(est_history, dtype=np.float64),
                gt_xyyaw=np.asarray(gt_history, dtype=np.float64),
                metrics=drift_metrics,
                loop_segments=slam.loop_closure_segments(),
                x_bounds=grid_cfg.x_bounds,
                y_bounds=grid_cfg.y_bounds,
                title=f"GPS-Denied {pose_source.upper()} vs Simulator Ground Truth (Top-Down XY)",
            )
            cv2.imwrite(str(traj_path), cv2.cvtColor(traj_rgb, cv2.COLOR_RGB2BGR))
            trajectory_png_path = traj_path

    keyframes_exported = 0
    if exporter is not None:
        summary = exporter.finalize()
        keyframes_exported = summary.num_keyframes
        colmap_dir = summary.output_dir

    if save_voxel_ply is not None and voxel_grid is not None and voxel_ply_path is None:
        voxel_ply_path = voxel_grid.export_ply(save_voxel_ply)

    if save_bundle_dir is not None:
        saved_kfs = (
            build_saved_keyframes_from_slam(slam.keyframes)
            if slam is not None
            else gt_saved_kfs
        )
        default_wps = DEFAULT_LAYOUT_WAYPOINTS.get(
            layout,
            (NamedWaypoint("home", (home_xy[0], home_xy[1], float(room_cfg.start_xyz[2]))),),
        )
        wp_map = {wp.name: wp for wp in default_wps}
        bundle = SlamMapBundle(
            layout=layout,
            home_xyz=(home_xy[0], home_xy[1], float(room_cfg.start_xyz[2])),
            room_x_bounds=room_cfg.x_bounds,
            room_y_bounds=room_cfg.y_bounds,
            room_z_bounds=room_cfg.z_bounds,
            grid=grid,
            voxel_grid=voxel_grid,
            keyframes=saved_kfs,
            named_waypoints=wp_map,
            camera_offset_body=cam_cfg.offset_body,
            pitch_deg=camera.config.pitch_deg,
        )
        bundle_dir = bundle.save(save_bundle_dir)

    home_error_m = math.hypot(
        float(last_gt_pos[0]) - float(home_xy[0]),
        float(last_gt_pos[1]) - float(home_xy[1]),
    )
    low_obstacle_cells = int(np.sum(grid.low_obstacles_mask()))
    voxel_occupied_count = voxel_grid.occupied_voxel_count() if voxel_grid is not None else 0
    traj_metrics = compute_trajectory_metrics(
        positions_xyz=gt_positions_xyz,
        dt=vision_dt,
        cross_track_errors_m=cte_samples,
        nav_mask=nav_mask,
    )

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
        pose_source=pose_source,
        drift_metrics=drift_metrics,
        slam_keyframes=slam_keyframes,
        loop_closures=loop_closures,
        trajectory_png_path=trajectory_png_path,
        returned_home=bool(explorer.docked_home),
        home_error_m=home_error_m,
        max_flight_z_m=max_flight_z,
        low_obstacle_cells=low_obstacle_cells,
        voxel_occupied_count=voxel_occupied_count,
        min_flight_z_m=min_flight_z,
        voxel_ply_path=voxel_ply_path,
        voxel_iso_png_path=voxel_iso_png_path,
        bundle_dir=bundle_dir,
        battery_remaining_pct=last_bat_pct,
        low_battery_rth_triggered=low_bat_triggered,
        ekf_enabled=(ekf is not None),
        ekf_final_gyro_bias_deg_s=(
            math.degrees(ekf.state.gyro_bias_z) if ekf is not None else 0.0
        ),
        trajectory_metrics=traj_metrics,
    )
