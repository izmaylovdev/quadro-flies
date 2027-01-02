"""Classical zero-ML autonomous mission controller (Patrol & Search/Find)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from quadro_flies.control.pursuit import LookaheadPursuitController, PursuitConfig
from quadro_flies.control.trajectory import (
    SmoothTrajectory,
    TrajectoryConfig,
    generate_smooth_trajectory,
    make_grid_safety_checker,
    make_voxel_safety_checker,
)
from quadro_flies.control.vacuum_explorer import (
    _apply_proximity_repulsion,
    _depth_sector_stats,
    _step_yaw,
    _wrap_angle,
)
from quadro_flies.mapping.map_bundle import NamedWaypoint
from quadro_flies.mapping.occupancy_grid import OccupancyGrid
from quadro_flies.mapping.voxel_grid import VoxelGrid
from quadro_flies.sensors.pov_camera import CameraFrame


class MissionType(str, Enum):
    """Supported autonomous mission profiles on a persistent map."""

    PATROL = "patrol"
    SEARCH = "search"


class MissionState(str, Enum):
    """Finite-state machine modes for named-waypoint missions."""

    RELOCALIZE = "RELOCALIZE"
    PLAN_WAYPOINT = "PLAN_WAYPOINT"
    NAVIGATE_WAYPOINT = "NAVIGATE_WAYPOINT"
    INSPECT_WAYPOINT = "INSPECT_WAYPOINT"
    AVOID_RECOVERY = "AVOID_RECOVERY"
    RETURN_HOME = "RETURN_HOME"
    DOCKING = "DOCKING"
    COMPLETE = "COMPLETE"
    FAILED = "FAILED"


@dataclass(frozen=True)
class MissionConfig:
    """Tuning parameters for autonomous Patrol and Search & Find missions."""

    mission_type: MissionType = MissionType.PATROL
    cruise_z_m: float = 1.0
    cruise_speed_scale: float = 0.80
    yaw_rate_rad_s: float = 1.35
    relocalize_yaw_rate_rad_s: float = 1.05
    robot_radius_m: float = 0.28
    robot_radius_z_m: float = 0.30
    safety_stop_m: float = 0.48
    safety_backup_m: float = 0.34
    enable_dynamic_avoidance: bool = False
    dynamic_avoid_m: float = 0.80
    dynamic_closing_speed_m_s: float = 0.30
    waypoint_tol_m: float = 0.26
    z_waypoint_tol_m: float = 0.22
    enable_return_to_home: bool = True
    dock_z_m: float = 0.18
    home_arrive_tol_m: float = 0.32
    dock_xy_tol_m: float = 0.24
    dock_hold_sec: float = 0.40
    dock_timeout_sec: float = 5.0
    vertical_clearance_m: float = 0.35
    min_flight_z_m: float = 0.35
    max_flight_z_m: float = 1.85
    climb_gate_m: float = 0.12
    altitude_dilation_m: float = 0.42
    altitude_lookahead_m: float = 0.45
    stuck_timeout_sec: float = 4.0
    max_avoid_retries: int = 8
    relocalize_timeout_sec: float = 20.0
    stop_on_find: bool = True
    inspect_photos_per_waypoint: int = 2
    enable_smooth_pursuit: bool = True
    spline_type: str = "min_snap"
    lookahead_min_m: float = 0.35
    lookahead_max_m: float = 0.85


@dataclass(frozen=True)
class MissionCommand:
    """Velocity/yaw output and diagnostic state for one mission vision tick."""

    action: np.ndarray
    target_yaw: float
    state: MissionState
    active_waypoint_name: str | None
    active_path: tuple[tuple[float, float], ...]
    active_path_3d: tuple[tuple[float, float, float], ...]
    min_depth_ahead_m: float
    capture_photo_tag: str | None = None
    lookahead_point: tuple[float, float, float] | None = None
    cross_track_error_m: float | None = None


class MissionController:
    """Zero-ML waypoint mission controller supporting 2.5D and 3D saved maps."""

    def __init__(self, config: MissionConfig | None = None) -> None:
        self.config = config or MissionConfig()
        self.state = MissionState.PLAN_WAYPOINT
        self._time_sec = 0.0
        self._target_yaw = 0.0
        self._target_z = float(self.config.cruise_z_m)
        self._queue: list[NamedWaypoint] = []
        self._active_wp: NamedWaypoint | None = None
        self._home_xyz: tuple[float, float, float] = (0.0, 0.0, 1.0)
        self._active_path: list[tuple[float, float]] = []
        self._active_path_3d: list[tuple[float, float, float]] = []
        self._progress_anchor: np.ndarray | None = None
        self._progress_time = 0.0
        self._reloc_elapsed = 0.0
        self._reloc_spin_accum = 0.0
        self._reloc_nudging = False
        self._reloc_nudge_timer = 0.0
        self._inspect_accum = 0.0
        self._inspect_photos_taken = 0
        self._recovery_timer = 0.0
        self._recovery_turn_dir = 1.0
        self._avoid_retries = 0
        self._returning_home = False
        self._dock_settle_sec = 0.0
        self._dock_elapsed_sec = 0.0
        self.docked_home = False
        self.waypoints_visited: list[str] = []
        self._prev_ahead_m: float | None = None
        self._prev_yaw: float | None = None
        self._dyn_close_streak: int = 0
        self._active_trajectory: SmoothTrajectory | None = None
        self._pursuit = LookaheadPursuitController(
            PursuitConfig(
                lookahead_min_m=self.config.lookahead_min_m,
                lookahead_max_m=self.config.lookahead_max_m,
                goal_tol_m=self.config.waypoint_tol_m,
                goal_z_tol_m=self.config.z_waypoint_tol_m,
            )
        )
        self._last_lookahead: tuple[float, float, float] | None = None
        self._last_cte: float | None = None

    def _clear_active_trajectory(self) -> None:
        self._active_trajectory = None
        self._pursuit.reset()
        self._last_lookahead = None
        self._last_cte = None

    def _set_path_25d(
        self,
        pos_xy: tuple[float, float],
        path: list[tuple[float, float]],
        grid: OccupancyGrid,
        cur_z: float,
    ) -> None:
        cfg = self.config
        if not cfg.enable_smooth_pursuit or not path:
            self._active_path = list(path)
            self._active_path_3d = []
            self._clear_active_trajectory()
            return
        pts = list(path)
        if math.hypot(pts[0][0] - pos_xy[0], pts[0][1] - pos_xy[1]) > 0.05:
            pts.insert(0, pos_xy)
        v_prev = self._pursuit._prev_vxy
        traj = generate_smooth_trajectory(
            pts,
            config=TrajectoryConfig(
                spline_type=cfg.spline_type,
                nominal_speed_m_s=max(0.35, float(cfg.cruise_speed_scale) * 0.85),
                min_flight_z_m=cfg.min_flight_z_m,
                max_flight_z_m=cfg.max_flight_z_m,
            ),
            is_point_safe=make_grid_safety_checker(grid, robot_radius_m=cfg.robot_radius_m),
            initial_velocity=(float(v_prev[0]), float(v_prev[1]), 0.0),
            default_z=cur_z,
            is_3d=False,
        )
        self._active_trajectory = traj
        self._pursuit.reset(initial_vel_xy=(float(v_prev[0]), float(v_prev[1])))
        self._active_path = list(traj.points_xy())
        self._active_path_3d = []
        self._last_lookahead = None
        self._last_cte = None

    def _set_path_3d(
        self,
        pos_xyz: tuple[float, float, float],
        path: list[tuple[float, float, float]],
        voxel_grid: VoxelGrid,
    ) -> None:
        cfg = self.config
        if not cfg.enable_smooth_pursuit or not path:
            self._active_path_3d = list(path)
            self._active_path = [(p[0], p[1]) for p in path]
            self._clear_active_trajectory()
            return
        pts = list(path)
        dx0 = pts[0][0] - pos_xyz[0]
        dy0 = pts[0][1] - pos_xyz[1]
        dz0 = pts[0][2] - pos_xyz[2]
        if math.sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0) > 0.05:
            pts.insert(0, pos_xyz)
        v_prev = self._pursuit._prev_vxy
        traj = generate_smooth_trajectory(
            pts,
            config=TrajectoryConfig(
                spline_type=cfg.spline_type,
                nominal_speed_m_s=max(0.35, float(cfg.cruise_speed_scale) * 0.85),
                min_flight_z_m=cfg.min_flight_z_m,
                max_flight_z_m=cfg.max_flight_z_m,
            ),
            is_point_safe=make_voxel_safety_checker(
                voxel_grid,
                robot_radius_xy_m=cfg.robot_radius_m,
                robot_radius_z_m=cfg.robot_radius_z_m,
            ),
            initial_velocity=(float(v_prev[0]), float(v_prev[1]), 0.0),
            default_z=pos_xyz[2],
            is_3d=True,
        )
        self._active_trajectory = traj
        self._pursuit.reset(initial_vel_xy=(float(v_prev[0]), float(v_prev[1])))
        self._active_path_3d = list(traj.points_xyz())
        self._active_path = list(traj.points_xy())
        self._last_lookahead = None
        self._last_cte = None

    def reset(
        self,
        waypoints: Sequence[NamedWaypoint],
        home_xyz: tuple[float, float, float],
        initial_yaw: float = 0.0,
        need_relocalization: bool = False,
    ) -> None:
        """Initialize the mission queue and FSM state."""
        self._queue = list(waypoints)
        self._active_wp = None
        self._home_xyz = (float(home_xyz[0]), float(home_xyz[1]), float(home_xyz[2]))
        self._time_sec = 0.0
        self._target_yaw = _wrap_angle(float(initial_yaw))
        self._target_z = float(self.config.cruise_z_m)
        self._active_path = []
        self._active_path_3d = []
        self._progress_anchor = None
        self._progress_time = 0.0
        self._reloc_elapsed = 0.0
        self._reloc_spin_accum = 0.0
        self._reloc_nudging = False
        self._reloc_nudge_timer = 0.0
        self._inspect_accum = 0.0
        self._inspect_photos_taken = 0
        self._recovery_timer = 0.0
        self._recovery_turn_dir = 1.0
        self._avoid_retries = 0
        self._returning_home = False
        self._dock_settle_sec = 0.0
        self._dock_elapsed_sec = 0.0
        self.docked_home = False
        self.waypoints_visited = []
        self._prev_ahead_m = None
        self._prev_yaw = None
        self._dyn_close_streak = 0
        self._clear_active_trajectory()
        self.state = (
            MissionState.RELOCALIZE if need_relocalization else MissionState.PLAN_WAYPOINT
        )

    def command_return_home(self) -> None:
        """Abort remaining waypoints and return to the home pad (e.g. low battery)."""
        if self._returning_home or self.state in (
            MissionState.RETURN_HOME,
            MissionState.DOCKING,
            MissionState.COMPLETE,
            MissionState.FAILED,
        ):
            return
        self._queue.clear()
        self._active_wp = None
        self._active_path = []
        self._active_path_3d = []
        self._clear_active_trajectory()
        if self.config.enable_return_to_home:
            self._returning_home = True
            self._progress_anchor = None
            self._progress_time = self._time_sec
            self.state = MissionState.RETURN_HOME
        else:
            self.state = MissionState.COMPLETE

    def notify_relocalized(self, recovered_yaw: float) -> None:
        """Transition out of ``RELOCALIZE`` once pose consensus locks."""
        if self.state != MissionState.RELOCALIZE:
            return
        self._target_yaw = _wrap_angle(float(recovered_yaw))
        self._active_path = []
        self._active_path_3d = []
        self._clear_active_trajectory()
        self.state = MissionState.PLAN_WAYPOINT

    def notify_targets_found(self) -> None:
        """Return home early once all requested search targets are confirmed."""
        if not self.config.stop_on_find:
            return
        if self.state in (MissionState.RETURN_HOME, MissionState.DOCKING, MissionState.COMPLETE):
            return
        self._queue.clear()
        self._active_wp = None
        self._active_path = []
        self._active_path_3d = []
        self._clear_active_trajectory()
        if self.config.enable_return_to_home:
            self._returning_home = True
            self._progress_anchor = None
            self._progress_time = self._time_sec
            self.state = MissionState.RETURN_HOME
        else:
            self.state = MissionState.COMPLETE

    def _velocity_action(
        self,
        vx: float,
        vy: float,
        cur_z: float,
        target_z: float | None = None,
        is_3d: bool = False,
    ) -> np.ndarray:
        tz = self._target_z if target_z is None else float(target_z)
        vz_min = -0.42 if is_3d else -0.35
        vz = float(np.clip(1.8 * (tz - cur_z), vz_min, 0.45))
        vec = np.array([vx, vy, vz], dtype=np.float64)
        mag = float(np.linalg.norm(vec))
        if mag < 1e-4:
            return np.zeros((1, 4), dtype=np.float32)
        unit = vec / mag
        return np.array([[unit[0], unit[1], unit[2], min(1.0, mag)]], dtype=np.float32)

    def _compute_desired_z_25d(
        self,
        pos_xy: tuple[float, float],
        heading_yaw: float,
        grid: OccupancyGrid,
    ) -> float:
        cfg = self.config
        if not grid.config.enable_25d:
            return float(cfg.cruise_z_m)
        z_here = grid.required_altitude_at(
            pos_xy[0],
            pos_xy[1],
            cruise_z_m=cfg.cruise_z_m,
            clearance_margin_m=cfg.vertical_clearance_m,
            dilation_radius_m=cfg.altitude_dilation_m,
        )
        lx = pos_xy[0] + cfg.altitude_lookahead_m * math.cos(heading_yaw)
        ly = pos_xy[1] + cfg.altitude_lookahead_m * math.sin(heading_yaw)
        z_ahead = grid.required_altitude_at(
            lx,
            ly,
            cruise_z_m=cfg.cruise_z_m,
            clearance_margin_m=cfg.vertical_clearance_m,
            dilation_radius_m=cfg.altitude_dilation_m,
        )
        z_wp = z_here
        if self._active_path:
            wx, wy = self._active_path[0]
            if math.hypot(wx - pos_xy[0], wy - pos_xy[1]) <= 0.80:
                z_wp = grid.required_altitude_at(
                    wx,
                    wy,
                    cruise_z_m=cfg.cruise_z_m,
                    clearance_margin_m=cfg.vertical_clearance_m,
                    dilation_radius_m=cfg.altitude_dilation_m,
                )
        return float(min(cfg.max_flight_z_m, max(z_here, z_ahead, z_wp)))

    def _update_target_z(self, desired_z: float, dt: float) -> None:
        if desired_z >= self._target_z:
            self._target_z = desired_z
        else:
            self._target_z = max(desired_z, self._target_z - 0.35 * dt)

    def _plan_25d(
        self,
        pos_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        grid: OccupancyGrid,
    ) -> list[tuple[float, float]] | None:
        cfg = self.config
        gx, gy = goal_xy

        def _trim(path: list[tuple[float, float]] | None) -> list[tuple[float, float]] | None:
            if not path:
                return None
            if (
                len(path) > 1
                and math.hypot(path[0][0] - pos_xy[0], path[0][1] - pos_xy[1]) < cfg.waypoint_tol_m
            ):
                path = path[1:]
            if math.hypot(path[-1][0] - gx, path[-1][1] - gy) > 0.10:
                path = [*path, (gx, gy)]
            return path

        path = _trim(grid.plan_path_astar(pos_xy, goal_xy, robot_radius_m=cfg.robot_radius_m))
        if path:
            return path
        tight_r = max(0.16, cfg.robot_radius_m * 0.72)
        path = _trim(grid.plan_path_astar(pos_xy, goal_xy, robot_radius_m=tight_r))
        if path:
            return path
        for radius in (0.18, 0.32):
            for angle_idx in range(8):
                ang = (2.0 * math.pi * angle_idx) / 8.0
                alt_goal = (gx + radius * math.cos(ang), gy + radius * math.sin(ang))
                path = _trim(grid.plan_path_astar(pos_xy, alt_goal, robot_radius_m=tight_r))
                if path:
                    return path
        return None

    def _plan_3d(
        self,
        pos_xyz: tuple[float, float, float],
        goal_xyz: tuple[float, float, float],
        voxel_grid: VoxelGrid,
    ) -> list[tuple[float, float, float]] | None:
        cfg = self.config
        gx, gy, gz = goal_xyz

        def _trim(
            path: list[tuple[float, float, float]] | None,
        ) -> list[tuple[float, float, float]] | None:
            if not path:
                return None
            if (
                len(path) > 1
                and math.hypot(path[0][0] - pos_xyz[0], path[0][1] - pos_xyz[1])
                < cfg.waypoint_tol_m
                and abs(path[0][2] - pos_xyz[2]) < cfg.z_waypoint_tol_m
            ):
                path = path[1:]
            if math.hypot(path[-1][0] - gx, path[-1][1] - gy) > 0.14:
                path = [*path, (gx, gy, gz)]
            return path

        path = _trim(
            voxel_grid.plan_path_astar_3d(
                pos_xyz,
                goal_xyz,
                robot_radius_xy_m=cfg.robot_radius_m,
                robot_radius_z_m=cfg.robot_radius_z_m,
            )
        )
        if path:
            return path
        tight_xy = max(0.18, cfg.robot_radius_m * 0.72)
        tight_z = max(0.14, cfg.robot_radius_z_m * 0.75)
        for z_try in (gz, float(cfg.cruise_z_m), 0.75, 1.35):
            path = _trim(
                voxel_grid.plan_path_astar_3d(
                    pos_xyz,
                    (gx, gy, z_try),
                    robot_radius_xy_m=tight_xy,
                    robot_radius_z_m=tight_z,
                )
            )
            if path:
                return path
        return None

    def step(
        self,
        frame: CameraFrame,
        drone_pos: np.ndarray,
        drone_yaw: float,
        grid: OccupancyGrid,
        dt: float,
        voxel_grid: VoxelGrid | None = None,
        proximity_ring_m: tuple[float, float, float, float] | None = None,
    ) -> MissionCommand:
        """Compute one outer-loop mission velocity command and yaw setpoint."""
        cfg = self.config
        dt = max(1e-3, float(dt))
        self._time_sec += dt
        pos = np.asarray(drone_pos, dtype=np.float64)
        pos_xy = (float(pos[0]), float(pos[1]))
        pos_xyz = (float(pos[0]), float(pos[1]), float(pos[2]))
        ahead_m, left_m, right_m = _depth_sector_stats(frame.depth_m)
        yaw_rate = (
            0.0 if self._prev_yaw is None else abs(_wrap_angle(drone_yaw - self._prev_yaw)) / dt
        )
        closing_v = 0.0 if self._prev_ahead_m is None else (self._prev_ahead_m - ahead_m) / dt
        is_continuous_close = (
            self._prev_ahead_m is not None
            and yaw_rate < 0.35
            and ahead_m < cfg.dynamic_avoid_m
            and self._prev_ahead_m < (cfg.dynamic_avoid_m + 0.35)
            and cfg.dynamic_closing_speed_m_s < closing_v < 2.5
        )
        self._dyn_close_streak = (self._dyn_close_streak + 1) if is_continuous_close else 0
        self._prev_ahead_m = ahead_m
        self._prev_yaw = drone_yaw
        max_yaw_step = cfg.yaw_rate_rad_s * dt
        use_3d = voxel_grid is not None
        capture_tag: str | None = None

        target_xy: tuple[float, float] | None = (
            self._active_path[0]
            if self._active_path
            else (
                (self._home_xyz[0], self._home_xyz[1])
                if self.state == MissionState.RETURN_HOME
                else None
            )
        )
        turning_in_place = False
        if (
            self.state == MissionState.RETURN_HOME
            and target_xy is not None
            and math.hypot(target_xy[0] - pos_xy[0], target_xy[1] - pos_xy[1]) > 0.08
        ):
            des_yaw = math.atan2(target_xy[1] - pos_xy[1], target_xy[0] - pos_xy[0])
            turning_in_place = abs(_wrap_angle(des_yaw - drone_yaw)) > 0.60
        static_thresh = 0.22 if turning_in_place else cfg.safety_stop_m
        close_static = ahead_m < static_thresh
        close_dynamic = cfg.enable_dynamic_avoidance and (self._dyn_close_streak >= 2)
        if (
            self.state
            in (MissionState.NAVIGATE_WAYPOINT, MissionState.RETURN_HOME)
            and (close_static or close_dynamic)
        ):
            self.state = MissionState.AVOID_RECOVERY
            self._recovery_timer = 0.65
            self._recovery_turn_dir = 1.0 if left_m >= right_m else -1.0

        if self.state == MissionState.RELOCALIZE:
            self._reloc_elapsed += dt
            self._target_z = float(cfg.cruise_z_m)
            if self._reloc_elapsed >= cfg.relocalize_timeout_sec:
                self.state = MissionState.FAILED
                action = self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=use_3d)
            elif self._reloc_nudging:
                self._reloc_nudge_timer -= dt
                if ahead_m > 0.75:
                    nudge_v = 0.35 * cfg.cruise_speed_scale
                    vx = nudge_v * math.cos(drone_yaw)
                    vy = nudge_v * math.sin(drone_yaw)
                else:
                    vx, vy = 0.0, 0.0
                    self._reloc_nudge_timer = 0.0
                action = self._velocity_action(vx, vy, float(pos[2]), is_3d=use_3d)
                if self._reloc_nudge_timer <= 0.0:
                    self._reloc_nudging = False
                    self._reloc_spin_accum = 0.0
            else:
                spin_step = cfg.relocalize_yaw_rate_rad_s * dt
                self._target_yaw = _wrap_angle(self._target_yaw + spin_step)
                self._reloc_spin_accum += spin_step
                action = self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=use_3d)
                if self._reloc_spin_accum >= (2.0 * math.pi + 0.25) and ahead_m > 0.90:
                    self._reloc_nudging = True
                    self._reloc_nudge_timer = 1.1

        elif self.state == MissionState.AVOID_RECOVERY:
            self._recovery_timer -= dt
            self._target_yaw = _wrap_angle(
                self._target_yaw + self._recovery_turn_dir * max_yaw_step
            )
            if cfg.enable_dynamic_avoidance:
                if ahead_m < cfg.dynamic_avoid_m:
                    side_angle = drone_yaw + self._recovery_turn_dir * (math.pi * 0.5)
                    side_speed = 0.30 * cfg.cruise_speed_scale
                    vx = side_speed * math.cos(side_angle)
                    vy = side_speed * math.sin(side_angle)
                else:
                    vx = 0.0
                    vy = 0.0
                if ahead_m < max(cfg.safety_backup_m, cfg.safety_stop_m):
                    back_speed = 0.25 * cfg.cruise_speed_scale
                    vx -= back_speed * math.cos(drone_yaw)
                    vy -= back_speed * math.sin(drone_yaw)
            else:
                vx = 0.0
                vy = 0.0
                if ahead_m < cfg.safety_backup_m:
                    back_speed = 0.25 * cfg.cruise_speed_scale
                    vx = -back_speed * math.cos(drone_yaw)
                    vy = -back_speed * math.sin(drone_yaw)
            action = self._velocity_action(vx, vy, float(pos[2]), is_3d=use_3d)
            if self._recovery_timer <= 0.0 and ahead_m >= cfg.safety_stop_m:
                if self._returning_home:
                    self._active_path = []
                    self._active_path_3d = []
                    self._clear_active_trajectory()
                    self._progress_anchor = None
                    self._progress_time = self._time_sec
                    self.state = MissionState.RETURN_HOME
                else:
                    # Replan to the interrupted waypoint: an empty path means "arrived".
                    self._active_path = []
                    self._active_path_3d = []
                    self._clear_active_trajectory()
                    # Give up (without marking it visited) if it stays blocked.
                    self._avoid_retries += 1
                    if self._active_wp is not None:
                        if self._avoid_retries <= cfg.max_avoid_retries:
                            self._queue.insert(0, self._active_wp)
                        else:
                            self._avoid_retries = 0
                        self._active_wp = None
                    self.state = MissionState.PLAN_WAYPOINT

        elif self.state == MissionState.PLAN_WAYPOINT:
            action = self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=use_3d)
            planned = False
            while self._queue:
                wp = self._queue.pop(0)
                if use_3d and voxel_grid is not None:
                    p3 = self._plan_3d(pos_xyz, wp.xyz, voxel_grid)
                    if p3:
                        self._active_wp = wp
                        self._set_path_3d(pos_xyz, p3, voxel_grid)
                        self._progress_anchor = np.array(pos_xyz, dtype=np.float64)
                        self._progress_time = self._time_sec
                        self.state = MissionState.NAVIGATE_WAYPOINT
                        planned = True
                        break
                else:
                    p2 = self._plan_25d(pos_xy, (wp.xyz[0], wp.xyz[1]), grid)
                    if p2:
                        self._active_wp = wp
                        self._set_path_25d(pos_xy, p2, grid, cur_z=float(pos[2]))
                        self._progress_anchor = np.array(pos_xy, dtype=np.float64)
                        self._progress_time = self._time_sec
                        self.state = MissionState.NAVIGATE_WAYPOINT
                        planned = True
                        break
            if not planned:
                self._active_wp = None
                self._active_path = []
                self._active_path_3d = []
                if cfg.enable_return_to_home:
                    self._returning_home = True
                    self._progress_anchor = None
                    self._progress_time = self._time_sec
                    self.state = MissionState.RETURN_HOME
                else:
                    self.state = MissionState.COMPLETE

        elif self.state == MissionState.NAVIGATE_WAYPOINT:
            action = self._follow_path(
                pos=pos,
                pos_xy=pos_xy,
                pos_xyz=pos_xyz,
                drone_yaw=drone_yaw,
                grid=grid,
                voxel_grid=voxel_grid,
                dt=dt,
                max_yaw_step=max_yaw_step,
                is_home=False,
            )

        elif self.state == MissionState.INSPECT_WAYPOINT:
            spin_step = cfg.relocalize_yaw_rate_rad_s * dt
            self._target_yaw = _wrap_angle(self._target_yaw + spin_step)
            self._inspect_accum += spin_step
            if (
                cfg.mission_type == MissionType.PATROL
                and self._active_wp is not None
                and cfg.inspect_photos_per_waypoint > 0
            ):
                interval = (2.0 * math.pi) / float(cfg.inspect_photos_per_waypoint)
                target_idx = int(self._inspect_accum / interval)
                if (
                    self._inspect_photos_taken < cfg.inspect_photos_per_waypoint
                    and target_idx >= self._inspect_photos_taken
                ):
                    capture_tag = f"{self._active_wp.name}_{self._inspect_photos_taken}"
                    self._inspect_photos_taken += 1
            action = self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=use_3d)
            if self._inspect_accum >= (2.0 * math.pi + 0.10):
                self._active_wp = None
                self.state = MissionState.PLAN_WAYPOINT

        elif self.state == MissionState.RETURN_HOME:
            hx, hy, hz = self._home_xyz
            home_dist = math.hypot(hx - pos_xy[0], hy - pos_xy[1])
            if home_dist <= cfg.home_arrive_tol_m:
                self._active_path = []
                self._active_path_3d = []
                self._clear_active_trajectory()
                self._dock_settle_sec = 0.0
                self._dock_elapsed_sec = 0.0
                self.state = MissionState.DOCKING
                action = self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=use_3d)
            else:
                if use_3d and voxel_grid is not None and not self._active_path_3d:
                    p3 = self._plan_3d(pos_xyz, (hx, hy, hz), voxel_grid)
                    if p3:
                        self._set_path_3d(pos_xyz, p3, voxel_grid)
                    else:
                        self._set_path_3d(pos_xyz, [(hx, hy, hz)], voxel_grid)
                elif not use_3d and not self._active_path:
                    p2 = self._plan_25d(pos_xy, (hx, hy), grid)
                    if not p2:
                        # Retry from a slightly nudged start cell inside free space.
                        for radius in (0.20, 0.40):
                            for angle_idx in range(8):
                                ang = (2.0 * math.pi * angle_idx) / 8.0
                                alt_s = (
                                    pos_xy[0] + radius * math.cos(ang),
                                    pos_xy[1] + radius * math.sin(ang),
                                )
                                p2 = self._plan_25d(alt_s, (hx, hy), grid)
                                if p2:
                                    break
                            if p2:
                                break
                    if p2:
                        self._set_path_25d(pos_xy, p2, grid, cur_z=float(pos[2]))
                    elif home_dist <= 0.85:
                        self._set_path_25d(pos_xy, [(hx, hy)], grid, cur_z=float(pos[2]))
                    else:
                        self.state = MissionState.FAILED
                if self.state == MissionState.RETURN_HOME:
                    action = self._follow_path(
                        pos=pos,
                        pos_xy=pos_xy,
                        pos_xyz=pos_xyz,
                        drone_yaw=drone_yaw,
                        grid=grid,
                        voxel_grid=voxel_grid,
                        dt=dt,
                        max_yaw_step=max_yaw_step,
                        is_home=True,
                    )
                else:
                    action = self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=use_3d)

        elif self.state == MissionState.DOCKING:
            self._dock_elapsed_sec += dt
            hx, hy, _ = self._home_xyz
            dx = hx - pos_xy[0]
            dy = hy - pos_xy[1]
            dist = math.hypot(dx, dy)
            max_dock_v = 0.25 * cfg.cruise_speed_scale
            vx = float(np.clip(0.8 * dx, -max_dock_v, max_dock_v))
            vy = float(np.clip(0.8 * dy, -max_dock_v, max_dock_v))
            if dist <= 0.35:
                self._update_target_z(float(cfg.dock_z_m), dt)
            action = self._velocity_action(vx, vy, float(pos[2]), is_3d=use_3d)
            settled = dist <= cfg.dock_xy_tol_m and abs(float(pos[2]) - cfg.dock_z_m) <= 0.08
            if settled:
                self._dock_settle_sec += dt
            else:
                self._dock_settle_sec = 0.0
            if (
                self._dock_settle_sec >= cfg.dock_hold_sec
                or self._dock_elapsed_sec >= cfg.dock_timeout_sec
            ):
                self.docked_home = bool(dist <= max(cfg.dock_xy_tol_m * 1.5, 0.38))
                self.state = MissionState.COMPLETE

        elif self.state == MissionState.FAILED:
            action = self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=use_3d)

        else:  # COMPLETE
            hold_z = cfg.dock_z_m if self.docked_home else cfg.cruise_z_m
            self._target_z = float(hold_z)
            action = self._velocity_action(0.0, 0.0, float(pos[2]), target_z=hold_z, is_3d=use_3d)

        if self.state not in (MissionState.DOCKING, MissionState.COMPLETE, MissionState.FAILED):
            action = _apply_proximity_repulsion(
                action=action,
                drone_yaw=drone_yaw,
                proximity_ring_m=proximity_ring_m,
                cur_z=float(pos[2]),
                target_z=self._target_z,
                is_3d=use_3d,
            )

        return MissionCommand(
            action=action,
            target_yaw=self._target_yaw,
            state=self.state,
            active_waypoint_name=(None if self._active_wp is None else self._active_wp.name),
            active_path=tuple(self._active_path),
            active_path_3d=tuple(self._active_path_3d),
            min_depth_ahead_m=ahead_m,
            capture_photo_tag=capture_tag,
            lookahead_point=self._last_lookahead,
            cross_track_error_m=self._last_cte,
        )

    def _follow_path(
        self,
        pos: np.ndarray,
        pos_xy: tuple[float, float],
        pos_xyz: tuple[float, float, float],
        drone_yaw: float,
        grid: OccupancyGrid,
        voxel_grid: VoxelGrid | None,
        dt: float,
        max_yaw_step: float,
        is_home: bool,
    ) -> np.ndarray:
        cfg = self.config
        use_3d = voxel_grid is not None
        anchor_vec = np.array(pos_xyz if use_3d else pos_xy, dtype=np.float64)
        if self._progress_anchor is None or self._progress_anchor.shape != anchor_vec.shape:
            self._progress_anchor = anchor_vec
            self._progress_time = self._time_sec
        elif float(np.linalg.norm(anchor_vec - self._progress_anchor)) >= 0.18:
            self._progress_anchor = anchor_vec
            self._progress_time = self._time_sec
        elif (self._time_sec - self._progress_time) >= cfg.stuck_timeout_sec:
            if is_home:
                self._active_path = []
                self._active_path_3d = []
                self._clear_active_trajectory()
                self._progress_anchor = None
                self._progress_time = self._time_sec
                return self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=use_3d)
            else:
                self._active_wp = None
                self._avoid_retries = 0
                self._active_path = []
                self._active_path_3d = []
                self._clear_active_trajectory()
                self.state = MissionState.PLAN_WAYPOINT
                return self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=use_3d)

        if cfg.enable_smooth_pursuit and self._active_trajectory is not None:
            if use_3d and voxel_grid is not None:
                pcmd = self._pursuit.compute_command(
                    pos_xyz=pos_xyz,
                    drone_yaw=drone_yaw,
                    trajectory=self._active_trajectory,
                    cruise_speed_scale=cfg.cruise_speed_scale,
                    dt=dt,
                    is_3d=True,
                    min_flight_z_m=cfg.min_flight_z_m,
                    max_flight_z_m=cfg.max_flight_z_m,
                    climb_gate_m=cfg.climb_gate_m,
                )
                self._last_lookahead = pcmd.lookahead_point
                self._last_cte = pcmd.cross_track_error_m
                self._target_z = pcmd.target_z
            else:
                desired_z = self._compute_desired_z_25d(pos_xy, drone_yaw, grid)
                if grid.config.enable_25d:
                    _, s_cur, _ = self._active_trajectory.project_point(
                        (pos_xy[0], pos_xy[1], float(pos[2])),
                        min_index=self._pursuit._closest_idx,
                    )
                    for ds in (0.25, 0.50):
                        look_pt, _, _ = self._active_trajectory.sample_at_arc_length(s_cur + ds)
                        z_la = grid.required_altitude_at(
                            float(look_pt[0]),
                            float(look_pt[1]),
                            cruise_z_m=cfg.cruise_z_m,
                            clearance_margin_m=cfg.vertical_clearance_m,
                            dilation_radius_m=cfg.altitude_dilation_m,
                        )
                        desired_z = max(desired_z, z_la)
                    desired_z = float(min(cfg.max_flight_z_m, desired_z))
                self._update_target_z(desired_z, dt)
                pcmd = self._pursuit.compute_command(
                    pos_xyz=(pos_xy[0], pos_xy[1], float(pos[2])),
                    drone_yaw=drone_yaw,
                    trajectory=self._active_trajectory,
                    cruise_speed_scale=cfg.cruise_speed_scale,
                    dt=dt,
                    is_3d=False,
                    min_flight_z_m=cfg.min_flight_z_m,
                    max_flight_z_m=cfg.max_flight_z_m,
                    climb_gate_m=cfg.climb_gate_m,
                    desired_z_override=self._target_z,
                )
                self._last_lookahead = pcmd.lookahead_point
                self._last_cte = pcmd.cross_track_error_m

            if pcmd.arrived:
                self._active_path = []
                self._active_path_3d = []
                self._clear_active_trajectory()
                if is_home:
                    home_d = math.hypot(
                        self._home_xyz[0] - pos_xy[0],
                        self._home_xyz[1] - pos_xy[1],
                    )
                    if home_d <= max(cfg.home_arrive_tol_m, 0.65):
                        self._dock_settle_sec = 0.0
                        self._dock_elapsed_sec = 0.0
                        self.state = MissionState.DOCKING
                else:
                    if self._active_wp is not None:
                        self.waypoints_visited.append(self._active_wp.name)
                    self._avoid_retries = 0
                    self._inspect_accum = 0.0
                    self._inspect_photos_taken = 0
                    self.state = MissionState.INSPECT_WAYPOINT
                return self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=use_3d)

            self._target_yaw = _step_yaw(self._target_yaw, pcmd.desired_yaw, max_yaw_step)
            return self._velocity_action(pcmd.vx, pcmd.vy, float(pos[2]), is_3d=use_3d)

        if use_3d and voxel_grid is not None:
            while self._active_path_3d:
                wx, wy, wz = self._active_path_3d[0]
                if (
                    math.hypot(wx - pos_xyz[0], wy - pos_xyz[1]) <= cfg.waypoint_tol_m
                    and abs(wz - pos_xyz[2]) <= cfg.z_waypoint_tol_m
                ):
                    self._active_path_3d.pop(0)
                    if self._active_path:
                        self._active_path.pop(0)
                else:
                    break
            if not self._active_path_3d:
                if is_home:
                    home_d = math.hypot(
                        self._home_xyz[0] - pos_xy[0],
                        self._home_xyz[1] - pos_xy[1],
                    )
                    if home_d <= max(cfg.home_arrive_tol_m, 0.65):
                        self._dock_settle_sec = 0.0
                        self._dock_elapsed_sec = 0.0
                        self.state = MissionState.DOCKING
                else:
                    if self._active_wp is not None:
                        self.waypoints_visited.append(self._active_wp.name)
                    self._avoid_retries = 0
                    self._inspect_accum = 0.0
                    self._inspect_photos_taken = 0
                    self.state = MissionState.INSPECT_WAYPOINT
                return self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=True)

            wx, wy, wz = self._active_path_3d[0]
            dx, dy = wx - pos_xyz[0], wy - pos_xyz[1]
            dist_xy = math.hypot(dx, dy)
            desired_z = float(np.clip(wz, cfg.min_flight_z_m, cfg.max_flight_z_m))
            self._target_z = desired_z
            if dist_xy > 0.08:
                desired_yaw = math.atan2(dy, dx)
                self._target_yaw = _step_yaw(self._target_yaw, desired_yaw, max_yaw_step)
                yaw_err = abs(_wrap_angle(desired_yaw - drone_yaw))
            else:
                yaw_err = 0.0
            if abs(desired_z - float(pos[2])) > cfg.climb_gate_m or yaw_err > 0.60:
                speed = 0.0
            else:
                speed = cfg.cruise_speed_scale * max(0.0, math.cos(yaw_err))
                if dist_xy < 0.45:
                    speed *= max(0.35, dist_xy / 0.45)
            vx = speed * (dx / dist_xy) if dist_xy > 1e-6 else 0.0
            vy = speed * (dy / dist_xy) if dist_xy > 1e-6 else 0.0
            return self._velocity_action(vx, vy, float(pos[2]), is_3d=True)

        # 2.5D path following.
        while self._active_path:
            wx, wy = self._active_path[0]
            if math.hypot(wx - pos_xy[0], wy - pos_xy[1]) <= cfg.waypoint_tol_m:
                self._active_path.pop(0)
            else:
                break
        if not self._active_path:
            if is_home:
                home_d = math.hypot(self._home_xyz[0] - pos_xy[0], self._home_xyz[1] - pos_xy[1])
                if home_d <= max(cfg.home_arrive_tol_m, 0.65):
                    self._dock_settle_sec = 0.0
                    self._dock_elapsed_sec = 0.0
                    self.state = MissionState.DOCKING
            else:
                if self._active_wp is not None:
                    self.waypoints_visited.append(self._active_wp.name)
                self._avoid_retries = 0
                self._inspect_accum = 0.0
                self._inspect_photos_taken = 0
                self.state = MissionState.INSPECT_WAYPOINT
            return self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=False)

        wx, wy = self._active_path[0]
        dx, dy = wx - pos_xy[0], wy - pos_xy[1]
        dist = math.hypot(dx, dy)
        desired_yaw = math.atan2(dy, dx)
        self._target_yaw = _step_yaw(self._target_yaw, desired_yaw, max_yaw_step)
        desired_z = self._compute_desired_z_25d(pos_xy, desired_yaw, grid)
        self._update_target_z(desired_z, dt)
        yaw_err = abs(_wrap_angle(desired_yaw - drone_yaw))
        if (desired_z - float(pos[2])) > cfg.climb_gate_m or yaw_err > 0.60:
            speed = 0.0
        else:
            speed = cfg.cruise_speed_scale * max(0.0, math.cos(yaw_err))
            if dist < 0.45:
                speed *= max(0.35, dist / 0.45)
        vx = speed * (dx / dist) if dist > 1e-6 else 0.0
        vy = speed * (dy / dist) if dist > 1e-6 else 0.0
        return self._velocity_action(vx, vy, float(pos[2]), is_3d=False)
