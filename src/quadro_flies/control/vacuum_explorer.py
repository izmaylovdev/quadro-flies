"""Classical zero-ML frontier-based robot-vacuum autonomous explorer."""

from __future__ import annotations

import math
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
from quadro_flies.mapping.occupancy_grid import FrontierCluster, OccupancyGrid
from quadro_flies.mapping.voxel_grid import FrontierCluster3D, VoxelGrid
from quadro_flies.sensors.pov_camera import CameraFrame


class ExplorerState(str, Enum):
    """Finite-state machine modes for autonomous room exploration."""

    INITIAL_SCAN = "INITIAL_SCAN"
    PLAN_FRONTIER = "PLAN_FRONTIER"
    NAVIGATE = "NAVIGATE"
    RESCAN = "RESCAN"
    AVOID_RECOVERY = "AVOID_RECOVERY"
    RETURN_HOME = "RETURN_HOME"
    DOCKING = "DOCKING"
    COMPLETE = "COMPLETE"


@dataclass(frozen=True)
class ExplorerConfig:
    """Tuning parameters for the classical frontier explorer."""

    cruise_z_m: float = 1.0
    cruise_speed_scale: float = 0.80
    yaw_rate_rad_s: float = 1.4
    robot_radius_m: float = 0.28
    safety_stop_m: float = 0.48
    safety_backup_m: float = 0.34
    enable_dynamic_avoidance: bool = False
    dynamic_avoid_m: float = 0.80
    dynamic_closing_speed_m_s: float = 0.30
    waypoint_tol_m: float = 0.22
    target_coverage: float = 0.97
    replan_interval_sec: float = 2.5
    stuck_timeout_sec: float = 3.0
    rescan_sweep_rad: float = math.pi * 0.5
    blacklist_radius_m: float = 0.35
    blacklist_ttl_sec: float = 12.0
    room_x_bounds: tuple[float, float] = (-2.5, 2.5)
    room_y_bounds: tuple[float, float] = (-2.5, 2.5)
    enable_return_to_home: bool = True
    dock_z_m: float = 0.18
    home_arrive_tol_m: float = 0.30
    dock_xy_tol_m: float = 0.24
    dock_hold_sec: float = 0.40
    dock_timeout_sec: float = 5.0
    vertical_clearance_m: float = 0.35
    min_flight_z_m: float = 0.35
    max_flight_z_m: float = 1.85
    z_waypoint_tol_m: float = 0.20
    robot_radius_z_m: float = 0.20
    climb_gate_m: float = 0.12
    altitude_dilation_m: float = 0.42
    altitude_lookahead_m: float = 0.45
    enable_smooth_pursuit: bool = True
    spline_type: str = "min_snap"
    lookahead_min_m: float = 0.35
    lookahead_max_m: float = 0.85


@dataclass(frozen=True)
class ExplorerCommand:
    """Velocity/yaw output and diagnostic state for one outer vision tick."""

    action: np.ndarray                         # (1, 4) float32 for ActionType.VEL
    target_yaw: float
    state: ExplorerState
    active_path: tuple[tuple[float, float], ...]
    frontiers: tuple[FrontierCluster, ...]
    min_depth_ahead_m: float
    coverage_ratio: float
    active_path_3d: tuple[tuple[float, float, float], ...] = ()
    frontiers_3d: tuple[FrontierCluster3D, ...] = ()
    lookahead_point: tuple[float, float, float] | None = None
    cross_track_error_m: float | None = None


def _wrap_angle(angle_rad: float) -> float:
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def _step_yaw(current_rad: float, desired_rad: float, max_delta_rad: float) -> float:
    err = _wrap_angle(desired_rad - current_rad)
    delta = max(-max_delta_rad, min(max_delta_rad, err))
    return _wrap_angle(current_rad + delta)


def _depth_sector_stats(depth_m: np.ndarray) -> tuple[float, float, float]:
    """Return ``(ahead_5pct_m, left_median_m, right_median_m)`` (NaN-safe)."""
    h, w = depth_m.shape[:2]
    y0 = int(h * 0.30)
    y1 = max(y0 + 1, int(h * 0.70))
    band = depth_m[y0:y1, :]
    t1 = max(1, w // 3)
    t2 = max(t1 + 1, (2 * w) // 3)
    left = band[:, :t1]
    center = band[:, t1:t2]
    right = band[:, t2:]
    c_fin = center[np.isfinite(center)]
    l_fin = left[np.isfinite(left)]
    r_fin = right[np.isfinite(right)]
    ahead_5pct = float(np.percentile(c_fin, 5)) if c_fin.size > 0 else 10.0
    left_med = float(np.median(l_fin)) if l_fin.size > 0 else 10.0
    right_med = float(np.median(r_fin)) if r_fin.size > 0 else 10.0
    return ahead_5pct, left_med, right_med


def _apply_proximity_repulsion(
    action: np.ndarray,
    drone_yaw: float,
    proximity_ring_m: tuple[float, float, float, float] | None,
    cur_z: float,
    target_z: float,
    is_3d: bool = False,
    trigger_m: float = 0.58,
    max_push: float = 0.75,
) -> np.ndarray:
    """Blend artificial potential-field repulsion from 4-way ToF ring into velocity."""
    if proximity_ring_m is None:
        return action
    front_m, left_m, back_m, right_m = proximity_ring_m

    def _push(d: float) -> float:
        if not math.isfinite(d) or d >= trigger_m:
            return 0.0
        return max_push * ((trigger_m - max(0.0, d)) / trigger_m)

    rx_b = _push(back_m) - _push(front_m)
    ry_b = _push(right_m) - _push(left_m)
    if math.hypot(rx_b, ry_b) <= 1e-4:
        return action

    cy, sy = math.cos(drone_yaw), math.sin(drone_yaw)
    rx_w = cy * rx_b - sy * ry_b
    ry_w = sy * rx_b + cy * ry_b
    cur_speed = float(action[0, 3])
    vx = float(action[0, 0]) * cur_speed + rx_w
    vy = float(action[0, 1]) * cur_speed + ry_w
    vz_min = -0.42 if is_3d else -0.35
    vz = float(np.clip(1.8 * (float(target_z) - float(cur_z)), vz_min, 0.45))
    vec = np.array([vx, vy, vz], dtype=np.float64)
    mag = float(np.linalg.norm(vec))
    if mag < 1e-4:
        return np.zeros((1, 4), dtype=np.float32)
    unit = vec / mag
    return np.array([[unit[0], unit[1], unit[2], float(np.clip(mag, 0.0, 1.0))]], dtype=np.float32)


class VacuumExplorer:
    """Zero-ML frontier-based autonomous explorer with a reactive depth shield.

    State machine:
    1. ``INITIAL_SCAN``: spin 360 deg in place to seed the local map.
    2. ``PLAN_FRONTIER``: score free/unknown boundary clusters and run A*.
    3. ``NAVIGATE``: turn toward each waypoint, fly forward while holding altitude.
    4. ``RESCAN``: quick side-to-side look-around upon reaching a frontier.
    5. ``AVOID_RECOVERY``: halt/back up if depth ahead drops below safety margin.
    6. ``RETURN_HOME``: plan A* path back to takeoff pad when mapping finishes.
    7. ``DOCKING``: center over home pad and descend gently to ``dock_z_m``.
    8. ``COMPLETE``: hover steadily when docked or exploration is finished.
    """

    def __init__(self, config: ExplorerConfig | None = None) -> None:
        self.config = config or ExplorerConfig()
        self.state = ExplorerState.INITIAL_SCAN
        self._time_sec = 0.0
        self._target_yaw = 0.0
        self._target_z = float(self.config.cruise_z_m)
        self._initialized = False
        self._scan_accum_rad = 0.0
        self._rescan_origin_yaw = 0.0
        self._rescan_phase = 0
        self._recovery_timer = 0.0
        self._recovery_turn_dir = 1.0
        self._active_path: list[tuple[float, float]] = []
        self._active_goal: tuple[float, float] | None = None
        self._frontiers: list[FrontierCluster] = []
        self._active_path_3d: list[tuple[float, float, float]] = []
        self._active_goal_3d: tuple[float, float, float] | None = None
        self._frontiers_3d: list[FrontierCluster3D] = []
        self._blacklist_3d: list[tuple[float, float, float, float]] = []
        self._last_plan_time = -999.0
        self._progress_anchor: np.ndarray | None = None
        self._progress_time = 0.0
        self._blacklist: list[tuple[float, float, float]] = []  # (x, y, expires_at)
        self._replan_retries = 0
        self._home_xy: tuple[float, float] | None = None
        self._returning_home = False
        self._dock_settle_sec = 0.0
        self._dock_elapsed_sec = 0.0
        self.docked_home = False
        self._map_dirty = False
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

    def reset(
        self,
        initial_yaw: float = 0.0,
        home_xy: tuple[float, float] | None = None,
    ) -> None:
        """Reset explorer state for a new flight."""
        self.state = ExplorerState.INITIAL_SCAN
        self._time_sec = 0.0
        self._target_yaw = float(initial_yaw)
        self._target_z = float(self.config.cruise_z_m)
        self._initialized = True
        self._scan_accum_rad = 0.0
        self._rescan_origin_yaw = float(initial_yaw)
        self._rescan_phase = 0
        self._recovery_timer = 0.0
        self._recovery_turn_dir = 1.0
        self._active_path = []
        self._active_goal = None
        self._frontiers = []
        self._active_path_3d = []
        self._active_goal_3d = None
        self._frontiers_3d = []
        self._blacklist_3d = []
        self._last_plan_time = -999.0
        self._progress_anchor = None
        self._progress_time = 0.0
        self._blacklist = []
        self._replan_retries = 0
        self._home_xy = None if home_xy is None else (float(home_xy[0]), float(home_xy[1]))
        self._returning_home = False
        self._dock_settle_sec = 0.0
        self._dock_elapsed_sec = 0.0
        self.docked_home = False
        self._map_dirty = False
        self._prev_ahead_m = None
        self._prev_yaw = None
        self._dyn_close_streak = 0
        self._clear_active_trajectory()

    def _clear_active_trajectory(self) -> None:
        self._active_trajectory = None
        self._pursuit.reset()
        self._last_lookahead = None
        self._last_cte = None

    def _set_path_2d(
        self,
        pos_xy: tuple[float, float],
        path: list[tuple[float, float]],
        grid: OccupancyGrid,
        cur_z: float,
    ) -> None:
        cfg = self.config
        if not cfg.enable_smooth_pursuit or not path:
            self._active_path = list(path)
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
        self._last_lookahead = None
        self._last_cte = None

    def _follow_2d_pursuit(
        self,
        pos: np.ndarray,
        pos_xy: tuple[float, float],
        drone_yaw: float,
        grid: OccupancyGrid,
        dt: float,
        max_yaw_step: float,
    ) -> tuple[np.ndarray, bool]:
        """Step LookaheadPursuitController on the active 2D/2.5D spline."""
        cfg = self.config
        assert self._active_trajectory is not None
        desired_z = self._compute_desired_z(pos_xy, drone_yaw, grid)
        if grid.config.enable_25d:
            idx_cur, s_cur, _ = self._active_trajectory.project_point(
                (pos_xy[0], pos_xy[1], float(pos[2])),
                min_index=self._pursuit._closest_idx,
            )
            _ = idx_cur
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
            return self._velocity_action(0.0, 0.0, float(pos[2])), True
        self._target_yaw = _step_yaw(self._target_yaw, pcmd.desired_yaw, max_yaw_step)
        return self._velocity_action(pcmd.vx, pcmd.vy, float(pos[2])), False

    def _follow_3d_pursuit(
        self,
        pos: np.ndarray,
        pos_xyz: tuple[float, float, float],
        drone_yaw: float,
        dt: float,
        max_yaw_step: float,
    ) -> tuple[np.ndarray, bool]:
        """Step LookaheadPursuitController on the active 3D spline."""
        cfg = self.config
        assert self._active_trajectory is not None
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
        if pcmd.arrived:
            return self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=True), True
        self._target_yaw = _step_yaw(self._target_yaw, pcmd.desired_yaw, max_yaw_step)
        return self._velocity_action(pcmd.vx, pcmd.vy, float(pos[2]), is_3d=True), False

    def command_return_home(self) -> None:
        """Interrupt exploration and navigate back to the home docking pad."""
        if self._returning_home or self.state in (
            ExplorerState.RETURN_HOME,
            ExplorerState.DOCKING,
            ExplorerState.COMPLETE,
        ):
            return
        self._returning_home = True
        self._active_path = []
        self._active_goal = self._home_xy
        self._frontiers = []
        self._active_path_3d = []
        self._active_goal_3d = (
            None
            if self._home_xy is None
            else (self._home_xy[0], self._home_xy[1], float(self.config.cruise_z_m))
        )
        self._frontiers_3d = []
        self._clear_active_trajectory()
        self.state = ExplorerState.RETURN_HOME

    def notify_map_updated(self) -> None:
        """Signal that loop closure rebuilt the map so active paths should replan."""
        self._map_dirty = True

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
        speed = float(np.clip(mag, 0.0, 1.0))
        return np.array([[unit[0], unit[1], unit[2], speed]], dtype=np.float32)

    def _compute_desired_z(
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

    def _plan_path_to_home(
        self,
        pos_xy: tuple[float, float],
        grid: OccupancyGrid,
    ) -> bool:
        if self._home_xy is None:
            return False
        cfg = self.config
        hx, hy = self._home_xy
        self._last_plan_time = self._time_sec

        def _accept_path(path: list[tuple[float, float]] | None) -> bool:
            if not path:
                return False
            if len(path) > 1 and math.hypot(
                path[0][0] - pos_xy[0], path[0][1] - pos_xy[1]
            ) < cfg.waypoint_tol_m:
                path = path[1:]
            if math.hypot(path[-1][0] - hx, path[-1][1] - hy) > 0.08:
                path = [*path, (hx, hy)]
            self._set_path_2d(pos_xy, path, grid, cur_z=float(self.config.cruise_z_m))
            self._active_goal = (hx, hy)
            self._progress_anchor = np.array(pos_xy, dtype=np.float64)
            self._progress_time = self._time_sec
            return True

        if _accept_path(
            grid.plan_path_astar(pos_xy, (hx, hy), robot_radius_m=cfg.robot_radius_m)
        ):
            return True

        tight_r = max(0.16, cfg.robot_radius_m * 0.72)
        if _accept_path(grid.plan_path_astar(pos_xy, (hx, hy), robot_radius_m=tight_r)):
            return True

        for radius in (0.15, 0.30, 0.45):
            for angle_idx in range(8):
                ang = (2.0 * math.pi * angle_idx) / 8.0
                alt_goal = (hx + radius * math.cos(ang), hy + radius * math.sin(ang))
                if _accept_path(
                    grid.plan_path_astar(pos_xy, alt_goal, robot_radius_m=tight_r)
                ):
                    return True
        return False

    def _is_blacklisted(self, pt: tuple[float, float]) -> bool:
        self._blacklist = [b for b in self._blacklist if b[2] > self._time_sec]
        r = self.config.blacklist_radius_m
        for bx, by, _ in self._blacklist:
            if math.hypot(pt[0] - bx, pt[1] - by) <= r:
                return True
        return False

    def _blacklist_goal(self, pt: tuple[float, float] | None) -> None:
        if pt is None:
            return
        self._blacklist.append((pt[0], pt[1], self._time_sec + self.config.blacklist_ttl_sec))

    def _plan_next_frontier(
        self,
        pos_xy: tuple[float, float],
        grid: OccupancyGrid,
        coverage: float,
    ) -> bool:
        cfg = self.config
        self._frontiers = grid.find_frontiers(
            robot_radius_m=cfg.robot_radius_m,
            min_cluster_cells=4,
            room_x_bounds=cfg.room_x_bounds,
            room_y_bounds=cfg.room_y_bounds,
        )
        self._last_plan_time = self._time_sec
        if coverage >= cfg.target_coverage:
            self._frontiers = []
            return False

        def _try_candidates(ignore_blacklist: bool) -> bool:
            candidates: list[tuple[float, FrontierCluster]] = []
            for cluster in self._frontiers:
                if not ignore_blacklist and self._is_blacklisted(cluster.target_world):
                    continue
                dist = math.hypot(
                    cluster.target_world[0] - pos_xy[0],
                    cluster.target_world[1] - pos_xy[1],
                )
                score = float(cluster.size_cells) / (dist + 0.6)
                candidates.append((score, cluster))
            candidates.sort(key=lambda item: item[0], reverse=True)

            for _, cluster in candidates:
                path = grid.plan_path_astar(
                    start_world=pos_xy,
                    goal_world=cluster.target_world,
                    robot_radius_m=cfg.robot_radius_m,
                )
                if path and len(path) >= 1:
                    # Skip the starting waypoint if we are already sitting on it.
                    if len(path) > 1 and math.hypot(
                        path[0][0] - pos_xy[0], path[0][1] - pos_xy[1]
                    ) < cfg.waypoint_tol_m:
                        path = path[1:]
                    self._set_path_2d(pos_xy, path, grid, cur_z=float(self.config.cruise_z_m))
                    self._active_goal = cluster.target_world
                    self._progress_anchor = np.array(pos_xy, dtype=np.float64)
                    self._progress_time = self._time_sec
                    self._replan_retries = 0
                    return True
            return False

        if _try_candidates(ignore_blacklist=False):
            return True

        large_frontiers = [c for c in self._frontiers if c.size_cells >= 8]
        if large_frontiers and self._blacklist and self._replan_retries < 1:
            self._replan_retries += 1
            self._blacklist.clear()
            if _try_candidates(ignore_blacklist=True):
                return True

        return False

    def _is_blacklisted_3d(self, pt: tuple[float, float, float]) -> bool:
        self._blacklist_3d = [b for b in self._blacklist_3d if b[3] > self._time_sec]
        r = self.config.blacklist_radius_m
        for bx, by, bz, _ in self._blacklist_3d:
            if math.sqrt((pt[0] - bx) ** 2 + (pt[1] - by) ** 2 + (pt[2] - bz) ** 2) <= r:
                return True
        return False

    def _blacklist_goal_3d(self, pt: tuple[float, float, float] | None) -> None:
        if pt is None:
            return
        self._blacklist_3d.append(
            (pt[0], pt[1], pt[2], self._time_sec + self.config.blacklist_ttl_sec)
        )

    def _plan_next_frontier_3d(
        self,
        pos_xyz: tuple[float, float, float],
        voxel_grid: VoxelGrid,
        coverage: float,
    ) -> bool:
        cfg = self.config
        self._frontiers_3d = voxel_grid.find_frontiers_3d(
            robot_radius_xy_m=cfg.robot_radius_m,
            robot_radius_z_m=cfg.robot_radius_z_m,
            min_cluster_voxels=6,
            room_x_bounds=cfg.room_x_bounds,
            room_y_bounds=cfg.room_y_bounds,
        )
        self._last_plan_time = self._time_sec
        if coverage >= cfg.target_coverage:
            self._frontiers_3d = []
            return False

        def _try_candidates(ignore_blacklist: bool) -> bool:
            candidates: list[tuple[float, FrontierCluster3D]] = []
            for cluster in self._frontiers_3d:
                if not ignore_blacklist and self._is_blacklisted_3d(cluster.target_world):
                    continue
                tx, ty, tz = cluster.target_world
                dist_3d = math.sqrt(
                    (tx - pos_xyz[0]) ** 2 + (ty - pos_xyz[1]) ** 2 + (tz - pos_xyz[2]) ** 2
                )
                score = float(cluster.size_voxels) / (dist_3d + 0.6)
                candidates.append((score, cluster))
            candidates.sort(key=lambda item: item[0], reverse=True)

            for _, cluster in candidates[:12]:
                path = voxel_grid.plan_path_astar_3d(
                    start_world=pos_xyz,
                    goal_world=cluster.target_world,
                    robot_radius_xy_m=cfg.robot_radius_m,
                    robot_radius_z_m=cfg.robot_radius_z_m,
                )
                if path and len(path) >= 1:
                    if (
                        len(path) > 1
                        and math.hypot(path[0][0] - pos_xyz[0], path[0][1] - pos_xyz[1])
                        < cfg.waypoint_tol_m
                        and abs(path[0][2] - pos_xyz[2]) < cfg.z_waypoint_tol_m
                    ):
                        path = path[1:]
                    self._set_path_3d(pos_xyz, path, voxel_grid)
                    self._active_goal_3d = cluster.target_world
                    self._progress_anchor = np.array(pos_xyz, dtype=np.float64)
                    self._progress_time = self._time_sec
                    self._replan_retries = 0
                    return True
            return False

        if _try_candidates(ignore_blacklist=False):
            return True

        large = [c for c in self._frontiers_3d if c.size_voxels >= 12]
        if large and self._blacklist_3d and self._replan_retries < 1:
            self._replan_retries += 1
            self._blacklist_3d.clear()
            if _try_candidates(ignore_blacklist=True):
                return True
        return False

    def _plan_path_to_home_3d(
        self,
        pos_xyz: tuple[float, float, float],
        voxel_grid: VoxelGrid,
    ) -> bool:
        if self._home_xy is None:
            return False
        cfg = self.config
        hx, hy = self._home_xy
        home_goal = (hx, hy, float(cfg.cruise_z_m))
        self._last_plan_time = self._time_sec

        def _accept_path(path: list[tuple[float, float, float]] | None) -> bool:
            if not path:
                return False
            if (
                len(path) > 1
                and math.hypot(path[0][0] - pos_xyz[0], path[0][1] - pos_xyz[1])
                < cfg.waypoint_tol_m
                and abs(path[0][2] - pos_xyz[2]) < cfg.z_waypoint_tol_m
            ):
                path = path[1:]
            if math.hypot(path[-1][0] - hx, path[-1][1] - hy) > 0.12:
                path = [*path, home_goal]
            self._set_path_3d(pos_xyz, path, voxel_grid)
            self._active_goal_3d = home_goal
            self._progress_anchor = np.array(pos_xyz, dtype=np.float64)
            self._progress_time = self._time_sec
            return True

        if _accept_path(
            voxel_grid.plan_path_astar_3d(
                pos_xyz,
                home_goal,
                robot_radius_xy_m=cfg.robot_radius_m,
                robot_radius_z_m=cfg.robot_radius_z_m,
            )
        ):
            return True

        tight_xy = max(0.18, cfg.robot_radius_m * 0.72)
        tight_z = max(0.14, cfg.robot_radius_z_m * 0.75)
        for z_try in (float(cfg.cruise_z_m), 0.75, 1.35, 0.55):
            if _accept_path(
                voxel_grid.plan_path_astar_3d(
                    pos_xyz,
                    (hx, hy, z_try),
                    robot_radius_xy_m=tight_xy,
                    robot_radius_z_m=tight_z,
                )
            ):
                return True

        for radius in (0.20, 0.40):
            for angle_idx in range(8):
                ang = (2.0 * math.pi * angle_idx) / 8.0
                alt_goal = (
                    hx + radius * math.cos(ang),
                    hy + radius * math.sin(ang),
                    float(cfg.cruise_z_m),
                )
                if _accept_path(
                    voxel_grid.plan_path_astar_3d(
                        pos_xyz,
                        alt_goal,
                        robot_radius_xy_m=tight_xy,
                        robot_radius_z_m=tight_z,
                    )
                ):
                    return True
        return False

    def step(
        self,
        frame: CameraFrame,
        drone_pos: np.ndarray,
        drone_yaw: float,
        grid: OccupancyGrid,
        dt: float,
        voxel_grid: VoxelGrid | None = None,
        proximity_ring_m: tuple[float, float, float, float] | None = None,
    ) -> ExplorerCommand:
        """Compute the next velocity command and desired yaw from sensor + map state."""
        cfg = self.config
        dt = max(1e-3, float(dt))
        self._time_sec += dt
        if not self._initialized:
            self.reset(initial_yaw=drone_yaw)

        pos = np.asarray(drone_pos, dtype=np.float64)
        pos_xy = (float(pos[0]), float(pos[1]))
        pos_xyz = (float(pos[0]), float(pos[1]), float(pos[2]))
        if self._home_xy is None:
            self._home_xy = pos_xy

        if voxel_grid is not None:
            return self._step_3d(
                frame,
                pos,
                pos_xy,
                pos_xyz,
                drone_yaw,
                voxel_grid,
                dt,
                proximity_ring_m=proximity_ring_m,
            )

        coverage = grid.coverage_ratio(cfg.room_x_bounds, cfg.room_y_bounds)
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

        # Reactive depth safety shield active while planning, navigating, or returning home.
        # Disabled during DOCKING so floor proximity does not trigger false avoidance.
        # While spinning in place to align with a waypoint, only trigger on emergency proximity.
        target_xy: tuple[float, float] | None = (
            (self._last_lookahead[0], self._last_lookahead[1])
            if self._last_lookahead is not None
            else (
                self._active_path[0]
                if self._active_path
                else (self._home_xy if self.state == ExplorerState.RETURN_HOME else None)
            )
        )
        turning_in_place = False
        if (
            self.state == ExplorerState.RETURN_HOME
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
            in (ExplorerState.NAVIGATE, ExplorerState.PLAN_FRONTIER, ExplorerState.RETURN_HOME)
            and (close_static or close_dynamic)
        ):
            self.state = ExplorerState.AVOID_RECOVERY
            self._recovery_timer = 0.65
            self._recovery_turn_dir = 1.0 if left_m >= right_m else -1.0
            self._active_path = []
            self._clear_active_trajectory()

        if self.state == ExplorerState.INITIAL_SCAN:
            self._target_yaw = _wrap_angle(self._target_yaw + max_yaw_step)
            self._scan_accum_rad += max_yaw_step
            self._target_z = float(cfg.cruise_z_m)
            action = self._velocity_action(0.0, 0.0, float(pos[2]))
            if self._scan_accum_rad >= (2.0 * math.pi + 0.15):
                self.state = ExplorerState.PLAN_FRONTIER

        elif self.state == ExplorerState.AVOID_RECOVERY:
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
            action = self._velocity_action(vx, vy, float(pos[2]))
            if self._recovery_timer <= 0.0 and ahead_m >= cfg.safety_stop_m:
                self.state = (
                    ExplorerState.RETURN_HOME
                    if self._returning_home
                    else ExplorerState.PLAN_FRONTIER
                )

        elif self.state == ExplorerState.PLAN_FRONTIER:
            self._map_dirty = False
            found = self._plan_next_frontier(pos_xy, grid, coverage)
            action = self._velocity_action(0.0, 0.0, float(pos[2]))
            if found:
                self.state = ExplorerState.NAVIGATE
            elif cfg.enable_return_to_home and self._home_xy is not None:
                self._returning_home = True
                self._active_path = []
                self._frontiers = []
                self.state = ExplorerState.RETURN_HOME
            else:
                self.state = ExplorerState.COMPLETE

        elif self.state == ExplorerState.NAVIGATE:
            if self._map_dirty:
                self._map_dirty = False
                if self._active_goal is not None:
                    repath = grid.plan_path_astar(
                        start_world=pos_xy,
                        goal_world=self._active_goal,
                        robot_radius_m=cfg.robot_radius_m,
                    )
                    if repath:
                        if len(repath) > 1 and math.hypot(
                            repath[0][0] - pos_xy[0], repath[0][1] - pos_xy[1]
                        ) < cfg.waypoint_tol_m:
                            repath = repath[1:]
                        self._set_path_2d(pos_xy, repath, grid, cur_z=float(pos[2]))
                    else:
                        self._active_path = []
                        self._clear_active_trajectory()
                        self.state = ExplorerState.PLAN_FRONTIER

            # Periodic stuck detection.
            if self.state == ExplorerState.NAVIGATE:
                if self._progress_anchor is None:
                    self._progress_anchor = np.array(pos_xy, dtype=np.float64)
                    self._progress_time = self._time_sec
                elif math.hypot(
                    pos_xy[0] - float(self._progress_anchor[0]),
                    pos_xy[1] - float(self._progress_anchor[1]),
                ) >= 0.18:
                    self._progress_anchor = np.array(pos_xy, dtype=np.float64)
                    self._progress_time = self._time_sec
                elif (self._time_sec - self._progress_time) >= cfg.stuck_timeout_sec:
                    self._blacklist_goal(self._active_goal)
                    self._active_path = []
                    self._clear_active_trajectory()
                    self.state = ExplorerState.PLAN_FRONTIER

            # Periodic frontier refresh while traveling.
            if (
                self.state == ExplorerState.NAVIGATE
                and (self._time_sec - self._last_plan_time) >= cfg.replan_interval_sec
            ):
                if coverage >= cfg.target_coverage:
                    self._active_path = []
                    self._frontiers = []
                    if cfg.enable_return_to_home and self._home_xy is not None:
                        self._returning_home = True
                        self.state = ExplorerState.RETURN_HOME
                    else:
                        self.state = ExplorerState.COMPLETE
                else:
                    self._frontiers = grid.find_frontiers(
                        robot_radius_m=cfg.robot_radius_m,
                        min_cluster_cells=4,
                        room_x_bounds=cfg.room_x_bounds,
                        room_y_bounds=cfg.room_y_bounds,
                    )
                    self._last_plan_time = self._time_sec

            # Advance along active trajectory or discrete waypoints.
            if (
                self.state == ExplorerState.NAVIGATE
                and cfg.enable_smooth_pursuit
                and self._active_trajectory is not None
            ):
                action, arrived = self._follow_2d_pursuit(
                    pos=pos,
                    pos_xy=pos_xy,
                    drone_yaw=drone_yaw,
                    grid=grid,
                    dt=dt,
                    max_yaw_step=max_yaw_step,
                )
                if arrived:
                    self._active_path = []
                    self._clear_active_trajectory()
                    self._rescan_origin_yaw = drone_yaw
                    self._rescan_phase = 0
                    self.state = ExplorerState.RESCAN
            else:
                while self._active_path:
                    wx, wy = self._active_path[0]
                    if math.hypot(wx - pos_xy[0], wy - pos_xy[1]) <= cfg.waypoint_tol_m:
                        self._active_path.pop(0)
                    else:
                        break

                if self.state == ExplorerState.NAVIGATE and not self._active_path:
                    self._rescan_origin_yaw = drone_yaw
                    self._rescan_phase = 0
                    self.state = ExplorerState.RESCAN
                    action = self._velocity_action(0.0, 0.0, float(pos[2]))
                elif self.state == ExplorerState.NAVIGATE:
                    wx, wy = self._active_path[0]
                    dx = wx - pos_xy[0]
                    dy = wy - pos_xy[1]
                    dist = math.hypot(dx, dy)
                    desired_yaw = math.atan2(dy, dx)
                    self._target_yaw = _step_yaw(self._target_yaw, desired_yaw, max_yaw_step)
                    desired_z = self._compute_desired_z(pos_xy, desired_yaw, grid)
                    self._update_target_z(desired_z, dt)
                    yaw_err = abs(_wrap_angle(desired_yaw - drone_yaw))
                    if (desired_z - float(pos[2])) > cfg.climb_gate_m:
                        speed = 0.0
                    elif yaw_err > 0.60:
                        speed = 0.0
                    else:
                        speed = cfg.cruise_speed_scale * max(0.0, math.cos(yaw_err))
                        if dist < 0.45:
                            speed *= max(0.35, dist / 0.45)
                    vx = speed * (dx / dist) if dist > 1e-6 else 0.0
                    vy = speed * (dy / dist) if dist > 1e-6 else 0.0
                    action = self._velocity_action(vx, vy, float(pos[2]))
                else:
                    action = self._velocity_action(0.0, 0.0, float(pos[2]))

        elif self.state == ExplorerState.RESCAN:
            sweep = cfg.rescan_sweep_rad
            if self._rescan_phase == 0:
                goal_yaw = _wrap_angle(self._rescan_origin_yaw + sweep)
            else:
                goal_yaw = _wrap_angle(self._rescan_origin_yaw - sweep)
            self._target_yaw = _step_yaw(self._target_yaw, goal_yaw, max_yaw_step)
            if abs(_wrap_angle(goal_yaw - self._target_yaw)) < 0.05:
                if self._rescan_phase == 0:
                    self._rescan_phase = 1
                else:
                    self.state = ExplorerState.PLAN_FRONTIER
            action = self._velocity_action(0.0, 0.0, float(pos[2]))

        elif self.state == ExplorerState.RETURN_HOME:
            assert self._home_xy is not None
            hx, hy = self._home_xy
            home_dist = math.hypot(hx - pos_xy[0], hy - pos_xy[1])
            if home_dist <= cfg.home_arrive_tol_m:
                self._active_path = []
                self._clear_active_trajectory()
                self._dock_settle_sec = 0.0
                self._dock_elapsed_sec = 0.0
                self.state = ExplorerState.DOCKING
                action = self._velocity_action(0.0, 0.0, float(pos[2]))
            else:
                need_replan = (
                    not self._active_path
                    or self._map_dirty
                    or (self._time_sec - self._last_plan_time) >= cfg.replan_interval_sec
                )
                if self._progress_anchor is None:
                    self._progress_anchor = np.array(pos_xy, dtype=np.float64)
                    self._progress_time = self._time_sec
                elif math.hypot(
                    pos_xy[0] - float(self._progress_anchor[0]),
                    pos_xy[1] - float(self._progress_anchor[1]),
                ) >= 0.18:
                    self._progress_anchor = np.array(pos_xy, dtype=np.float64)
                    self._progress_time = self._time_sec
                elif (self._time_sec - self._progress_time) >= cfg.stuck_timeout_sec:
                    need_replan = True

                if need_replan:
                    self._map_dirty = False
                    found_home = self._plan_path_to_home(pos_xy, grid)
                    if not found_home:
                        if home_dist <= 0.80:
                            self._set_path_2d(
                                pos_xy,
                                [(hx, hy)],
                                grid,
                                cur_z=float(pos[2]),
                            )
                        else:
                            self._active_path = []
                            self._clear_active_trajectory()
                            self._dock_settle_sec = 0.0
                            self._dock_elapsed_sec = 0.0
                            self.state = ExplorerState.DOCKING

                if (
                    self.state == ExplorerState.RETURN_HOME
                    and cfg.enable_smooth_pursuit
                    and self._active_trajectory is not None
                ):
                    action, arrived = self._follow_2d_pursuit(
                        pos=pos,
                        pos_xy=pos_xy,
                        drone_yaw=drone_yaw,
                        grid=grid,
                        dt=dt,
                        max_yaw_step=max_yaw_step,
                    )
                    if arrived:
                        self._active_path = []
                        self._clear_active_trajectory()
                        if home_dist <= max(cfg.home_arrive_tol_m, 0.55):
                            self._dock_settle_sec = 0.0
                            self._dock_elapsed_sec = 0.0
                            self.state = ExplorerState.DOCKING
                else:
                    while self._active_path:
                        wx, wy = self._active_path[0]
                        if math.hypot(wx - pos_xy[0], wy - pos_xy[1]) <= cfg.waypoint_tol_m:
                            self._active_path.pop(0)
                        else:
                            break

                    if self.state == ExplorerState.RETURN_HOME and self._active_path:
                        wx, wy = self._active_path[0]
                        dx = wx - pos_xy[0]
                        dy = wy - pos_xy[1]
                        dist = math.hypot(dx, dy)
                        desired_yaw = math.atan2(dy, dx)
                        self._target_yaw = _step_yaw(self._target_yaw, desired_yaw, max_yaw_step)
                        desired_z = self._compute_desired_z(pos_xy, desired_yaw, grid)
                        self._update_target_z(desired_z, dt)
                        yaw_err = abs(_wrap_angle(desired_yaw - drone_yaw))
                        if (desired_z - float(pos[2])) > cfg.climb_gate_m:
                            speed = 0.0
                        elif yaw_err > 0.60:
                            speed = 0.0
                        else:
                            speed = cfg.cruise_speed_scale * max(0.0, math.cos(yaw_err))
                            if dist < 0.45:
                                speed *= max(0.35, dist / 0.45)
                        vx = speed * (dx / dist) if dist > 1e-6 else 0.0
                        vy = speed * (dy / dist) if dist > 1e-6 else 0.0
                        action = self._velocity_action(vx, vy, float(pos[2]))
                    else:
                        action = self._velocity_action(0.0, 0.0, float(pos[2]))

        elif self.state == ExplorerState.DOCKING:
            self._dock_elapsed_sec += dt
            hx, hy = self._home_xy if self._home_xy is not None else pos_xy
            dx = hx - pos_xy[0]
            dy = hy - pos_xy[1]
            dist = math.hypot(dx, dy)
            max_dock_v = 0.25 * cfg.cruise_speed_scale
            vx = float(np.clip(0.8 * dx, -max_dock_v, max_dock_v))
            vy = float(np.clip(0.8 * dy, -max_dock_v, max_dock_v))
            if dist <= 0.35:
                self._update_target_z(float(cfg.dock_z_m), dt)
            action = self._velocity_action(vx, vy, float(pos[2]))
            settled = dist <= cfg.dock_xy_tol_m and abs(float(pos[2]) - cfg.dock_z_m) <= 0.08
            if settled:
                self._dock_settle_sec += dt
            else:
                self._dock_settle_sec = 0.0
            if (
                self._dock_settle_sec >= cfg.dock_hold_sec
                or self._dock_elapsed_sec >= cfg.dock_timeout_sec
            ):
                self.docked_home = bool(dist <= max(cfg.dock_xy_tol_m * 1.5, 0.35))
                self.state = ExplorerState.COMPLETE

        else:  # ExplorerState.COMPLETE
            hold_z = cfg.dock_z_m if self.docked_home else cfg.cruise_z_m
            self._target_z = float(hold_z)
            action = self._velocity_action(0.0, 0.0, float(pos[2]), target_z=hold_z)

        if self.state not in (ExplorerState.DOCKING, ExplorerState.COMPLETE):
            action = _apply_proximity_repulsion(
                action=action,
                drone_yaw=drone_yaw,
                proximity_ring_m=proximity_ring_m,
                cur_z=float(pos[2]),
                target_z=self._target_z,
                is_3d=False,
            )

        return ExplorerCommand(
            action=action,
            target_yaw=self._target_yaw,
            state=self.state,
            active_path=tuple(self._active_path),
            frontiers=tuple(self._frontiers),
            min_depth_ahead_m=ahead_m,
            coverage_ratio=coverage,
            lookahead_point=self._last_lookahead,
            cross_track_error_m=self._last_cte,
        )

    def _step_3d(
        self,
        frame: CameraFrame,
        pos: np.ndarray,
        pos_xy: tuple[float, float],
        pos_xyz: tuple[float, float, float],
        drone_yaw: float,
        voxel_grid: VoxelGrid,
        dt: float,
        proximity_ring_m: tuple[float, float, float, float] | None = None,
    ) -> ExplorerCommand:
        cfg = self.config
        coverage = voxel_grid.coverage_ratio_3d(cfg.room_x_bounds, cfg.room_y_bounds)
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

        target_xy_3d: tuple[float, float] | None = (
            (self._last_lookahead[0], self._last_lookahead[1])
            if self._last_lookahead is not None
            else (
                (self._active_path_3d[0][0], self._active_path_3d[0][1])
                if self._active_path_3d
                else (self._home_xy if self.state == ExplorerState.RETURN_HOME else None)
            )
        )
        turning_in_place = False
        if (
            self.state == ExplorerState.RETURN_HOME
            and target_xy_3d is not None
            and math.hypot(target_xy_3d[0] - pos_xy[0], target_xy_3d[1] - pos_xy[1]) > 0.08
        ):
            des_yaw = math.atan2(target_xy_3d[1] - pos_xy[1], target_xy_3d[0] - pos_xy[0])
            turning_in_place = abs(_wrap_angle(des_yaw - drone_yaw)) > 0.60
        static_thresh = 0.22 if turning_in_place else cfg.safety_stop_m
        close_static = ahead_m < static_thresh
        close_dynamic = cfg.enable_dynamic_avoidance and (self._dyn_close_streak >= 2)
        if (
            self.state
            in (ExplorerState.NAVIGATE, ExplorerState.PLAN_FRONTIER, ExplorerState.RETURN_HOME)
            and (close_static or close_dynamic)
        ):
            self.state = ExplorerState.AVOID_RECOVERY
            self._recovery_timer = 0.65
            self._recovery_turn_dir = 1.0 if left_m >= right_m else -1.0
            self._active_path_3d = []
            self._clear_active_trajectory()

        if self.state == ExplorerState.INITIAL_SCAN:
            self._target_yaw = _wrap_angle(self._target_yaw + max_yaw_step)
            self._scan_accum_rad += max_yaw_step
            self._target_z = float(cfg.cruise_z_m)
            action = self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=True)
            if self._scan_accum_rad >= (2.0 * math.pi + 0.15):
                self.state = ExplorerState.PLAN_FRONTIER

        elif self.state == ExplorerState.AVOID_RECOVERY:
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
            action = self._velocity_action(vx, vy, float(pos[2]), is_3d=True)
            if self._recovery_timer <= 0.0 and ahead_m >= cfg.safety_stop_m:
                self.state = (
                    ExplorerState.RETURN_HOME
                    if self._returning_home
                    else ExplorerState.PLAN_FRONTIER
                )

        elif self.state == ExplorerState.PLAN_FRONTIER:
            self._map_dirty = False
            found = self._plan_next_frontier_3d(pos_xyz, voxel_grid, coverage)
            action = self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=True)
            if found:
                self.state = ExplorerState.NAVIGATE
            elif cfg.enable_return_to_home and self._home_xy is not None:
                self._returning_home = True
                self._active_path_3d = []
                self._frontiers_3d = []
                self.state = ExplorerState.RETURN_HOME
            else:
                self.state = ExplorerState.COMPLETE

        elif self.state == ExplorerState.NAVIGATE:
            if self._map_dirty:
                self._map_dirty = False
                if self._active_goal_3d is not None:
                    repath = voxel_grid.plan_path_astar_3d(
                        start_world=pos_xyz,
                        goal_world=self._active_goal_3d,
                        robot_radius_xy_m=cfg.robot_radius_m,
                        robot_radius_z_m=cfg.robot_radius_z_m,
                    )
                    if repath:
                        if (
                            len(repath) > 1
                            and math.hypot(repath[0][0] - pos_xyz[0], repath[0][1] - pos_xyz[1])
                            < cfg.waypoint_tol_m
                            and abs(repath[0][2] - pos_xyz[2]) < cfg.z_waypoint_tol_m
                        ):
                            repath = repath[1:]
                        self._set_path_3d(pos_xyz, repath, voxel_grid)
                    else:
                        self._active_path_3d = []
                        self._clear_active_trajectory()
                        self.state = ExplorerState.PLAN_FRONTIER

            if self.state == ExplorerState.NAVIGATE:
                if self._progress_anchor is None or self._progress_anchor.size < 3:
                    self._progress_anchor = np.array(pos_xyz, dtype=np.float64)
                    self._progress_time = self._time_sec
                elif float(np.linalg.norm(pos - self._progress_anchor)) >= 0.18:
                    self._progress_anchor = np.array(pos_xyz, dtype=np.float64)
                    self._progress_time = self._time_sec
                elif (self._time_sec - self._progress_time) >= cfg.stuck_timeout_sec:
                    self._blacklist_goal_3d(self._active_goal_3d)
                    self._active_path_3d = []
                    self._clear_active_trajectory()
                    self.state = ExplorerState.PLAN_FRONTIER

            if (
                self.state == ExplorerState.NAVIGATE
                and (self._time_sec - self._last_plan_time) >= cfg.replan_interval_sec
            ):
                if coverage >= cfg.target_coverage:
                    self._active_path_3d = []
                    self._frontiers_3d = []
                    if cfg.enable_return_to_home and self._home_xy is not None:
                        self._returning_home = True
                        self.state = ExplorerState.RETURN_HOME
                    else:
                        self.state = ExplorerState.COMPLETE
                else:
                    self._frontiers_3d = voxel_grid.find_frontiers_3d(
                        robot_radius_xy_m=cfg.robot_radius_m,
                        robot_radius_z_m=cfg.robot_radius_z_m,
                        min_cluster_voxels=6,
                        room_x_bounds=cfg.room_x_bounds,
                        room_y_bounds=cfg.room_y_bounds,
                    )
                    self._last_plan_time = self._time_sec

            if (
                self.state == ExplorerState.NAVIGATE
                and cfg.enable_smooth_pursuit
                and self._active_trajectory is not None
            ):
                action, arrived = self._follow_3d_pursuit(
                    pos=pos,
                    pos_xyz=pos_xyz,
                    drone_yaw=drone_yaw,
                    dt=dt,
                    max_yaw_step=max_yaw_step,
                )
                if arrived:
                    self._active_path_3d = []
                    self._clear_active_trajectory()
                    self._rescan_origin_yaw = drone_yaw
                    self._rescan_phase = 0
                    self.state = ExplorerState.RESCAN
            else:
                while self._active_path_3d:
                    wx, wy, wz = self._active_path_3d[0]
                    if (
                        math.hypot(wx - pos_xyz[0], wy - pos_xyz[1]) <= cfg.waypoint_tol_m
                        and abs(wz - pos_xyz[2]) <= cfg.z_waypoint_tol_m
                    ):
                        self._active_path_3d.pop(0)
                    else:
                        break

                if self.state == ExplorerState.NAVIGATE and not self._active_path_3d:
                    self._rescan_origin_yaw = drone_yaw
                    self._rescan_phase = 0
                    self.state = ExplorerState.RESCAN
                    action = self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=True)
                elif self.state == ExplorerState.NAVIGATE:
                    wx, wy, wz = self._active_path_3d[0]
                    dx = wx - pos_xyz[0]
                    dy = wy - pos_xyz[1]
                    dist_xy = math.hypot(dx, dy)
                    desired_z = float(np.clip(wz, cfg.min_flight_z_m, cfg.max_flight_z_m))
                    self._target_z = desired_z
                    if dist_xy > 0.08:
                        desired_yaw = math.atan2(dy, dx)
                        self._target_yaw = _step_yaw(self._target_yaw, desired_yaw, max_yaw_step)
                        yaw_err = abs(_wrap_angle(desired_yaw - drone_yaw))
                    else:
                        yaw_err = 0.0
                    # Bidirectional altitude-first gate: climb or duck BEFORE entering portal.
                    if abs(desired_z - float(pos[2])) > cfg.climb_gate_m:
                        speed = 0.0
                    elif yaw_err > 0.60:
                        speed = 0.0
                    else:
                        speed = cfg.cruise_speed_scale * max(0.0, math.cos(yaw_err))
                        if dist_xy < 0.45:
                            speed *= max(0.35, dist_xy / 0.45)
                    vx = speed * (dx / dist_xy) if dist_xy > 1e-6 else 0.0
                    vy = speed * (dy / dist_xy) if dist_xy > 1e-6 else 0.0
                    action = self._velocity_action(vx, vy, float(pos[2]), is_3d=True)
                else:
                    action = self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=True)

        elif self.state == ExplorerState.RESCAN:
            # Hold current altitude during rescan (do not snap up into an archway lintel).
            sweep = cfg.rescan_sweep_rad
            if self._rescan_phase == 0:
                goal_yaw = _wrap_angle(self._rescan_origin_yaw + sweep)
            else:
                goal_yaw = _wrap_angle(self._rescan_origin_yaw - sweep)
            self._target_yaw = _step_yaw(self._target_yaw, goal_yaw, max_yaw_step)
            if abs(_wrap_angle(goal_yaw - self._target_yaw)) < 0.05:
                if self._rescan_phase == 0:
                    self._rescan_phase = 1
                else:
                    self.state = ExplorerState.PLAN_FRONTIER
            action = self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=True)

        elif self.state == ExplorerState.RETURN_HOME:
            assert self._home_xy is not None
            hx, hy = self._home_xy
            home_dist = math.hypot(hx - pos_xy[0], hy - pos_xy[1])
            if home_dist <= cfg.home_arrive_tol_m:
                self._active_path_3d = []
                self._clear_active_trajectory()
                self._dock_settle_sec = 0.0
                self._dock_elapsed_sec = 0.0
                self.state = ExplorerState.DOCKING
                action = self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=True)
            else:
                need_replan = (
                    not self._active_path_3d
                    or self._map_dirty
                    or (self._time_sec - self._last_plan_time) >= cfg.replan_interval_sec
                )
                if self._progress_anchor is None or self._progress_anchor.size < 3:
                    self._progress_anchor = np.array(pos_xyz, dtype=np.float64)
                    self._progress_time = self._time_sec
                elif float(np.linalg.norm(pos - self._progress_anchor)) >= 0.18:
                    self._progress_anchor = np.array(pos_xyz, dtype=np.float64)
                    self._progress_time = self._time_sec
                elif (self._time_sec - self._progress_time) >= cfg.stuck_timeout_sec:
                    need_replan = True

                if need_replan:
                    self._map_dirty = False
                    found_home = self._plan_path_to_home_3d(pos_xyz, voxel_grid)
                    if not found_home:
                        if home_dist <= 0.80:
                            self._set_path_3d(
                                pos_xyz,
                                [(hx, hy, float(cfg.cruise_z_m))],
                                voxel_grid,
                            )
                        else:
                            self._active_path_3d = []
                            self._clear_active_trajectory()
                            self._dock_settle_sec = 0.0
                            self._dock_elapsed_sec = 0.0
                            self.state = ExplorerState.DOCKING

                if (
                    self.state == ExplorerState.RETURN_HOME
                    and cfg.enable_smooth_pursuit
                    and self._active_trajectory is not None
                ):
                    action, arrived = self._follow_3d_pursuit(
                        pos=pos,
                        pos_xyz=pos_xyz,
                        drone_yaw=drone_yaw,
                        dt=dt,
                        max_yaw_step=max_yaw_step,
                    )
                    if arrived:
                        self._active_path_3d = []
                        self._clear_active_trajectory()
                        if home_dist <= max(cfg.home_arrive_tol_m, 0.55):
                            self._dock_settle_sec = 0.0
                            self._dock_elapsed_sec = 0.0
                            self.state = ExplorerState.DOCKING
                else:
                    while self._active_path_3d:
                        wx, wy, wz = self._active_path_3d[0]
                        if (
                            math.hypot(wx - pos_xyz[0], wy - pos_xyz[1]) <= cfg.waypoint_tol_m
                            and abs(wz - pos_xyz[2]) <= cfg.z_waypoint_tol_m
                        ):
                            self._active_path_3d.pop(0)
                        else:
                            break

                    if self.state == ExplorerState.RETURN_HOME and self._active_path_3d:
                        wx, wy, wz = self._active_path_3d[0]
                        dx = wx - pos_xyz[0]
                        dy = wy - pos_xyz[1]
                        dist_xy = math.hypot(dx, dy)
                        desired_z = float(np.clip(wz, cfg.min_flight_z_m, cfg.max_flight_z_m))
                        self._target_z = desired_z
                        if dist_xy > 0.08:
                            desired_yaw = math.atan2(dy, dx)
                            self._target_yaw = _step_yaw(
                                self._target_yaw, desired_yaw, max_yaw_step
                            )
                            yaw_err = abs(_wrap_angle(desired_yaw - drone_yaw))
                        else:
                            yaw_err = 0.0
                        if abs(desired_z - float(pos[2])) > cfg.climb_gate_m:
                            speed = 0.0
                        elif yaw_err > 0.60:
                            speed = 0.0
                        else:
                            speed = cfg.cruise_speed_scale * max(0.0, math.cos(yaw_err))
                            if dist_xy < 0.45:
                                speed *= max(0.35, dist_xy / 0.45)
                        vx = speed * (dx / dist_xy) if dist_xy > 1e-6 else 0.0
                        vy = speed * (dy / dist_xy) if dist_xy > 1e-6 else 0.0
                        action = self._velocity_action(vx, vy, float(pos[2]), is_3d=True)
                    else:
                        action = self._velocity_action(0.0, 0.0, float(pos[2]), is_3d=True)

        elif self.state == ExplorerState.DOCKING:
            self._dock_elapsed_sec += dt
            hx, hy = self._home_xy if self._home_xy is not None else pos_xy
            dx = hx - pos_xy[0]
            dy = hy - pos_xy[1]
            dist = math.hypot(dx, dy)
            max_dock_v = 0.25 * cfg.cruise_speed_scale
            vx = float(np.clip(0.8 * dx, -max_dock_v, max_dock_v))
            vy = float(np.clip(0.8 * dy, -max_dock_v, max_dock_v))
            if dist <= 0.35:
                self._update_target_z(float(cfg.dock_z_m), dt)
            action = self._velocity_action(vx, vy, float(pos[2]), is_3d=True)
            settled = dist <= cfg.dock_xy_tol_m and abs(float(pos[2]) - cfg.dock_z_m) <= 0.08
            if settled:
                self._dock_settle_sec += dt
            else:
                self._dock_settle_sec = 0.0
            if (
                self._dock_settle_sec >= cfg.dock_hold_sec
                or self._dock_elapsed_sec >= cfg.dock_timeout_sec
            ):
                self.docked_home = bool(dist <= max(cfg.dock_xy_tol_m * 1.5, 0.35))
                self.state = ExplorerState.COMPLETE

        else:  # ExplorerState.COMPLETE
            hold_z = cfg.dock_z_m if self.docked_home else cfg.cruise_z_m
            self._target_z = float(hold_z)
            action = self._velocity_action(0.0, 0.0, float(pos[2]), target_z=hold_z, is_3d=True)

        if self.state not in (ExplorerState.DOCKING, ExplorerState.COMPLETE):
            action = _apply_proximity_repulsion(
                action=action,
                drone_yaw=drone_yaw,
                proximity_ring_m=proximity_ring_m,
                cur_z=float(pos[2]),
                target_z=self._target_z,
                is_3d=True,
            )

        active_xy = tuple((p[0], p[1]) for p in self._active_path_3d)
        return ExplorerCommand(
            action=action,
            target_yaw=self._target_yaw,
            state=self.state,
            active_path=active_xy,
            frontiers=(),
            min_depth_ahead_m=ahead_m,
            coverage_ratio=coverage,
            active_path_3d=tuple(self._active_path_3d),
            frontiers_3d=tuple(self._frontiers_3d),
            lookahead_point=self._last_lookahead,
            cross_track_error_m=self._last_cte,
        )
