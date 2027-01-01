"""Classical zero-ML frontier-based robot-vacuum autonomous explorer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from quadro_flies.mapping.occupancy_grid import FrontierCluster, OccupancyGrid
from quadro_flies.sensors.pov_camera import CameraFrame


class ExplorerState(str, Enum):
    """Finite-state machine modes for autonomous room exploration."""

    INITIAL_SCAN = "INITIAL_SCAN"
    PLAN_FRONTIER = "PLAN_FRONTIER"
    NAVIGATE = "NAVIGATE"
    RESCAN = "RESCAN"
    AVOID_RECOVERY = "AVOID_RECOVERY"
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
    waypoint_tol_m: float = 0.22
    target_coverage: float = 0.97
    replan_interval_sec: float = 2.5
    stuck_timeout_sec: float = 3.0
    rescan_sweep_rad: float = math.pi * 0.5
    blacklist_radius_m: float = 0.35
    blacklist_ttl_sec: float = 12.0
    room_x_bounds: tuple[float, float] = (-2.5, 2.5)
    room_y_bounds: tuple[float, float] = (-2.5, 2.5)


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


def _wrap_angle(angle_rad: float) -> float:
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def _step_yaw(current_rad: float, desired_rad: float, max_delta_rad: float) -> float:
    err = _wrap_angle(desired_rad - current_rad)
    delta = max(-max_delta_rad, min(max_delta_rad, err))
    return _wrap_angle(current_rad + delta)


def _depth_sector_stats(depth_m: np.ndarray) -> tuple[float, float, float]:
    """Return ``(ahead_5pct_m, left_median_m, right_median_m)`` from center band."""
    h, w = depth_m.shape[:2]
    y0 = int(h * 0.30)
    y1 = max(y0 + 1, int(h * 0.70))
    band = depth_m[y0:y1, :]
    t1 = max(1, w // 3)
    t2 = max(t1 + 1, (2 * w) // 3)
    left = band[:, :t1]
    center = band[:, t1:t2]
    right = band[:, t2:]
    ahead_5pct = float(np.percentile(center, 5))
    left_med = float(np.median(left))
    right_med = float(np.median(right))
    return ahead_5pct, left_med, right_med


class VacuumExplorer:
    """Zero-ML frontier-based autonomous explorer with a reactive depth shield.

    State machine:
    1. ``INITIAL_SCAN``: spin 360 deg in place to seed the local map.
    2. ``PLAN_FRONTIER``: score free/unknown boundary clusters and run A*.
    3. ``NAVIGATE``: turn toward each waypoint, fly forward while holding altitude.
    4. ``RESCAN``: quick side-to-side look-around upon reaching a frontier.
    5. ``AVOID_RECOVERY``: halt/back up if depth ahead drops below safety margin.
    6. ``COMPLETE``: hover steadily when room coverage target or exhaustion reached.
    """

    def __init__(self, config: ExplorerConfig | None = None) -> None:
        self.config = config or ExplorerConfig()
        self.state = ExplorerState.INITIAL_SCAN
        self._time_sec = 0.0
        self._target_yaw = 0.0
        self._initialized = False
        self._scan_accum_rad = 0.0
        self._rescan_origin_yaw = 0.0
        self._rescan_phase = 0
        self._recovery_timer = 0.0
        self._recovery_turn_dir = 1.0
        self._active_path: list[tuple[float, float]] = []
        self._active_goal: tuple[float, float] | None = None
        self._frontiers: list[FrontierCluster] = []
        self._last_plan_time = -999.0
        self._progress_anchor: np.ndarray | None = None
        self._progress_time = 0.0
        self._blacklist: list[tuple[float, float, float]] = []  # (x, y, expires_at)
        self._replan_retries = 0

    def reset(self, initial_yaw: float = 0.0) -> None:
        """Reset explorer state for a new flight."""
        self.state = ExplorerState.INITIAL_SCAN
        self._time_sec = 0.0
        self._target_yaw = float(initial_yaw)
        self._initialized = True
        self._scan_accum_rad = 0.0
        self._rescan_origin_yaw = float(initial_yaw)
        self._rescan_phase = 0
        self._recovery_timer = 0.0
        self._recovery_turn_dir = 1.0
        self._active_path = []
        self._active_goal = None
        self._frontiers = []
        self._last_plan_time = -999.0
        self._progress_anchor = None
        self._progress_time = 0.0
        self._blacklist = []
        self._replan_retries = 0

    def _velocity_action(
        self,
        vx: float,
        vy: float,
        cur_z: float,
    ) -> np.ndarray:
        vz = float(np.clip(1.6 * (self.config.cruise_z_m - cur_z), -0.4, 0.4))
        vec = np.array([vx, vy, vz], dtype=np.float64)
        mag = float(np.linalg.norm(vec))
        if mag < 1e-4:
            return np.zeros((1, 4), dtype=np.float32)
        unit = vec / mag
        speed = float(np.clip(mag, 0.0, 1.0))
        return np.array([[unit[0], unit[1], unit[2], speed]], dtype=np.float32)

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
                    self._active_path = path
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

    def step(
        self,
        frame: CameraFrame,
        drone_pos: np.ndarray,
        drone_yaw: float,
        grid: OccupancyGrid,
        dt: float,
    ) -> ExplorerCommand:
        """Compute the next velocity command and desired yaw from sensor + map state."""
        cfg = self.config
        dt = max(1e-3, float(dt))
        self._time_sec += dt
        if not self._initialized:
            self.reset(initial_yaw=drone_yaw)

        pos = np.asarray(drone_pos, dtype=np.float64)
        pos_xy = (float(pos[0]), float(pos[1]))
        coverage = grid.coverage_ratio(cfg.room_x_bounds, cfg.room_y_bounds)
        ahead_m, left_m, right_m = _depth_sector_stats(frame.depth_m)
        max_yaw_step = cfg.yaw_rate_rad_s * dt

        # Reactive depth safety shield active while planning or navigating.
        if (
            self.state in (ExplorerState.NAVIGATE, ExplorerState.PLAN_FRONTIER)
            and ahead_m < cfg.safety_stop_m
        ):
            self.state = ExplorerState.AVOID_RECOVERY
            self._recovery_timer = 0.65
            self._recovery_turn_dir = 1.0 if left_m >= right_m else -1.0
            self._active_path = []

        if self.state == ExplorerState.INITIAL_SCAN:
            self._target_yaw = _wrap_angle(self._target_yaw + max_yaw_step)
            self._scan_accum_rad += max_yaw_step
            action = self._velocity_action(0.0, 0.0, float(pos[2]))
            if self._scan_accum_rad >= (2.0 * math.pi + 0.15):
                self.state = ExplorerState.PLAN_FRONTIER

        elif self.state == ExplorerState.AVOID_RECOVERY:
            self._recovery_timer -= dt
            self._target_yaw = _wrap_angle(
                self._target_yaw + self._recovery_turn_dir * max_yaw_step
            )
            vx = 0.0
            vy = 0.0
            if ahead_m < cfg.safety_backup_m:
                back_speed = 0.25 * cfg.cruise_speed_scale
                vx = -back_speed * math.cos(drone_yaw)
                vy = -back_speed * math.sin(drone_yaw)
            action = self._velocity_action(vx, vy, float(pos[2]))
            if self._recovery_timer <= 0.0 and ahead_m >= cfg.safety_stop_m:
                self.state = ExplorerState.PLAN_FRONTIER

        elif self.state == ExplorerState.PLAN_FRONTIER:
            found = self._plan_next_frontier(pos_xy, grid, coverage)
            action = self._velocity_action(0.0, 0.0, float(pos[2]))
            if found:
                self.state = ExplorerState.NAVIGATE
            else:
                self.state = ExplorerState.COMPLETE

        elif self.state == ExplorerState.NAVIGATE:
            # Periodic stuck detection.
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
                self.state = ExplorerState.PLAN_FRONTIER

            # Periodic frontier refresh while traveling.
            if (
                self.state == ExplorerState.NAVIGATE
                and (self._time_sec - self._last_plan_time) >= cfg.replan_interval_sec
            ):
                if coverage >= cfg.target_coverage:
                    self._active_path = []
                    self._frontiers = []
                    self.state = ExplorerState.COMPLETE
                else:
                    self._frontiers = grid.find_frontiers(
                        robot_radius_m=cfg.robot_radius_m,
                        min_cluster_cells=4,
                        room_x_bounds=cfg.room_x_bounds,
                        room_y_bounds=cfg.room_y_bounds,
                    )
                    self._last_plan_time = self._time_sec

            # Advance along active waypoints.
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
                yaw_err = abs(_wrap_angle(desired_yaw - drone_yaw))
                if yaw_err > 0.60:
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

        else:  # ExplorerState.COMPLETE
            action = self._velocity_action(0.0, 0.0, float(pos[2]))

        return ExplorerCommand(
            action=action,
            target_yaw=self._target_yaw,
            state=self.state,
            active_path=tuple(self._active_path),
            frontiers=tuple(self._frontiers),
            min_depth_ahead_m=ahead_m,
            coverage_ratio=coverage,
        )
