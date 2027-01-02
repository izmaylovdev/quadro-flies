"""Classical adaptive Pure Pursuit / lookahead trajectory tracker (zero ML)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from quadro_flies.control.trajectory import SmoothTrajectory


def _wrap_angle(angle_rad: float) -> float:
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


@dataclass(frozen=True)
class PursuitConfig:
    """Tuning parameters for adaptive Pure Pursuit carrot-following."""

    lookahead_min_m: float = 0.35
    lookahead_max_m: float = 0.85
    lookahead_speed_gain: float = 0.50
    lookahead_curvature_gain: float = 0.15
    yaw_lookahead_scale: float = 1.15
    curvature_speed_gain: float = 0.25
    min_corner_speed_ratio: float = 0.65
    goal_slowdown_dist_m: float = 0.35
    goal_tol_m: float = 0.22
    goal_z_tol_m: float = 0.20
    yaw_align_pivot_rad: float = 1.15
    cross_track_gain: float = 0.30
    max_vel_accel_m_s2: float = 2.40


@dataclass(frozen=True)
class PursuitCommand:
    """Smooth velocity, altitude, and yaw setpoint emitted for one vision tick."""

    vx: float
    vy: float
    target_z: float
    desired_yaw: float
    lookahead_point: tuple[float, float, float]
    closest_index: int
    cross_track_error_m: float
    remaining_length_m: float
    curvature: float
    arrived: bool


class LookaheadPursuitController:
    """Adaptive lookahead pursuit controller for 2D/2.5D and 3D smooth curves."""

    def __init__(self, config: PursuitConfig | None = None) -> None:
        self.config = config or PursuitConfig()
        self._closest_idx = 0
        self._prev_vxy = np.zeros(2, dtype=np.float64)

    def reset(self, initial_vel_xy: tuple[float, float] = (0.0, 0.0)) -> None:
        """Reset monotonic arc-length progress and velocity history."""
        self._closest_idx = 0
        self._prev_vxy = np.array(
            [float(initial_vel_xy[0]), float(initial_vel_xy[1])],
            dtype=np.float64,
        )

    def compute_command(
        self,
        pos_xyz: np.ndarray | tuple[float, float, float],
        drone_yaw: float,
        trajectory: SmoothTrajectory,
        cruise_speed_scale: float,
        dt: float,
        is_3d: bool = False,
        min_flight_z_m: float = 0.35,
        max_flight_z_m: float = 1.85,
        climb_gate_m: float = 0.12,
        desired_z_override: float | None = None,
    ) -> PursuitCommand:
        """Compute one slew-rate-limited lookahead pursuit velocity command."""
        cfg = self.config
        dt_f = max(1e-3, float(dt))
        pos = np.asarray(pos_xyz, dtype=np.float64).reshape(3)

        if trajectory.points.shape[0] == 0:
            self._prev_vxy[:] = 0.0
            return PursuitCommand(
                vx=0.0,
                vy=0.0,
                target_z=float(pos[2]),
                desired_yaw=float(drone_yaw),
                lookahead_point=(float(pos[0]), float(pos[1]), float(pos[2])),
                closest_index=0,
                cross_track_error_m=0.0,
                remaining_length_m=0.0,
                curvature=0.0,
                arrived=True,
            )

        idx, s_cur, cte = trajectory.project_point(pos, min_index=self._closest_idx)
        self._closest_idx = idx
        remaining_s = max(0.0, trajectory.total_length_m - s_cur)
        goal = trajectory.points[-1]
        goal_dist_xy = math.hypot(float(goal[0] - pos[0]), float(goal[1] - pos[1]))
        z_ok = (not is_3d) or abs(float(goal[2] - pos[2])) <= cfg.goal_z_tol_m

        if (
            goal_dist_xy <= cfg.goal_tol_m
            and z_ok
            and remaining_s <= max(0.55, 2.2 * cfg.goal_tol_m)
        ):
            self._prev_vxy[:] = 0.0
            return PursuitCommand(
                vx=0.0,
                vy=0.0,
                target_z=float(goal[2] if is_3d else (desired_z_override or pos[2])),
                desired_yaw=float(drone_yaw),
                lookahead_point=(float(goal[0]), float(goal[1]), float(goal[2])),
                closest_index=idx,
                cross_track_error_m=cte,
                remaining_length_m=remaining_s,
                curvature=0.0,
                arrived=True,
            )

        # Adaptive lookahead distance: longer on straights, shorter in tight bends.
        _, _, ahead_k = trajectory.sample_at_arc_length(s_cur + 0.30)
        kappa = max(float(trajectory.curvatures[idx]), float(ahead_k))
        cur_speed = float(np.linalg.norm(self._prev_vxy))
        ld = float(
            np.clip(
                cfg.lookahead_min_m
                + cfg.lookahead_speed_gain * cur_speed
                - cfg.lookahead_curvature_gain * kappa,
                cfg.lookahead_min_m,
                cfg.lookahead_max_m,
            )
        )
        carrot_s = min(trajectory.total_length_m, s_cur + ld)
        yaw_s = min(trajectory.total_length_m, s_cur + ld * cfg.yaw_lookahead_scale)
        carrot_pos, _, carrot_k = trajectory.sample_at_arc_length(carrot_s)
        yaw_pos, _, _ = trajectory.sample_at_arc_length(yaw_s)

        # Proactive yaw lookahead keeps the 70 deg front depth camera aimed into turns.
        ydx = float(yaw_pos[0] - pos[0])
        ydy = float(yaw_pos[1] - pos[1])
        cdx = float(carrot_pos[0] - pos[0])
        cdy = float(carrot_pos[1] - pos[1])
        if math.hypot(ydx, ydy) > 0.08:
            desired_yaw = math.atan2(ydy, ydx)
        elif math.hypot(cdx, cdy) > 0.05:
            desired_yaw = math.atan2(cdy, cdx)
        else:
            desired_yaw = float(drone_yaw)
        yaw_err = abs(_wrap_angle(desired_yaw - float(drone_yaw)))

        # Curvature-modulated cruise speed; slow down only near the final destination.
        kappa_eff = max(kappa, float(carrot_k))
        kappa_excess = max(0.0, kappa_eff - 0.60)
        curv_factor = max(
            cfg.min_corner_speed_ratio,
            1.0 / (1.0 + cfg.curvature_speed_gain * kappa_excess),
        )
        speed = float(cruise_speed_scale) * curv_factor
        if remaining_s < cfg.goal_slowdown_dist_m:
            speed *= max(0.32, remaining_s / max(1e-3, cfg.goal_slowdown_dist_m))

        if yaw_err > cfg.yaw_align_pivot_rad:
            speed = 0.0
        elif yaw_err > 0.35:
            eff_err = yaw_err - 0.35
            speed *= max(0.45, math.cos(0.75 * eff_err))

        # Altitude gating: preserve 2.5D furniture clearance & smooth 3D portal climbs.
        if is_3d:
            target_z = float(np.clip(carrot_pos[2], min_flight_z_m, max_flight_z_m))
            dz = abs(target_z - float(pos[2]))
            if dz > 0.30:
                speed = 0.0
            elif dz > 0.14:
                speed *= max(0.18, (0.30 - dz) / (0.30 - 0.14))
        elif desired_z_override is not None:
            target_z = float(desired_z_override)
            if (target_z - float(pos[2])) > climb_gate_m:
                speed = 0.0
        else:
            target_z = float(pos[2])

        # Pursuit direction toward carrot + gentle cross-track pull toward closest point.
        closest_pt = trajectory.points[idx]
        dir_x = cdx
        dir_y = cdy
        dist_carrot = math.hypot(dir_x, dir_y)
        if dist_carrot > 1e-6 and speed > 0.0:
            ux = dir_x / dist_carrot
            uy = dir_y / dist_carrot
            ct_x = cfg.cross_track_gain * float(closest_pt[0] - pos[0])
            ct_y = cfg.cross_track_gain * float(closest_pt[1] - pos[1])
            steer_x = ux + ct_x
            steer_y = uy + ct_y
            # Ensure cross-track pull never reverses forward progression.
            if steer_x * ux + steer_y * uy <= 0.1:
                steer_x, steer_y = ux, uy
            s_norm = math.hypot(steer_x, steer_y)
            target_vx = speed * (steer_x / s_norm)
            target_vy = speed * (steer_y / s_norm)
        else:
            target_vx = 0.0
            target_vy = 0.0

        # Slew-rate limiter for C^1 continuous velocity commands.
        target_v = np.array([target_vx, target_vy], dtype=np.float64)
        dv = target_v - self._prev_vxy
        dv_norm = float(np.linalg.norm(dv))
        max_rate = (2.5 * cfg.max_vel_accel_m_s2) if speed <= 1e-6 else cfg.max_vel_accel_m_s2
        max_dv = max_rate * dt_f
        if dv_norm > max_dv and dv_norm > 1e-9:
            dv = dv * (max_dv / dv_norm)
        cmd_v = self._prev_vxy + dv
        self._prev_vxy = cmd_v

        return PursuitCommand(
            vx=float(cmd_v[0]),
            vy=float(cmd_v[1]),
            target_z=target_z,
            desired_yaw=desired_yaw,
            lookahead_point=(
                float(carrot_pos[0]),
                float(carrot_pos[1]),
                float(carrot_pos[2]),
            ),
            closest_index=idx,
            cross_track_error_m=cte,
            remaining_length_m=remaining_s,
            curvature=kappa_eff,
            arrived=False,
        )
