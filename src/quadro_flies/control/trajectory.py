"""Classical zero-ML spline trajectory generation and smoothness metrics."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from quadro_flies.mapping.occupancy_grid import OccupancyGrid
from quadro_flies.mapping.voxel_grid import VoxelGrid


def _wrap_angle(angle_rad: float) -> float:
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


@dataclass(frozen=True)
class TrajectoryConfig:
    """Parameters for collision-checked minimum-snap and cubic trajectories."""

    spline_type: str = "min_snap"
    nominal_speed_m_s: float = 0.70
    max_speed_m_s: float = 1.00
    max_accel_m_s2: float = 1.50
    sample_spacing_m: float = 0.05
    corner_guard_dist_m: float = 0.32
    corner_angle_deg: float = 25.0
    max_collision_subdivisions: int = 4
    min_flight_z_m: float = 0.35
    max_flight_z_m: float = 1.85


@dataclass(frozen=True)
class TrajectoryMetrics:
    """Smoothness and path-tracking error statistics for a flight segment."""

    num_samples: int
    path_length_m: float
    mean_speed_m_s: float
    max_speed_m_s: float
    rms_accel_m_s2: float
    rms_jerk_m_s3: float
    mean_abs_curvature_inv_m: float
    heading_change_rad_per_m: float
    stop_fraction: float
    cte_rmse_m: float
    cte_max_m: float
    cte_samples: int


@dataclass
class SmoothTrajectory:
    """Dense arc-length parameterized smooth trajectory with derivatives."""

    points: np.ndarray            # (N, 3) float64 world XYZ
    velocities: np.ndarray        # (N, 3) float64
    accelerations: np.ndarray     # (N, 3) float64
    jerks: np.ndarray             # (N, 3) float64
    curvatures: np.ndarray        # (N,) float64
    times: np.ndarray             # (N,) float64
    arc_lengths: np.ndarray       # (N,) float64
    total_length_m: float
    total_duration_sec: float
    waypoints: tuple[tuple[float, float, float], ...]
    spline_type: str
    is_3d: bool
    used_linear_fallback: bool = False

    def points_xy(self) -> tuple[tuple[float, float], ...]:
        """Return trajectory samples as ``(x, y)`` tuples."""
        return tuple((float(p[0]), float(p[1])) for p in self.points)

    def points_xyz(self) -> tuple[tuple[float, float, float], ...]:
        """Return trajectory samples as ``(x, y, z)`` tuples."""
        return tuple((float(p[0]), float(p[1]), float(p[2])) for p in self.points)

    def sample_at_arc_length(self, s: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Linearly interpolate ``(pos_xyz, vel_xyz, curvature)`` at arc length ``s``."""
        n = int(self.points.shape[0])
        if n == 0:
            return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64), 0.0
        if n == 1 or self.total_length_m <= 1e-6:
            return (
                self.points[0].copy(),
                self.velocities[0].copy(),
                float(self.curvatures[0]),
            )
        s_clamped = max(0.0, min(self.total_length_m, float(s)))
        idx = int(np.searchsorted(self.arc_lengths, s_clamped, side="right")) - 1
        idx = max(0, min(n - 2, idx))
        s0 = float(self.arc_lengths[idx])
        s1 = float(self.arc_lengths[idx + 1])
        denom = s1 - s0
        alpha = 0.0 if denom <= 1e-9 else (s_clamped - s0) / denom
        pos = (1.0 - alpha) * self.points[idx] + alpha * self.points[idx + 1]
        vel = (1.0 - alpha) * self.velocities[idx] + alpha * self.velocities[idx + 1]
        curv = (1.0 - alpha) * float(self.curvatures[idx]) + alpha * float(
            self.curvatures[idx + 1]
        )
        return pos, vel, float(curv)

    def project_point(
        self,
        pos_xyz: np.ndarray,
        min_index: int = 0,
        search_window: int = 50,
    ) -> tuple[int, float, float]:
        """Monotonically project ``pos_xyz`` forward onto the trajectory.

        Returns ``(closest_idx, closest_s, cross_track_error_m)``.
        """
        n = int(self.points.shape[0])
        if n == 0:
            return 0, 0.0, 0.0
        dims = 3 if self.is_3d else 2
        q = np.asarray(pos_xyz, dtype=np.float64)[:dims]
        start = max(0, min(n - 1, int(min_index)))
        if start >= n - 1:
            err = float(np.linalg.norm(self.points[-1, :dims] - q))
            return n - 1, float(self.arc_lengths[-1]), err

        end = min(n, start + max(5, int(search_window)))
        diffs = self.points[start:end, :dims] - q
        dists = np.linalg.norm(diffs, axis=1)
        local_best = int(np.argmin(dists))
        best_idx = start + local_best
        best_dist = float(dists[local_best])

        # Recover cleanly if the drone moved beyond the local forward window.
        if best_dist > 0.75 and end < n:
            all_diffs = self.points[start:, :dims] - q
            all_dists = np.linalg.norm(all_diffs, axis=1)
            all_best = int(np.argmin(all_dists))
            if float(all_dists[all_best]) < best_dist:
                best_idx = start + all_best
                best_dist = float(all_dists[all_best])

        return best_idx, float(self.arc_lengths[best_idx]), best_dist


def _to_3d_array(
    waypoints: Sequence[tuple[float, float]] | Sequence[tuple[float, float, float]],
    default_z: float,
    is_3d: bool,
) -> np.ndarray:
    pts: list[tuple[float, float, float]] = []
    for wp in waypoints:
        if len(wp) >= 3 and is_3d:
            pts.append((float(wp[0]), float(wp[1]), float(wp[2])))
        elif len(wp) >= 3:
            pts.append((float(wp[0]), float(wp[1]), float(wp[2])))
        else:
            pts.append((float(wp[0]), float(wp[1]), float(default_z)))
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def _deduplicate_points(pts: np.ndarray, min_sep_m: float = 0.03) -> np.ndarray:
    if pts.shape[0] <= 1:
        return pts
    kept: list[np.ndarray] = [pts[0]]
    for i in range(1, pts.shape[0]):
        if float(np.linalg.norm(pts[i] - kept[-1])) >= min_sep_m:
            kept.append(pts[i])
    if len(kept) == 1 and float(np.linalg.norm(pts[-1] - kept[0])) > 1e-6:
        kept.append(pts[-1])
    elif len(kept) >= 2 and float(np.linalg.norm(pts[-1] - kept[-1])) > 1e-6:
        kept[-1] = pts[-1]
    return np.asarray(kept, dtype=np.float64)


def _insert_corner_guards(
    pts: np.ndarray,
    guard_dist_m: float,
    corner_angle_deg: float,
) -> np.ndarray:
    """Insert guard knots near sharp corners to localize bends and prevent overshoot."""
    n = int(pts.shape[0])
    if n <= 2 or guard_dist_m <= 1e-3:
        return pts

    cos_thresh = math.cos(math.radians(float(corner_angle_deg)))
    is_sharp = np.zeros(n, dtype=bool)
    for i in range(1, n - 1):
        v_in = pts[i] - pts[i - 1]
        v_out = pts[i + 1] - pts[i]
        n_in = float(np.linalg.norm(v_in))
        n_out = float(np.linalg.norm(v_out))
        if n_in < 1e-6 or n_out < 1e-6:
            continue
        cos_ang = float(np.dot(v_in, v_out) / (n_in * n_out))
        if cos_ang < cos_thresh:
            is_sharp[i] = True

    out: list[np.ndarray] = [pts[0]]
    for i in range(n - 1):
        p0 = pts[i]
        p1 = pts[i + 1]
        seg = p1 - p0
        seg_len = float(np.linalg.norm(seg))
        if seg_len > 2.2 * guard_dist_m and (is_sharp[i] or is_sharp[i + 1]):
            u = seg / seg_len
            d = min(guard_dist_m, 0.35 * seg_len)
            if is_sharp[i]:
                out.append(p0 + d * u)
            if is_sharp[i + 1]:
                out.append(p1 - d * u)
        out.append(p1)
    return _deduplicate_points(np.asarray(out, dtype=np.float64), min_sep_m=0.03)


def _segment_durations(knots: np.ndarray, nominal_speed_m_s: float) -> np.ndarray:
    speed = max(0.15, float(nominal_speed_m_s))
    seg_lens = np.linalg.norm(np.diff(knots, axis=0), axis=1)
    return np.maximum(0.25, seg_lens / speed)


def _poly_deriv_row(tau: float, order: int) -> np.ndarray:
    row = np.zeros(8, dtype=np.float64)
    for k in range(order, 8):
        coeff = 1.0
        for j in range(order):
            coeff *= float(k - j)
        row[k] = coeff * (tau ** (k - order))
    return row


def _solve_min_snap_1d(
    values: np.ndarray,
    seg_durations: np.ndarray,
    v0: float,
    v_end: float = 0.0,
) -> np.ndarray:
    """Solve 7th-order minimum-snap piecewise polynomial coefficients (M, 8)."""
    m = int(seg_durations.shape[0])
    n_vars = 8 * m
    t_ref = max(0.25, float(np.median(seg_durations)))

    # Base integral of (d^4/dtau^4 p(tau))^2 over tau in [0, 1].
    q_base = np.zeros((8, 8), dtype=np.float64)
    for r in range(4, 8):
        fr = float(r * (r - 1) * (r - 2) * (r - 3))
        for c in range(4, 8):
            fc = float(c * (c - 1) * (c - 2) * (c - 3))
            q_base[r, c] = (fr * fc) / float(r + c - 7)

    h_mat = np.zeros((n_vars, n_vars), dtype=np.float64)
    for i in range(m):
        scale = (t_ref / float(seg_durations[i])) ** 7
        sl = slice(8 * i, 8 * (i + 1))
        h_mat[sl, sl] = q_base * scale

    n_eq = 5 * m + 3
    a_mat = np.zeros((n_eq, n_vars), dtype=np.float64)
    b_vec = np.zeros(n_eq, dtype=np.float64)
    row = 0

    # Segment endpoint positions (2M rows).
    p0_row = _poly_deriv_row(0.0, 0)
    p1_row = _poly_deriv_row(1.0, 0)
    for i in range(m):
        sl = slice(8 * i, 8 * (i + 1))
        a_mat[row, sl] = p0_row
        b_vec[row] = float(values[i])
        row += 1
        a_mat[row, sl] = p1_row
        b_vec[row] = float(values[i + 1])
        row += 1

    # Start boundary: v(0)=v0, a(0)=0, j(0)=0.
    t0 = float(seg_durations[0])
    a_mat[row, 0:8] = _poly_deriv_row(0.0, 1)
    b_vec[row] = float(v0) * t0
    row += 1
    a_mat[row, 0:8] = _poly_deriv_row(0.0, 2)
    row += 1
    a_mat[row, 0:8] = _poly_deriv_row(0.0, 3)
    row += 1

    # End boundary: v(T)=v_end, a(T)=0, j(T)=0.
    tm = float(seg_durations[-1])
    sl_last = slice(8 * (m - 1), 8 * m)
    a_mat[row, sl_last] = _poly_deriv_row(1.0, 1)
    b_vec[row] = float(v_end) * tm
    row += 1
    a_mat[row, sl_last] = _poly_deriv_row(1.0, 2)
    row += 1
    a_mat[row, sl_last] = _poly_deriv_row(1.0, 3)
    row += 1

    # Interior C^1, C^2, C^3 continuity.
    for i in range(m - 1):
        ti = float(seg_durations[i])
        tn = float(seg_durations[i + 1])
        sl_a = slice(8 * i, 8 * (i + 1))
        sl_b = slice(8 * (i + 1), 8 * (i + 2))
        for order in (1, 2, 3):
            s_a = (t_ref / ti) ** order
            s_b = (t_ref / tn) ** order
            a_mat[row, sl_a] = _poly_deriv_row(1.0, order) * s_a
            a_mat[row, sl_b] = -_poly_deriv_row(0.0, order) * s_b
            row += 1

    if m == 1:
        coeffs = np.linalg.solve(a_mat, b_vec)
        return coeffs.reshape(1, 8)

    # KKT system for equality-constrained quadratic program.
    kkt_size = n_vars + n_eq
    kkt = np.zeros((kkt_size, kkt_size), dtype=np.float64)
    kkt[:n_vars, :n_vars] = 2.0 * h_mat + 1e-9 * np.eye(n_vars, dtype=np.float64)
    kkt[:n_vars, n_vars:] = a_mat.T
    kkt[n_vars:, :n_vars] = a_mat
    rhs = np.zeros(kkt_size, dtype=np.float64)
    rhs[n_vars:] = b_vec
    sol = np.linalg.solve(kkt, rhs)
    return sol[:n_vars].reshape(m, 8)


def _eval_min_snap(
    knots: np.ndarray,
    seg_durations: np.ndarray,
    v0_3d: np.ndarray,
    sample_spacing_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]:
    m = int(seg_durations.shape[0])
    coeffs_axes = [
        _solve_min_snap_1d(knots[:, axis], seg_durations, float(v0_3d[axis]), 0.0)
        for axis in range(3)
    ]
    pts_list: list[np.ndarray] = []
    vel_list: list[np.ndarray] = []
    acc_list: list[np.ndarray] = []
    jrk_list: list[np.ndarray] = []
    t_list: list[np.ndarray] = []
    seg_ids: list[int] = []

    t_offset = 0.0
    for i in range(m):
        ti = float(seg_durations[i])
        seg_len = float(np.linalg.norm(knots[i + 1] - knots[i]))
        n_seg = max(4, int(math.ceil(seg_len / max(0.01, sample_spacing_m))))
        taus = np.linspace(0.0, 1.0, n_seg, endpoint=(i == m - 1))
        if i == m - 1 and taus.size < 2:
            taus = np.array([0.0, 1.0], dtype=np.float64)
        p_seg = np.zeros((taus.size, 3), dtype=np.float64)
        v_seg = np.zeros((taus.size, 3), dtype=np.float64)
        a_seg = np.zeros((taus.size, 3), dtype=np.float64)
        j_seg = np.zeros((taus.size, 3), dtype=np.float64)
        for k_idx, tau in enumerate(taus):
            tf = float(tau)
            r0 = _poly_deriv_row(tf, 0)
            r1 = _poly_deriv_row(tf, 1) / ti
            r2 = _poly_deriv_row(tf, 2) / (ti * ti)
            r3 = _poly_deriv_row(tf, 3) / (ti * ti * ti)
            for axis in range(3):
                c = coeffs_axes[axis][i]
                p_seg[k_idx, axis] = float(r0 @ c)
                v_seg[k_idx, axis] = float(r1 @ c)
                a_seg[k_idx, axis] = float(r2 @ c)
                j_seg[k_idx, axis] = float(r3 @ c)
        pts_list.append(p_seg)
        vel_list.append(v_seg)
        acc_list.append(a_seg)
        jrk_list.append(j_seg)
        t_list.append(t_offset + taus * ti)
        seg_ids.extend([i] * int(taus.size))
        t_offset += ti

    return (
        np.vstack(pts_list),
        np.vstack(vel_list),
        np.vstack(acc_list),
        np.vstack(jrk_list),
        np.concatenate(t_list),
        seg_ids,
    )


def _eval_cubic(
    knots: np.ndarray,
    seg_durations: np.ndarray,
    v0_3d: np.ndarray,
    sample_spacing_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]:
    t_knots = np.concatenate([[0.0], np.cumsum(seg_durations)])
    cs = CubicSpline(
        t_knots,
        knots,
        axis=0,
        bc_type=((1, v0_3d), (1, np.zeros(3, dtype=np.float64))),
    )
    m = int(seg_durations.shape[0])
    t_list: list[np.ndarray] = []
    seg_ids: list[int] = []
    for i in range(m):
        seg_len = float(np.linalg.norm(knots[i + 1] - knots[i]))
        n_seg = max(4, int(math.ceil(seg_len / max(0.01, sample_spacing_m))))
        ts = np.linspace(
            float(t_knots[i]),
            float(t_knots[i + 1]),
            n_seg,
            endpoint=(i == m - 1),
        )
        t_list.append(ts)
        seg_ids.extend([i] * int(ts.size))
    t_all = np.concatenate(t_list)
    return cs(t_all), cs(t_all, 1), cs(t_all, 2), cs(t_all, 3), t_all, seg_ids


def _eval_linear(
    knots: np.ndarray,
    nominal_speed_m_s: float,
    sample_spacing_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    speed = max(0.15, float(nominal_speed_m_s))
    m = int(knots.shape[0]) - 1
    pts_list: list[np.ndarray] = []
    vel_list: list[np.ndarray] = []
    t_list: list[np.ndarray] = []
    t_offset = 0.0
    for i in range(m):
        seg = knots[i + 1] - knots[i]
        seg_len = float(np.linalg.norm(seg))
        ti = max(0.1, seg_len / speed)
        n_seg = max(2, int(math.ceil(seg_len / max(0.01, sample_spacing_m))))
        alphas = np.linspace(0.0, 1.0, n_seg, endpoint=(i == m - 1))
        p_seg = knots[i] + alphas[:, None] * seg[None, :]
        dir_v = (seg / seg_len) * speed if seg_len > 1e-6 else np.zeros(3, dtype=np.float64)
        v_seg = np.repeat(dir_v[None, :], alphas.size, axis=0)
        pts_list.append(p_seg)
        vel_list.append(v_seg)
        t_list.append(t_offset + alphas * ti)
        t_offset += ti
    pts = np.vstack(pts_list)
    vels = np.vstack(vel_list)
    zeros = np.zeros_like(pts)
    return pts, vels, zeros, zeros, np.concatenate(t_list)


def _compute_arc_lengths_and_curvature(
    pts: np.ndarray,
    vels: np.ndarray,
    accs: np.ndarray,
    is_3d: bool,
) -> tuple[np.ndarray, np.ndarray]:
    n = int(pts.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.float64)
    dims = 3 if is_3d else 2
    step_dists = np.linalg.norm(np.diff(pts[:, :dims], axis=0), axis=1)
    arc_lengths = np.concatenate([[0.0], np.cumsum(step_dists)])

    curv = np.zeros(n, dtype=np.float64)
    if is_3d:
        speeds = np.linalg.norm(vels, axis=1)
        cross = np.cross(vels, accs)
        cross_norm = np.linalg.norm(cross, axis=1)
        valid = speeds >= 0.05
        curv[valid] = cross_norm[valid] / np.maximum(speeds[valid], 1e-3) ** 3
    else:
        vx, vy = vels[:, 0], vels[:, 1]
        ax, ay = accs[:, 0], accs[:, 1]
        sp_sq = vx * vx + vy * vy
        valid = sp_sq >= (0.05 * 0.05)
        curv[valid] = np.abs(vx[valid] * ay[valid] - vy[valid] * ax[valid]) / (
            np.maximum(sp_sq[valid], 1e-6) ** 1.5
        )
    curv = np.clip(curv, 0.0, 10.0)
    return arc_lengths, curv


def make_grid_safety_checker(
    grid: OccupancyGrid,
    robot_radius_m: float = 0.28,
) -> Callable[[float, float, float], bool]:
    """Build a fast closure checking if ``(x, y, z)`` is inside 2D free C-space."""
    cls = grid.classification()
    inflated = grid.inflated_obstacles(robot_radius_m=robot_radius_m)

    def _is_safe(x: float, y: float, _z: float) -> bool:
        ix, iy = grid.world_to_cell(x, y)
        return grid.in_bounds(ix, iy) and bool(cls[iy, ix] == 0 and not inflated[iy, ix])

    return _is_safe


def make_voxel_safety_checker(
    voxel_grid: VoxelGrid,
    robot_radius_xy_m: float = 0.26,
    robot_radius_z_m: float = 0.30,
) -> Callable[[float, float, float], bool]:
    """Build a fast closure checking if ``(x, y, z)`` is inside 3D free C-space."""
    cls = voxel_grid.classification()
    inflated = voxel_grid.inflated_obstacles(
        robot_radius_xy_m=robot_radius_xy_m,
        robot_radius_z_m=robot_radius_z_m,
    )
    z_lo = float(voxel_grid.config.min_flight_z_m)
    z_hi = float(voxel_grid.config.max_flight_z_m)

    def _is_safe(x: float, y: float, z: float) -> bool:
        if z < z_lo or z > z_hi:
            return False
        ix, iy, iz = voxel_grid.world_to_voxel(x, y, z)
        return voxel_grid.in_bounds(ix, iy, iz) and bool(
            cls[iz, iy, ix] == 0 and not inflated[iz, iy, ix]
        )

    return _is_safe


def generate_smooth_trajectory(
    waypoints: Sequence[tuple[float, float]] | Sequence[tuple[float, float, float]],
    config: TrajectoryConfig | None = None,
    is_point_safe: Callable[[float, float, float], bool] | None = None,
    initial_velocity: tuple[float, float, float] | np.ndarray | None = None,
    default_z: float = 1.0,
    is_3d: bool = False,
) -> SmoothTrajectory:
    """Smooth a discrete A* polyline into a collision-checked spline trajectory."""
    cfg = config or TrajectoryConfig()
    mode = str(cfg.spline_type).replace("-", "_").lower()
    if mode not in ("min_snap", "cubic"):
        raise ValueError(f"Unknown spline_type {cfg.spline_type!r}; expected min_snap or cubic.")

    base_pts = _deduplicate_points(_to_3d_array(waypoints, default_z=default_z, is_3d=is_3d))
    if base_pts.shape[0] == 0:
        empty = np.zeros((0, 3), dtype=np.float64)
        return SmoothTrajectory(
            points=empty,
            velocities=empty,
            accelerations=empty,
            jerks=empty,
            curvatures=np.zeros(0, dtype=np.float64),
            times=np.zeros(0, dtype=np.float64),
            arc_lengths=np.zeros(0, dtype=np.float64),
            total_length_m=0.0,
            total_duration_sec=0.0,
            waypoints=(),
            spline_type=mode,
            is_3d=is_3d,
        )
    if base_pts.shape[0] == 1:
        p0 = base_pts.copy()
        z0 = np.zeros((1, 3), dtype=np.float64)
        return SmoothTrajectory(
            points=p0,
            velocities=z0,
            accelerations=z0,
            jerks=z0,
            curvatures=np.zeros(1, dtype=np.float64),
            times=np.zeros(1, dtype=np.float64),
            arc_lengths=np.zeros(1, dtype=np.float64),
            total_length_m=0.0,
            total_duration_sec=0.0,
            waypoints=((float(p0[0, 0]), float(p0[0, 1]), float(p0[0, 2])),),
            spline_type=mode,
            is_3d=is_3d,
        )

    v0 = (
        np.zeros(3, dtype=np.float64)
        if initial_velocity is None
        else np.asarray(initial_velocity, dtype=np.float64).reshape(3)
    )
    v0_mag = float(np.linalg.norm(v0))
    if v0_mag > cfg.max_speed_m_s:
        v0 = v0 * (cfg.max_speed_m_s / v0_mag)
    if not is_3d:
        v0[2] = 0.0

    knots = _insert_corner_guards(
        base_pts,
        guard_dist_m=cfg.corner_guard_dist_m,
        corner_angle_deg=cfg.corner_angle_deg,
    )
    start_pt = base_pts[0]
    end_pt = base_pts[-1]
    used_linear_fallback = False

    def _solve_and_sample(
        cur_knots: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]:
        seg_durations = _segment_durations(cur_knots, cfg.nominal_speed_m_s)
        if mode == "min_snap":
            try:
                return _eval_min_snap(cur_knots, seg_durations, v0, cfg.sample_spacing_m)
            except np.linalg.LinAlgError:
                return _eval_cubic(cur_knots, seg_durations, v0, cfg.sample_spacing_m)
        return _eval_cubic(cur_knots, seg_durations, v0, cfg.sample_spacing_m)

    pts, vels, accs, jerks, times, seg_ids = _solve_and_sample(knots)
    if is_3d:
        pts[:, 2] = np.clip(pts[:, 2], cfg.min_flight_z_m, cfg.max_flight_z_m)

    if is_point_safe is not None:
        safe_ok = False
        for _attempt in range(max(1, int(cfg.max_collision_subdivisions)) + 1):
            bad_segments: set[int] = set()
            for idx in range(pts.shape[0]):
                pt = pts[idx]
                if float(np.linalg.norm(pt - start_pt)) <= 0.06:
                    continue
                if float(np.linalg.norm(pt - end_pt)) <= 0.04:
                    continue
                if not is_point_safe(float(pt[0]), float(pt[1]), float(pt[2])):
                    bad_segments.add(seg_ids[idx])

            if not bad_segments:
                safe_ok = True
                break

            if _attempt >= int(cfg.max_collision_subdivisions):
                break

            new_knots: list[np.ndarray] = [knots[0]]
            inserted = False
            for i in range(knots.shape[0] - 1):
                if i in bad_segments:
                    mid = 0.5 * (knots[i] + knots[i + 1])
                    if is_point_safe(float(mid[0]), float(mid[1]), float(mid[2])):
                        new_knots.append(mid)
                        inserted = True
                new_knots.append(knots[i + 1])

            if not inserted:
                break
            knots = _deduplicate_points(np.asarray(new_knots, dtype=np.float64), min_sep_m=0.03)
            pts, vels, accs, jerks, times, seg_ids = _solve_and_sample(knots)
            if is_3d:
                pts[:, 2] = np.clip(pts[:, 2], cfg.min_flight_z_m, cfg.max_flight_z_m)

        if not safe_ok:
            pts, vels, accs, jerks, times = _eval_linear(
                base_pts,
                nominal_speed_m_s=cfg.nominal_speed_m_s,
                sample_spacing_m=cfg.sample_spacing_m,
            )
            if is_3d:
                pts[:, 2] = np.clip(pts[:, 2], cfg.min_flight_z_m, cfg.max_flight_z_m)
            used_linear_fallback = True

    arc_lengths, curvatures = _compute_arc_lengths_and_curvature(pts, vels, accs, is_3d=is_3d)
    wp_tuple = tuple((float(p[0]), float(p[1]), float(p[2])) for p in base_pts)
    return SmoothTrajectory(
        points=pts,
        velocities=vels,
        accelerations=accs,
        jerks=jerks,
        curvatures=curvatures,
        times=times,
        arc_lengths=arc_lengths,
        total_length_m=float(arc_lengths[-1]) if arc_lengths.size > 0 else 0.0,
        total_duration_sec=float(times[-1]) if times.size > 0 else 0.0,
        waypoints=wp_tuple,
        spline_type=("linear_fallback" if used_linear_fallback else mode),
        is_3d=is_3d,
        used_linear_fallback=used_linear_fallback,
    )


def compute_trajectory_metrics(
    positions_xyz: Sequence[tuple[float, float, float]] | np.ndarray,
    dt: float,
    cross_track_errors_m: Sequence[float] = (),
    nav_mask: Sequence[bool] | None = None,
) -> TrajectoryMetrics:
    """Compute smoothness and cross-track error statistics over a flown path."""
    pts = np.asarray(positions_xyz, dtype=np.float64).reshape(-1, 3) if len(positions_xyz) else (
        np.zeros((0, 3), dtype=np.float64)
    )
    cte_arr = np.asarray(cross_track_errors_m, dtype=np.float64)
    cte_rmse = float(np.sqrt(np.mean(cte_arr * cte_arr))) if cte_arr.size > 0 else 0.0
    cte_max = float(np.max(cte_arr)) if cte_arr.size > 0 else 0.0
    n = int(pts.shape[0])
    if n < 4 or dt <= 1e-6:
        return TrajectoryMetrics(
            num_samples=n,
            path_length_m=0.0,
            mean_speed_m_s=0.0,
            max_speed_m_s=0.0,
            rms_accel_m_s2=0.0,
            rms_jerk_m_s3=0.0,
            mean_abs_curvature_inv_m=0.0,
            heading_change_rad_per_m=0.0,
            stop_fraction=0.0,
            cte_rmse_m=cte_rmse,
            cte_max_m=cte_max,
            cte_samples=int(cte_arr.size),
        )

    dt_f = float(dt)
    vel = np.gradient(pts, dt_f, axis=0)
    acc = np.gradient(vel, dt_f, axis=0)
    jerk = np.gradient(acc, dt_f, axis=0)

    if nav_mask is not None:
        mask = np.asarray(nav_mask, dtype=bool)
        if mask.shape[0] != n:
            mask = np.ones(n, dtype=bool)
    else:
        mask = np.ones(n, dtype=bool)

    if not np.any(mask):
        return TrajectoryMetrics(
            num_samples=0,
            path_length_m=0.0,
            mean_speed_m_s=0.0,
            max_speed_m_s=0.0,
            rms_accel_m_s2=0.0,
            rms_jerk_m_s3=0.0,
            mean_abs_curvature_inv_m=0.0,
            heading_change_rad_per_m=0.0,
            stop_fraction=0.0,
            cte_rmse_m=cte_rmse,
            cte_max_m=cte_max,
            cte_samples=int(cte_arr.size),
        )

    v_m = vel[mask]
    a_m = acc[mask]
    j_m = jerk[mask]
    speeds_xy = np.linalg.norm(v_m[:, :2], axis=1)
    speeds_3d = np.linalg.norm(v_m, axis=1)
    acc_mag = np.linalg.norm(a_m, axis=1)
    jerk_mag = np.linalg.norm(j_m, axis=1)

    # Path length over consecutive masked samples.
    step_d = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    step_mask = mask[1:] & mask[:-1]
    path_len = float(np.sum(step_d[step_mask])) if np.any(step_mask) else 0.0

    # Curvature on moving samples.
    vx, vy = v_m[:, 0], v_m[:, 1]
    ax, ay = a_m[:, 0], a_m[:, 1]
    sp_sq = vx * vx + vy * vy
    moving_k = sp_sq >= (0.08 * 0.08)
    if np.any(moving_k):
        k_vals = np.abs(vx[moving_k] * ay[moving_k] - vy[moving_k] * ax[moving_k]) / (
            np.maximum(sp_sq[moving_k], 1e-6) ** 1.5
        )
        mean_curv = float(np.mean(np.clip(k_vals, 0.0, 10.0)))
    else:
        mean_curv = 0.0

    # Heading change per meter across consecutive moving navigation steps.
    headings = np.arctan2(vel[:, 1], vel[:, 0])
    all_sp_xy = np.linalg.norm(vel[:, :2], axis=1)
    h_mask = mask[1:] & mask[:-1] & (all_sp_xy[1:] >= 0.08) & (all_sp_xy[:-1] >= 0.08)
    if np.any(h_mask) and path_len > 1e-6:
        total_dh = 0.0
        for idx in np.flatnonzero(h_mask):
            total_dh += abs(_wrap_angle(float(headings[idx + 1] - headings[idx])))
        heading_per_m = float(total_dh / path_len)
    else:
        heading_per_m = 0.0

    stop_frac = float(np.mean(speeds_xy < 0.08))
    return TrajectoryMetrics(
        num_samples=int(np.sum(mask)),
        path_length_m=path_len,
        mean_speed_m_s=float(np.mean(speeds_3d)),
        max_speed_m_s=float(np.max(speeds_3d)),
        rms_accel_m_s2=float(np.sqrt(np.mean(acc_mag * acc_mag))),
        rms_jerk_m_s3=float(np.sqrt(np.mean(jerk_mag * jerk_mag))),
        mean_abs_curvature_inv_m=mean_curv,
        heading_change_rad_per_m=heading_per_m,
        stop_fraction=stop_frac,
        cte_rmse_m=cte_rmse,
        cte_max_m=cte_max,
        cte_samples=int(cte_arr.size),
    )
