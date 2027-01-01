"""Classical 9-state Extended Kalman Filter (EKF) for drone state estimation.

State vector (9D):
    x = [px, py, pz, vx, vy, vz, yaw, bgz, b_baro]^T

Fuses noisy IMU body acceleration + gyro yaw rate with:
- Barometer altitude (observing pz + b_baro)
- RGB-D Visual Odometry position (or full pose when vision yaw is independent)
- Pose-graph loop-closure SE(2) corrections (online gyro bias calibration)

Uses Joseph-form covariance updates and chi-square Mahalanobis outlier gating.
Strictly zero ML.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from quadro_flies.mapping.pose_graph import wrap_angle


@dataclass(frozen=True)
class EKFConfig:
    """Process, measurement, and gating parameters for :class:`DroneStateEKF`."""

    sigma_accel_xy: float = 0.45
    sigma_accel_z: float = 0.35
    sigma_gyro_z: float = math.radians(1.5)
    sigma_bgz_walk: float = math.radians(0.25)
    sigma_baro_walk: float = 0.006
    vel_damping: float = 0.25
    vo_pos_xy_std: float = 0.045
    vo_pos_z_std: float = 0.055
    vo_yaw_std: float = math.radians(2.5)
    baro_z_std: float = 0.04
    loop_pos_xy_std: float = 0.015
    loop_yaw_std: float = math.radians(0.8)
    chi2_gate_vo_pos: float = 16.27   # 3 dof, p=0.999
    chi2_gate_vo_pose: float = 18.47  # 4 dof, p=0.999
    chi2_gate_baro: float = 10.83     # 1 dof, p=0.999


@dataclass(frozen=True)
class EKFState:
    """Snapshot of the filtered drone state and marginal uncertainties."""

    pos: np.ndarray
    vel: np.ndarray
    yaw: float
    gyro_bias_z: float
    baro_bias: float
    pos_std: np.ndarray
    yaw_std: float


class DroneStateEKF:
    """9-state zero-ML Extended Kalman Filter with Joseph updates and chi2 gating."""

    def __init__(self, config: EKFConfig | None = None) -> None:
        self.config = config or EKFConfig()
        self._x = np.zeros(9, dtype=np.float64)
        self._p = np.eye(9, dtype=np.float64)
        self.rejected_updates = 0
        self.reset(np.zeros(3, dtype=np.float64), initial_yaw=0.0)

    def reset(
        self,
        initial_pos: np.ndarray,
        initial_yaw: float = 0.0,
        initial_vel: np.ndarray | None = None,
    ) -> None:
        """Reset filter state, covariance, and outlier counters."""
        pos = np.asarray(initial_pos, dtype=np.float64).reshape(3)
        vel = (
            np.zeros(3, dtype=np.float64)
            if initial_vel is None
            else np.asarray(initial_vel, dtype=np.float64).reshape(3)
        )
        self._x = np.array(
            [
                pos[0],
                pos[1],
                pos[2],
                vel[0],
                vel[1],
                vel[2],
                wrap_angle(float(initial_yaw)),
                0.0,
                0.0,
            ],
            dtype=np.float64,
        )
        self._p = np.diag(
            np.array(
                [
                    0.02**2,
                    0.02**2,
                    0.02**2,
                    0.10**2,
                    0.10**2,
                    0.10**2,
                    math.radians(2.0) ** 2,
                    math.radians(4.0) ** 2,
                    0.06**2,
                ],
                dtype=np.float64,
            )
        )
        self.rejected_updates = 0

    @property
    def state(self) -> EKFState:
        """Return an immutable snapshot of the current EKF state estimate."""
        return EKFState(
            pos=self._x[0:3].copy(),
            vel=self._x[3:6].copy(),
            yaw=float(self._x[6]),
            gyro_bias_z=float(self._x[7]),
            baro_bias=float(self._x[8]),
            pos_std=np.sqrt(np.maximum(0.0, np.diag(self._p)[0:3])),
            yaw_std=float(math.sqrt(max(0.0, float(self._p[6, 6])))),
        )

    def predict(
        self,
        accel_body_m_s2: np.ndarray,
        gyro_z_rad_s: float,
        dt: float,
    ) -> EKFState:
        """Propagate state and covariance forward using noisy IMU readings."""
        cfg = self.config
        dt_s = max(1e-4, float(dt))
        ab = np.asarray(accel_body_m_s2, dtype=np.float64).reshape(3)
        yaw = float(self._x[6])
        bgz = float(self._x[7])
        cy = math.cos(yaw)
        sy = math.sin(yaw)

        ax_w = cy * ab[0] - sy * ab[1]
        ay_w = sy * ab[0] + cy * ab[1]
        az_w = ab[2]
        a_w = np.array([ax_w, ay_w, az_w], dtype=np.float64)

        damp = math.exp(-cfg.vel_damping * dt_s)
        dt2 = 0.5 * dt_s * dt_s

        # State propagation.
        self._x[0:3] += self._x[3:6] * dt_s + dt2 * a_w
        self._x[3:6] = damp * self._x[3:6] + a_w * dt_s
        self._x[6] = wrap_angle(yaw + (float(gyro_z_rad_s) - bgz) * dt_s)

        # Analytical 9x9 Jacobian F = df/dx.
        f = np.eye(9, dtype=np.float64)
        f[0, 3] = dt_s
        f[1, 4] = dt_s
        f[2, 5] = dt_s
        f[3, 3] = damp
        f[4, 4] = damp
        f[5, 5] = damp

        dax_dyaw = -sy * ab[0] - cy * ab[1]
        day_dyaw = cy * ab[0] - sy * ab[1]
        f[0, 6] = dt2 * dax_dyaw
        f[1, 6] = dt2 * day_dyaw
        f[3, 6] = dt_s * dax_dyaw
        f[4, 6] = dt_s * day_dyaw
        f[6, 7] = -dt_s

        # Discrete process noise covariance Q.
        q = np.zeros((9, 9), dtype=np.float64)
        q_axy = cfg.sigma_accel_xy**2
        q_az = cfg.sigma_accel_z**2
        dt_p2 = dt_s * dt_s
        dt_p3 = dt_p2 * dt_s
        dt_p4 = dt_p3 * dt_s
        for idx, var_a in ((0, q_axy), (1, q_axy), (2, q_az)):
            q[idx, idx] = 0.25 * dt_p4 * var_a + 1e-6 * dt_s
            q[idx, idx + 3] = 0.5 * dt_p3 * var_a
            q[idx + 3, idx] = 0.5 * dt_p3 * var_a
            q[idx + 3, idx + 3] = dt_p2 * var_a + 1e-4 * dt_s

        q[6, 6] = (cfg.sigma_gyro_z**2) * dt_s
        q[7, 7] = (cfg.sigma_bgz_walk**2) * dt_s
        q[8, 8] = (cfg.sigma_baro_walk**2) * dt_s

        self._p = f @ self._p @ f.T + q
        self._p = 0.5 * (self._p + self._p.T)
        return self.state

    def _joseph_update(
        self,
        h: np.ndarray,
        residual: np.ndarray,
        r: np.ndarray,
        chi2_gate: float | None = None,
    ) -> bool:
        s = h @ self._p @ h.T + r
        s = 0.5 * (s + s.T)
        try:
            s_inv_res = np.linalg.solve(s, residual)
            d2 = float(residual.T @ s_inv_res)
        except np.linalg.LinAlgError:
            self.rejected_updates += 1
            return False

        if not math.isfinite(d2):
            self.rejected_updates += 1
            return False
        if chi2_gate is not None and d2 > float(chi2_gate):
            self.rejected_updates += 1
            return False

        try:
            s_inv = np.linalg.inv(s)
        except np.linalg.LinAlgError:
            self.rejected_updates += 1
            return False

        k = self._p @ h.T @ s_inv
        self._x = self._x + k @ residual
        self._x[6] = wrap_angle(float(self._x[6]))
        self._x[7] = float(np.clip(self._x[7], -0.5, 0.5))
        self._x[8] = float(np.clip(self._x[8], -1.0, 1.0))

        i_kh = np.eye(9, dtype=np.float64) - k @ h
        self._p = i_kh @ self._p @ i_kh.T + k @ r @ k.T
        self._p = 0.5 * (self._p + self._p.T)
        return True

    def update_barometer(self, baro_z_m: float) -> bool:
        """Fuse barometer altitude observing ``pz + b_baro``."""
        h = np.zeros((1, 9), dtype=np.float64)
        h[0, 2] = 1.0
        h[0, 8] = 1.0
        res = np.array([float(baro_z_m) - (self._x[2] + self._x[8])], dtype=np.float64)
        r = np.array([[self.config.baro_z_std**2]], dtype=np.float64)
        return self._joseph_update(h, res, r, chi2_gate=self.config.chi2_gate_baro)

    def update_vo_position(
        self,
        vo_pos: np.ndarray,
        used_fallback: bool = False,
        inliers: int = 20,
        include_z: bool = True,
    ) -> bool:
        """Fuse VO position (3D or 2D XY) without treating IMU-derived yaw as independent."""
        if used_fallback:
            return False
        pos = np.asarray(vo_pos, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(pos)):
            self.rejected_updates += 1
            return False
        scale = max(1.0, 25.0 / float(max(1, inliers)))
        if include_z:
            h = np.zeros((3, 9), dtype=np.float64)
            h[0, 0] = 1.0
            h[1, 1] = 1.0
            h[2, 2] = 1.0
            res = pos - self._x[0:3]
            r = np.diag(
                np.array(
                    [
                        (self.config.vo_pos_xy_std**2) * scale,
                        (self.config.vo_pos_xy_std**2) * scale,
                        (self.config.vo_pos_z_std**2) * scale,
                    ],
                    dtype=np.float64,
                )
            )
            gate = self.config.chi2_gate_vo_pos
        else:
            h = np.zeros((2, 9), dtype=np.float64)
            h[0, 0] = 1.0
            h[1, 1] = 1.0
            res = pos[0:2] - self._x[0:2]
            r = np.diag(
                np.array(
                    [
                        (self.config.vo_pos_xy_std**2) * scale,
                        (self.config.vo_pos_xy_std**2) * scale,
                    ],
                    dtype=np.float64,
                )
            )
            gate = 13.82  # 2 dof, p=0.999
        return self._joseph_update(h, res, r, chi2_gate=gate)

    def update_vo_pose(
        self,
        vo_pos: np.ndarray,
        vo_yaw: float,
        used_fallback: bool = False,
        inliers: int = 20,
        include_z: bool = True,
    ) -> bool:
        """Fuse VO pose ``(x, y, [z], yaw)`` when yaw comes from vision."""
        if used_fallback:
            return False
        pos = np.asarray(vo_pos, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(pos)) or not math.isfinite(vo_yaw):
            self.rejected_updates += 1
            return False
        scale = max(1.0, 25.0 / float(max(1, inliers)))
        if include_z:
            h = np.zeros((4, 9), dtype=np.float64)
            h[0, 0] = 1.0
            h[1, 1] = 1.0
            h[2, 2] = 1.0
            h[3, 6] = 1.0
            res = np.array(
                [
                    pos[0] - self._x[0],
                    pos[1] - self._x[1],
                    pos[2] - self._x[2],
                    wrap_angle(float(vo_yaw) - float(self._x[6])),
                ],
                dtype=np.float64,
            )
            r = np.diag(
                np.array(
                    [
                        (self.config.vo_pos_xy_std**2) * scale,
                        (self.config.vo_pos_xy_std**2) * scale,
                        (self.config.vo_pos_z_std**2) * scale,
                        (self.config.vo_yaw_std**2) * scale,
                    ],
                    dtype=np.float64,
                )
            )
            gate = self.config.chi2_gate_vo_pose
        else:
            h = np.zeros((3, 9), dtype=np.float64)
            h[0, 0] = 1.0
            h[1, 1] = 1.0
            h[2, 6] = 1.0
            res = np.array(
                [
                    pos[0] - self._x[0],
                    pos[1] - self._x[1],
                    wrap_angle(float(vo_yaw) - float(self._x[6])),
                ],
                dtype=np.float64,
            )
            r = np.diag(
                np.array(
                    [
                        (self.config.vo_pos_xy_std**2) * scale,
                        (self.config.vo_pos_xy_std**2) * scale,
                        (self.config.vo_yaw_std**2) * scale,
                    ],
                    dtype=np.float64,
                )
            )
            gate = 16.27  # 3 dof, p=0.999
        return self._joseph_update(h, res, r, chi2_gate=gate)

    def update_loop_closure(
        self,
        x_m: float,
        y_m: float,
        yaw_rad: float,
    ) -> bool:
        """Apply a tight ungated SE(2) update when pose-graph loop closure fires."""
        if not (math.isfinite(x_m) and math.isfinite(y_m) and math.isfinite(yaw_rad)):
            return False
        h = np.zeros((3, 9), dtype=np.float64)
        h[0, 0] = 1.0
        h[1, 1] = 1.0
        h[2, 6] = 1.0
        res = np.array(
            [
                float(x_m) - self._x[0],
                float(y_m) - self._x[1],
                wrap_angle(float(yaw_rad) - float(self._x[6])),
            ],
            dtype=np.float64,
        )
        r = np.diag(
            np.array(
                [
                    self.config.loop_pos_xy_std**2,
                    self.config.loop_pos_xy_std**2,
                    self.config.loop_yaw_std**2,
                ],
                dtype=np.float64,
            )
        )
        prev_bgz = float(self._x[7])
        ok = self._joseph_update(h, res, r, chi2_gate=None)
        if not ok:
            return False
        max_dbgz = math.radians(0.8)
        self._x[7] = float(np.clip(self._x[7], prev_bgz - max_dbgz, prev_bgz + max_dbgz))
        self._x[0] = float(x_m)
        self._x[1] = float(y_m)
        self._x[6] = wrap_angle(float(yaw_rad))
        self._p[6, 7] = 0.0
        self._p[7, 6] = 0.0
        return True
