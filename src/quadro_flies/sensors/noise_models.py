"""Configurable zero-ML sensor noise, bias drift, and dropout models.

Simulates realistic embedded hardware imperfections for:
- RGB-D depth cameras (range-quadratic noise, random & edge NaN dropouts)
- MEMS IMU (gyro yaw-rate noise, turn-on bias & random walk, accel noise/bias)
- Barometer (Gaussian jitter, turn-on offset & slow pressure drift)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from quadro_flies.mapping.pose_graph import wrap_angle
from quadro_flies.sensors.pov_camera import CameraFrame


@dataclass(frozen=True)
class SensorNoiseConfig:
    """Noise, bias, and dropout parameters for onboard simulated sensors."""

    depth_sigma_base_m: float = 0.0
    depth_sigma_quad_m: float = 0.0
    depth_dropout_prob: float = 0.0
    depth_edge_dropout_prob: float = 0.0
    imu_gyro_noise_rad_s: float = 0.0
    imu_gyro_bias_init_rad_s: float = 0.0
    imu_gyro_bias_walk_rad_s_sqrt_s: float = 0.0
    imu_accel_noise_m_s2: float = 0.0
    imu_accel_bias_init_m_s2: float = 0.0
    baro_noise_m: float = 0.0
    baro_bias_init_m: float = 0.0
    baro_bias_walk_m_sqrt_s: float = 0.0
    seed: int = 42

    @classmethod
    def clean(cls) -> SensorNoiseConfig:
        """Return an ideal noise-free sensor configuration (Milestone 1-7 baseline)."""
        return cls()

    @classmethod
    def realistic(cls, seed: int = 42) -> SensorNoiseConfig:
        """Return RealSense + MEMS IMU + indoor barometer realism parameters."""
        return cls(
            depth_sigma_base_m=0.004,
            depth_sigma_quad_m=0.003,
            depth_dropout_prob=0.02,
            depth_edge_dropout_prob=0.12,
            imu_gyro_noise_rad_s=math.radians(0.6),
            imu_gyro_bias_init_rad_s=math.radians(1.8),
            imu_gyro_bias_walk_rad_s_sqrt_s=math.radians(0.15),
            imu_accel_noise_m_s2=0.18,
            imu_accel_bias_init_m_s2=0.04,
            baro_noise_m=0.025,
            baro_bias_init_m=0.06,
            baro_bias_walk_m_sqrt_s=0.008,
            seed=seed,
        )

    @classmethod
    def harsh(cls, seed: int = 42) -> SensorNoiseConfig:
        """Return aggressive sensor degradation parameters for stress testing."""
        return cls(
            depth_sigma_base_m=0.008,
            depth_sigma_quad_m=0.006,
            depth_dropout_prob=0.05,
            depth_edge_dropout_prob=0.25,
            imu_gyro_noise_rad_s=math.radians(1.2),
            imu_gyro_bias_init_rad_s=math.radians(3.5),
            imu_gyro_bias_walk_rad_s_sqrt_s=math.radians(0.30),
            imu_accel_noise_m_s2=0.35,
            imu_accel_bias_init_m_s2=0.08,
            baro_noise_m=0.05,
            baro_bias_init_m=0.12,
            baro_bias_walk_m_sqrt_s=0.015,
            seed=seed,
        )

    @classmethod
    def from_preset(cls, preset: str, seed: int = 42) -> SensorNoiseConfig:
        """Build a :class:`SensorNoiseConfig` from a named CLI preset."""
        name = str(preset).strip().lower()
        if name in ("none", "clean"):
            return cls.clean()
        if name == "realistic":
            return cls.realistic(seed=seed)
        if name == "harsh":
            return cls.harsh(seed=seed)
        raise ValueError(
            f"Unknown sensor noise preset {preset!r}; expected 'none', 'clean', "
            "'realistic', or 'harsh'."
        )


@dataclass(frozen=True)
class ImuBaroReading:
    """Simulated noisy IMU + barometer measurement for one vision tick."""

    gyro_z_rad_s: float
    delta_yaw_rad: float
    accel_body_m_s2: np.ndarray
    baro_z_m: float
    true_gyro_bias_rad_s: float
    true_baro_bias_m: float


class SensorNoiseModel:
    """Stateful seeded noise generator for RGB-D depth, IMU, and barometer."""

    def __init__(self, config: SensorNoiseConfig | None = None) -> None:
        self.config = config or SensorNoiseConfig.clean()
        self._rng = np.random.default_rng(self.config.seed)
        self._gyro_bias_z = float(self.config.imu_gyro_bias_init_rad_s)
        self._accel_bias = np.full(3, float(self.config.imu_accel_bias_init_m_s2), dtype=np.float64)
        self._baro_bias = float(self.config.baro_bias_init_m)

    @property
    def is_clean(self) -> bool:
        """Return True if all sensor noise, bias, and dropout parameters are zero."""
        c = self.config
        return all(
            v <= 0.0
            for v in (
                c.depth_sigma_base_m,
                c.depth_sigma_quad_m,
                c.depth_dropout_prob,
                c.depth_edge_dropout_prob,
                c.imu_gyro_noise_rad_s,
                abs(c.imu_gyro_bias_init_rad_s),
                c.imu_gyro_bias_walk_rad_s_sqrt_s,
                c.imu_accel_noise_m_s2,
                abs(c.imu_accel_bias_init_m_s2),
                c.baro_noise_m,
                abs(c.baro_bias_init_m),
                c.baro_bias_walk_m_sqrt_s,
            )
        )

    @property
    def _has_depth_corruption(self) -> bool:
        c = self.config
        return (
            c.depth_sigma_base_m > 0.0
            or c.depth_sigma_quad_m > 0.0
            or c.depth_dropout_prob > 0.0
            or c.depth_edge_dropout_prob > 0.0
        )

    def reset(self, seed: int | None = None) -> None:
        """Reset RNG state and re-initialize sensor biases."""
        self._rng = np.random.default_rng(self.config.seed if seed is None else int(seed))
        self._gyro_bias_z = float(self.config.imu_gyro_bias_init_rad_s)
        self._accel_bias = np.full(3, float(self.config.imu_accel_bias_init_m_s2), dtype=np.float64)
        self._baro_bias = float(self.config.baro_bias_init_m)

    def corrupt_depth(self, depth_m: np.ndarray) -> np.ndarray:
        """Apply range-quadratic Gaussian noise and random/edge NaN dropouts."""
        if not self._has_depth_corruption:
            return depth_m

        c = self.config
        out = np.asarray(depth_m, dtype=np.float32).copy()
        finite = np.isfinite(out)

        # Compute depth discontinuity edge mask BEFORE adding noise.
        edge_mask: np.ndarray | None = None
        if c.depth_edge_dropout_prob > 0.0:
            edge_mask = np.zeros(out.shape, dtype=bool)
            if out.shape[1] > 1:
                dx = np.abs(out[:, 1:] - out[:, :-1]) > 0.18
                edge_mask[:, 1:] |= dx
                edge_mask[:, :-1] |= dx
            if out.shape[0] > 1:
                dy = np.abs(out[1:, :] - out[:-1, :]) > 0.18
                edge_mask[1:, :] |= dy
                edge_mask[:-1, :] |= dy

        if c.depth_sigma_base_m > 0.0 or c.depth_sigma_quad_m > 0.0:
            d_safe = np.where(finite, out, np.float32(0.0))
            sigma = c.depth_sigma_base_m + c.depth_sigma_quad_m * (d_safe * d_safe)
            noise = self._rng.normal(0.0, 1.0, size=out.shape).astype(np.float32) * sigma.astype(
                np.float32
            )
            out = np.where(finite, np.maximum(np.float32(0.05), d_safe + noise), np.nan).astype(
                np.float32
            )

        if c.depth_dropout_prob > 0.0:
            drop = self._rng.random(out.shape) < float(c.depth_dropout_prob)
            out[drop] = np.nan

        if edge_mask is not None and c.depth_edge_dropout_prob > 0.0:
            edge_drop = edge_mask & (self._rng.random(out.shape) < float(c.depth_edge_dropout_prob))
            out[edge_drop] = np.nan

        return out

    def corrupt_frame(self, frame: CameraFrame) -> CameraFrame:
        """Return a :class:`CameraFrame` with corrupted depth (or original if clean)."""
        if not self._has_depth_corruption:
            return frame
        return replace(frame, depth_m=self.corrupt_depth(frame.depth_m))

    def sample_imu_baro(
        self,
        gt_vel_world: np.ndarray,
        gt_yaw: float,
        gt_z: float,
        dt: float,
        prev_gt_vel_world: np.ndarray | None = None,
        prev_gt_yaw: float | None = None,
        extra_gyro_drift_rad_s: float = 0.0,
    ) -> ImuBaroReading:
        """Synthesize noisy IMU gyro/accel and drifting barometer measurements."""
        c = self.config
        dt_s = max(1e-4, float(dt))
        sqrt_dt = math.sqrt(dt_s)

        if prev_gt_yaw is None:
            raw_dyaw = 0.0
            true_omega_z = 0.0
        else:
            raw_dyaw = wrap_angle(float(gt_yaw) - float(prev_gt_yaw))
            true_omega_z = raw_dyaw / dt_s

        vel_w = np.asarray(gt_vel_world, dtype=np.float64).reshape(3)
        if prev_gt_vel_world is None:
            true_accel_w = np.zeros(3, dtype=np.float64)
        else:
            prev_v = np.asarray(prev_gt_vel_world, dtype=np.float64).reshape(3)
            true_accel_w = (vel_w - prev_v) / dt_s

        # Rotate world linear acceleration into drone horizontal body frame via Rz(-yaw).
        cy = math.cos(float(gt_yaw))
        sy = math.sin(float(gt_yaw))
        accel_body = np.array(
            [
                cy * true_accel_w[0] + sy * true_accel_w[1],
                -sy * true_accel_w[0] + cy * true_accel_w[1],
                true_accel_w[2],
            ],
            dtype=np.float64,
        )

        # Advance random-walk biases.
        if c.imu_gyro_bias_walk_rad_s_sqrt_s > 0.0:
            self._gyro_bias_z += float(
                self._rng.normal(0.0, c.imu_gyro_bias_walk_rad_s_sqrt_s * sqrt_dt)
            )
        if c.baro_bias_walk_m_sqrt_s > 0.0:
            self._baro_bias += float(self._rng.normal(0.0, c.baro_bias_walk_m_sqrt_s * sqrt_dt))

        gyro_noise = (
            float(self._rng.normal(0.0, c.imu_gyro_noise_rad_s))
            if c.imu_gyro_noise_rad_s > 0.0
            else 0.0
        )
        accel_noise = (
            self._rng.normal(0.0, c.imu_accel_noise_m_s2, size=3)
            if c.imu_accel_noise_m_s2 > 0.0
            else np.zeros(3, dtype=np.float64)
        )
        baro_noise = (
            float(self._rng.normal(0.0, c.baro_noise_m)) if c.baro_noise_m > 0.0 else 0.0
        )

        total_gyro_bias = self._gyro_bias_z + float(extra_gyro_drift_rad_s)
        gyro_z = true_omega_z + total_gyro_bias + gyro_noise
        delta_yaw = (
            0.0 if prev_gt_yaw is None else raw_dyaw + (total_gyro_bias + gyro_noise) * dt_s
        )
        meas_accel = accel_body + self._accel_bias + accel_noise
        meas_baro_z = float(gt_z) + self._baro_bias + baro_noise

        return ImuBaroReading(
            gyro_z_rad_s=float(gyro_z),
            delta_yaw_rad=float(delta_yaw),
            accel_body_m_s2=meas_accel.astype(np.float64),
            baro_z_m=float(meas_baro_z),
            true_gyro_bias_rad_s=float(total_gyro_bias),
            true_baro_bias_m=float(self._baro_bias),
        )
