"""Onboard pinhole RGB-D POV camera attached to a simulated drone body."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pybullet as p


@dataclass(frozen=True)
class CameraConfig:
    """Configuration for the simulated onboard pinhole camera."""

    width: int = 160
    height: int = 120
    fov_deg: float = 70.0
    near_m: float = 0.05
    far_m: float = 10.0
    offset_body: tuple[float, float, float] = (0.06, 0.0, 0.02)
    pitch_deg: float = 0.0
    stabilize_horizon: bool = False


@dataclass(frozen=True)
class CameraFrame:
    """Single synchronized RGB-D frame and camera geometry."""

    rgb: np.ndarray          # (H, W, 3) uint8
    depth_m: np.ndarray      # (H, W) float32 metric distance in meters
    timestamp_sec: float
    camera_pos: np.ndarray   # (3,) world XYZ position
    camera_quat: np.ndarray  # (4,) drone world XYZW quaternion
    intrinsics: np.ndarray   # (3, 3) pinhole camera matrix K


class DronePOVCamera:
    """Virtual RGB-D camera rigidly mounted on the drone frame.

    Uses ``BaseAviary``'s underlying PyBullet client directly so resolution and
    capture frequency are not locked to ``gym-pybullet-drones``' hardcoded
    ``64x48`` / ``24 Hz`` defaults.
    """

    def __init__(self, config: CameraConfig | None = None) -> None:
        self.config = config or CameraConfig()
        self._projection = p.computeProjectionMatrixFOV(
            fov=self.config.fov_deg,
            aspect=self.config.width / self.config.height,
            nearVal=self.config.near_m,
            farVal=self.config.far_m,
        )
        self._intrinsics = self._compute_intrinsics()
        self._offset_body = np.array(self.config.offset_body, dtype=np.float64)

        pitch_rad = float(np.deg2rad(self.config.pitch_deg))
        self._cam_fwd_body = np.array(
            [np.cos(pitch_rad), 0.0, np.sin(pitch_rad)],
            dtype=np.float64,
        )
        self._cam_up_body = np.array(
            [-np.sin(pitch_rad), 0.0, np.cos(pitch_rad)],
            dtype=np.float64,
        )

    def _compute_intrinsics(self) -> np.ndarray:
        """Compute the 3x3 pinhole intrinsics matrix ``K`` from vertical FOV."""
        fov_rad = float(np.deg2rad(self.config.fov_deg))
        fy = (self.config.height / 2.0) / float(np.tan(fov_rad / 2.0))
        fx = fy
        cx = self.config.width / 2.0
        cy = self.config.height / 2.0
        return np.array(
            [
                [fx, 0.0, cx],
                [0.0, fy, cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def intrinsics_matrix(self) -> np.ndarray:
        """Return a copy of the 3x3 pinhole intrinsics matrix ``K``."""
        return self._intrinsics.copy()

    def set_stabilize_horizon(self, enabled: bool) -> None:
        """Toggle 2-axis horizon stabilization (yaw-only gimbal) on or off."""
        self.config = replace(self.config, stabilize_horizon=bool(enabled))

    def capture(
        self,
        physics_client_id: int,
        drone_pos: np.ndarray,
        drone_quat: np.ndarray,
        timestamp_sec: float = 0.0,
        use_hardware_opengl: bool = False,
    ) -> CameraFrame:
        """Render an RGB image and metric depth map from the drone's POV."""
        pos = np.asarray(drone_pos, dtype=np.float64)
        quat = np.asarray(drone_quat, dtype=np.float64)

        if self.config.stabilize_horizon:
            _, _, yaw = p.getEulerFromQuaternion(quat)
            effective_quat = np.array(
                p.getQuaternionFromEuler([0.0, 0.0, yaw]),
                dtype=np.float64,
            )
        else:
            effective_quat = quat

        rot_drone = np.array(
            p.getMatrixFromQuaternion(effective_quat),
            dtype=np.float64,
        ).reshape(3, 3)
        eye_world = pos + rot_drone @ self._offset_body
        fwd_world = rot_drone @ self._cam_fwd_body
        up_world = rot_drone @ self._cam_up_body
        target_world = eye_world + fwd_world

        view_matrix = p.computeViewMatrix(
            cameraEyePosition=eye_world.tolist(),
            cameraTargetPosition=target_world.tolist(),
            cameraUpVector=up_world.tolist(),
            physicsClientId=physics_client_id,
        )
        renderer = (
            p.ER_BULLET_HARDWARE_OPENGL if use_hardware_opengl else p.ER_TINY_RENDERER
        )
        w, h, rgba, dep, _ = p.getCameraImage(
            width=self.config.width,
            height=self.config.height,
            viewMatrix=view_matrix,
            projectionMatrix=self._projection,
            renderer=renderer,
            flags=p.ER_NO_SEGMENTATION_MASK,
            physicsClientId=physics_client_id,
        )

        rgb = np.asarray(rgba, dtype=np.uint8).reshape(h, w, 4)[..., :3].copy()
        dep_buf = np.clip(
            np.asarray(dep, dtype=np.float32).reshape(h, w),
            0.0,
            1.0 - 1e-6,
        )
        near = self.config.near_m
        far = self.config.far_m
        depth_m = ((far * near) / (far - (far - near) * dep_buf)).astype(np.float32)

        return CameraFrame(
            rgb=rgb,
            depth_m=depth_m,
            timestamp_sec=float(timestamp_sec),
            camera_pos=eye_world.copy(),
            camera_quat=effective_quat.copy(),
            intrinsics=self._intrinsics.copy(),
        )
