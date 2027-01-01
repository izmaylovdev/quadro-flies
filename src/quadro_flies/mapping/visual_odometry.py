"""Keyframe-anchored classical RGB-D Visual Odometry (zero ML).

Tracks Shi-Tomasi corners with forward-backward Lucas-Kanade optical flow
against a recent reference keyframe, solves ``cv2.solvePnPRansac`` (+ LM
refinement) for metric 6-DoF relative motion, compensates for the camera lever
arm on the drone body, and fuses yaw with IMU gyro Δyaw and altitude with
barometer z.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from quadro_flies.mapping.pose_graph import wrap_angle


def _body_to_camera_rotation(pitch_deg: float = 0.0) -> np.ndarray:
    """Return ``R_bc`` mapping OpenCV camera vectors into drone body frame."""
    pitch_rad = float(np.deg2rad(pitch_deg))
    right_b = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    down_b = np.array([math.sin(pitch_rad), 0.0, -math.cos(pitch_rad)], dtype=np.float64)
    fwd_b = np.array([math.cos(pitch_rad), 0.0, math.sin(pitch_rad)], dtype=np.float64)
    return np.column_stack([right_b, down_b, fwd_b])


def _euler_to_rot_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Compute world-to-body-transpose rotation matrix ``R_wb = Rz(yaw) Ry(pitch) Rx(roll)``."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _euler_to_quat_xyzw(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert ZYX Euler angles (radians) to PyBullet scalar-last ``(qx, qy, qz, qw)``."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm > 0.0:
        q /= norm
    return q


def _sample_clean_depths(
    depth_m: np.ndarray,
    pts_uv: np.ndarray,
    min_depth_m: float,
    max_depth_m: float,
    max_jump_m: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample median depth in a 3x3 patch and reject discontinuity/edge pixels."""
    h, w = depth_m.shape[:2]
    pts = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 2)
    n = pts.shape[0]
    depths = np.zeros(n, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    for i in range(n):
        u = int(round(pts[i, 0]))
        v = int(round(pts[i, 1]))
        if u < 0 or u >= w or v < 0 or v >= h:
            continue
        x0 = max(0, u - 1)
        x1 = min(w, u + 2)
        y0 = max(0, v - 1)
        y1 = min(h, v + 2)
        patch = depth_m[y0:y1, x0:x1]
        finite = patch[np.isfinite(patch)]
        if finite.size < 5:
            continue
        p_min = float(np.min(finite))
        p_max = float(np.max(finite))
        if (p_max - p_min) > max_jump_m:
            continue
        med = float(np.median(finite))
        if min_depth_m <= med <= max_depth_m:
            depths[i] = med
            valid[i] = True
    return depths, valid


def _zero_indexed_intrinsics(intrinsics: np.ndarray) -> np.ndarray:
    """Return a copy of ``K`` shifted by ``-0.5`` px for 0-indexed OpenCV pixels.

    PyBullet places pixel ``(u, v)``'s optical ray at ``(u + 0.5, v + 0.5)``,
    whereas OpenCV's ``goodFeaturesToTrack`` / ``calcOpticalFlowPyrLK`` /
    ``solvePnPRansac`` operate in 0-indexed coordinates.
    """
    k0 = np.asarray(intrinsics, dtype=np.float64).copy()
    k0[0, 2] -= 0.5
    k0[1, 2] -= 0.5
    return k0


def backproject_pixels_cam(
    pts_uv: np.ndarray,
    depths: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray:
    """Back-project OpenCV pixel coordinates ``(u, v)`` and depths to 3D camera points."""
    pts = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 2)
    d = np.asarray(depths, dtype=np.float64).reshape(-1)
    k = np.asarray(intrinsics, dtype=np.float64)
    fx = float(k[0, 0])
    fy = float(k[1, 1])
    cx = float(k[0, 2])
    cy = float(k[1, 2])
    x_c = (pts[:, 0] - cx) * d / fx
    y_c = (pts[:, 1] - cy) * d / fy
    z_c = d
    return np.column_stack([x_c, y_c, z_c])


@dataclass(frozen=True)
class VOConfig:
    """Tuning parameters for keyframe-anchored RGB-D Visual Odometry."""

    max_corners: int = 220
    quality_level: float = 0.01
    min_corner_dist_px: int = 7
    lk_win_size: tuple[int, int] = (21, 21)
    lk_max_level: int = 3
    fb_max_error_px: float = 1.2
    min_depth_m: float = 0.20
    max_depth_m: float = 4.5
    max_depth_jump_m: float = 0.25
    pnp_reproj_error_px: float = 2.5
    min_pnp_inliers: int = 12
    min_inlier_ratio: float = 0.28
    max_step_translation_m: float = 0.30
    rgbd_inlier_dist_m: float = 0.05
    pnp_max_yaw_diff_deg: float = 8.0
    ref_min_tracks: int = 45
    ref_max_translation_m: float = 0.25
    ref_max_rotation_deg: float = 18.0
    imu_yaw_weight: float = 0.50
    baro_z_weight: float = 0.85
    camera_offset_body: tuple[float, float, float] = (0.06, 0.0, 0.02)


@dataclass(frozen=True)
class VOEstimate:
    """Pose estimate and diagnostics produced by one VO update step."""

    drone_pos: np.ndarray     # (3,) estimated world XYZ
    drone_yaw: float          # estimated world yaw (radians)
    camera_pos: np.ndarray    # (3,) estimated camera optical center in world
    camera_quat: np.ndarray   # (4,) estimated camera XYZW quaternion
    num_tracked: int
    num_inliers: int
    used_fallback: bool
    promoted_ref_kf: bool
    yaw_from_vision: bool = False
    visual_yaw: float | None = None


class RGBDVisualOdometry:
    """Classical keyframe-anchored RGB-D VO fused with IMU yaw and altitude."""

    def __init__(self, config: VOConfig | None = None) -> None:
        self.config = config or VOConfig()
        self._drone_pos = np.zeros(3, dtype=np.float64)
        self._drone_yaw = 0.0
        self._vel_xy = np.zeros(2, dtype=np.float64)
        self._initialized = False

        # Active reference keyframe state.
        self._ref_drone_pos = np.zeros(3, dtype=np.float64)
        self._ref_drone_yaw = 0.0
        self._ref_cam_pos = np.zeros(3, dtype=np.float64)
        self._ref_r_wc = np.eye(3, dtype=np.float64)
        self._ref_pts3d = np.zeros((0, 3), dtype=np.float64)
        self._ref_pts2d = np.zeros((0, 2), dtype=np.float32)
        self._ref_gray: np.ndarray | None = None
        self._prev_pts = np.zeros((0, 2), dtype=np.float32)
        self._prev_gray: np.ndarray | None = None

    def reset(self, initial_pos: np.ndarray, initial_yaw: float = 0.0) -> None:
        """Reset VO state at the known takeoff origin."""
        self._drone_pos = np.asarray(initial_pos, dtype=np.float64).reshape(3).copy()
        self._drone_yaw = wrap_angle(float(initial_yaw))
        self._vel_xy = np.zeros(2, dtype=np.float64)
        self._initialized = False
        self._ref_drone_pos = self._drone_pos.copy()
        self._ref_drone_yaw = self._drone_yaw
        self._ref_cam_pos = np.zeros(3, dtype=np.float64)
        self._ref_r_wc = np.eye(3, dtype=np.float64)
        self._ref_pts3d = np.zeros((0, 3), dtype=np.float64)
        self._ref_pts2d = np.zeros((0, 2), dtype=np.float32)
        self._ref_gray = None
        self._prev_pts = np.zeros((0, 2), dtype=np.float32)
        self._prev_gray = None

    def _transform_point_xy_by_se2_delta(
        self,
        pt_xy: np.ndarray,
        old_xy: np.ndarray,
        old_yaw: float,
        new_xy: np.ndarray,
        new_yaw: float,
    ) -> np.ndarray:
        dyaw = wrap_angle(new_yaw - old_yaw)
        c, s = math.cos(dyaw), math.sin(dyaw)
        r_delta = np.array([[c, -s], [s, c]], dtype=np.float64)
        return r_delta @ (pt_xy - old_xy) + new_xy

    def apply_pose_correction(
        self,
        corrected_x: float,
        corrected_y: float,
        corrected_yaw: float,
    ) -> None:
        """Shift current and reference VO poses by a pose-graph loop-closure update."""
        old_xy = self._drone_pos[:2].copy()
        old_yaw = self._drone_yaw
        new_xy = np.array([float(corrected_x), float(corrected_y)], dtype=np.float64)
        new_yaw = wrap_angle(float(corrected_yaw))
        dyaw = wrap_angle(new_yaw - old_yaw)
        c, s = math.cos(dyaw), math.sin(dyaw)
        r_delta3 = np.array(
            [
                [c, -s, 0.0],
                [s, c, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        self._drone_pos[:2] = new_xy
        self._drone_yaw = new_yaw
        self._vel_xy = r_delta3[:2, :2] @ self._vel_xy

        # Shift active reference keyframe by the same world SE(2) rigid transform.
        self._ref_drone_pos[:2] = self._transform_point_xy_by_se2_delta(
            self._ref_drone_pos[:2], old_xy, old_yaw, new_xy, new_yaw
        )
        self._ref_drone_yaw = wrap_angle(self._ref_drone_yaw + dyaw)
        self._ref_cam_pos[:2] = self._transform_point_xy_by_se2_delta(
            self._ref_cam_pos[:2], old_xy, old_yaw, new_xy, new_yaw
        )
        self._ref_r_wc = r_delta3 @ self._ref_r_wc

    def _seed_reference_keyframe(
        self,
        gray: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: np.ndarray,
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
    ) -> None:
        cfg = self.config
        corners = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=cfg.max_corners,
            qualityLevel=cfg.quality_level,
            minDistance=cfg.min_corner_dist_px,
            blockSize=7,
        )
        if corners is None or len(corners) == 0:
            self._ref_pts3d = np.zeros((0, 3), dtype=np.float64)
            self._ref_pts2d = np.zeros((0, 2), dtype=np.float32)
            self._prev_pts = np.zeros((0, 2), dtype=np.float32)
        else:
            pts_uv = corners.reshape(-1, 2).astype(np.float32)
            depths, valid = _sample_clean_depths(
                depth_m=depth_m,
                pts_uv=pts_uv,
                min_depth_m=cfg.min_depth_m,
                max_depth_m=cfg.max_depth_m,
                max_jump_m=cfg.max_depth_jump_m,
            )
            pts_uv_valid = pts_uv[valid]
            depths_valid = depths[valid]
            if len(pts_uv_valid) > 0:
                self._ref_pts3d = backproject_pixels_cam(pts_uv_valid, depths_valid, intrinsics)
                self._ref_pts2d = pts_uv_valid.copy()
                self._prev_pts = pts_uv_valid.copy()
            else:
                self._ref_pts3d = np.zeros((0, 3), dtype=np.float64)
                self._ref_pts2d = np.zeros((0, 2), dtype=np.float32)
                self._prev_pts = np.zeros((0, 2), dtype=np.float32)

        self._ref_drone_pos = self._drone_pos.copy()
        self._ref_drone_yaw = self._drone_yaw
        self._ref_cam_pos = cam_pos.copy()
        self._ref_r_wc = r_wc.copy()
        self._ref_gray = gray
        self._prev_gray = gray

    def update(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: np.ndarray,
        imu_delta_yaw: float,
        baro_z: float,
        pitch_deg: float = 0.0,
        roll_rad: float = 0.0,
        pitch_rad: float = 0.0,
    ) -> VOEstimate:
        """Estimate the drone pose from the next onboard RGB-D + IMU/baro tick."""
        cfg = self.config
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        offset_b = np.array(cfg.camera_offset_body, dtype=np.float64)
        r_bc = _body_to_camera_rotation(pitch_deg=pitch_deg)
        k0 = _zero_indexed_intrinsics(intrinsics)

        if not self._initialized or self._ref_gray is None or self._prev_gray is None:
            self._drone_pos[2] = float(baro_z)
            r_wb = _euler_to_rot_matrix(roll_rad, pitch_rad, self._drone_yaw)
            cam_pos = self._drone_pos + r_wb @ offset_b
            cam_quat = _euler_to_quat_xyzw(roll_rad, pitch_rad, self._drone_yaw)
            self._seed_reference_keyframe(gray, depth_m, k0, r_wb @ r_bc, cam_pos)
            self._initialized = True
            return VOEstimate(
                drone_pos=self._drone_pos.copy(),
                drone_yaw=self._drone_yaw,
                camera_pos=cam_pos,
                camera_quat=cam_quat,
                num_tracked=int(len(self._prev_pts)),
                num_inliers=int(len(self._prev_pts)),
                used_fallback=False,
                promoted_ref_kf=True,
            )

        h, w = gray.shape[:2]
        lk_params = {
            "winSize": cfg.lk_win_size,
            "maxLevel": cfg.lk_max_level,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        }

        surviving_ref3d = np.zeros((0, 3), dtype=np.float64)
        surviving_ref2d = np.zeros((0, 2), dtype=np.float32)
        surviving_curr_pts = np.zeros((0, 2), dtype=np.float32)

        if len(self._ref_pts2d) > 0:
            # Track directly from ref_gray -> gray (warm-started by _prev_pts)
            # to eliminate cumulative sub-pixel quantization drift on low-res renders.
            p_ref = self._ref_pts2d.reshape(-1, 1, 2).astype(np.float32)
            p_init = self._prev_pts.reshape(-1, 1, 2).astype(np.float32).copy()
            p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
                self._ref_gray,
                gray,
                p_ref,
                p_init,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                **lk_params,
            )
            if p1 is not None and st_fwd is not None:
                p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
                    gray,
                    self._ref_gray,
                    p1,
                    p_ref.copy(),
                    flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                    **lk_params,
                )
                if p0_back is not None and st_bwd is not None:
                    p_ref_xy = p_ref.reshape(-1, 2)
                    p1_xy = p1.reshape(-1, 2)
                    p0b_xy = p0_back.reshape(-1, 2)
                    fb_err = np.linalg.norm(p_ref_xy - p0b_xy, axis=1)
                    in_bounds = (
                        (p1_xy[:, 0] >= 1.0)
                        & (p1_xy[:, 0] < w - 1.0)
                        & (p1_xy[:, 1] >= 1.0)
                        & (p1_xy[:, 1] < h - 1.0)
                    )
                    keep = (
                        (st_fwd.reshape(-1) == 1)
                        & (st_bwd.reshape(-1) == 1)
                        & in_bounds
                        & (fb_err <= cfg.fb_max_error_px)
                    )
                    surviving_ref3d = self._ref_pts3d[keep]
                    surviving_ref2d = self._ref_pts2d[keep]
                    surviving_curr_pts = p1_xy[keep].astype(np.float32)

        num_tracked = int(len(surviving_curr_pts))
        num_inliers = 0
        used_fallback = False
        yaw_from_vision = False
        visual_yaw: float | None = None

        yaw_imu = wrap_angle(self._drone_yaw + float(imu_delta_yaw))
        r_wb_imu = _euler_to_rot_matrix(roll_rad, pitch_rad, yaw_imu)
        r_wc_imu = r_wb_imu @ r_bc
        r_cr_imu = r_wc_imu.T @ self._ref_r_wc

        accepted = False
        # Primary: direct 3D-to-3D RGB-D translation consensus using IMU rotation.
        if num_tracked >= max(6, cfg.min_pnp_inliers):
            d_curr, v_curr = _sample_clean_depths(
                depth_m=depth_m,
                pts_uv=surviving_curr_pts,
                min_depth_m=cfg.min_depth_m,
                max_depth_m=cfg.max_depth_m,
                max_jump_m=cfg.max_depth_jump_m,
            )
            if int(np.sum(v_curr)) >= cfg.min_pnp_inliers:
                p_curr3d = backproject_pixels_cam(
                    surviving_curr_pts[v_curr],
                    d_curr[v_curr],
                    k0,
                )
                p_ref3d_rot = surviving_ref3d[v_curr] @ r_cr_imu.T
                t_votes = p_curr3d - p_ref3d_rot
                t_med = np.median(t_votes, axis=0)
                residuals = np.linalg.norm(t_votes - t_med, axis=1)
                inl_mask = residuals < cfg.rgbd_inlier_dist_m
                cand_inliers = int(np.sum(inl_mask))
                if cand_inliers >= cfg.min_pnp_inliers:
                    t_cr = np.mean(t_votes[inl_mask], axis=0)
                    c_w_curr = self._ref_cam_pos - r_wc_imu @ t_cr
                    drone_pos_est = c_w_curr - r_wb_imu @ offset_b
                    step_xy = drone_pos_est[:2] - self._drone_pos[:2]
                    if (
                        np.all(np.isfinite(drone_pos_est))
                        and float(np.linalg.norm(step_xy)) <= cfg.max_step_translation_m
                    ):
                        est_z = (
                            (1.0 - cfg.baro_z_weight) * float(drone_pos_est[2])
                            + cfg.baro_z_weight * float(baro_z)
                        )
                        self._vel_xy = 0.5 * step_xy + 0.5 * self._vel_xy
                        self._drone_pos = np.array(
                            [float(drone_pos_est[0]), float(drone_pos_est[1]), est_z],
                            dtype=np.float64,
                        )
                        self._drone_yaw = yaw_imu
                        num_inliers = cand_inliers
                        accepted = True
                        # 2D horizontal Kabsch visual yaw from RGB-D inliers (IMU-independent)
                        # for online EKF gyro-bias observability between loop closures.
                        p_ref_b = surviving_ref3d[v_curr][inl_mask] @ r_bc.T
                        p_cur_b = p_curr3d[inl_mask] @ r_bc.T
                        a_xy = p_ref_b[:, :2] - np.mean(p_ref_b[:, :2], axis=0)
                        b_xy = p_cur_b[:, :2] - np.mean(p_cur_b[:, :2], axis=0)
                        numer = float(np.sum(a_xy[:, 1] * b_xy[:, 0] - a_xy[:, 0] * b_xy[:, 1]))
                        denom = float(np.sum(a_xy[:, 0] * b_xy[:, 0] + a_xy[:, 1] * b_xy[:, 1]))
                        if (numer * numer + denom * denom) > 1e-4:
                            vis_yaw_cand = wrap_angle(
                                self._ref_drone_yaw + math.atan2(numer, denom)
                            )
                            if abs(wrap_angle(vis_yaw_cand - yaw_imu)) <= math.radians(12.0):
                                visual_yaw = vis_yaw_cand

        # Secondary fallback: 2D-to-3D PnP-RANSAC (gated against IMU yaw).
        if not accepted and num_tracked >= max(6, cfg.min_pnp_inliers):
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                objectPoints=surviving_ref3d.astype(np.float64),
                imagePoints=surviving_curr_pts.astype(np.float64),
                cameraMatrix=k0,
                distCoeffs=None,
                iterationsCount=120,
                reprojectionError=cfg.pnp_reproj_error_px,
                confidence=0.99,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if ok and inliers is not None and len(inliers) >= cfg.min_pnp_inliers:
                inl_idx = inliers.reshape(-1)
                num_inliers = int(len(inl_idx))
                inlier_ratio = num_inliers / float(max(1, num_tracked))
                if inlier_ratio >= cfg.min_inlier_ratio:
                    if hasattr(cv2, "solvePnPRefineLM") and num_inliers >= 6:
                        try:
                            rvec, tvec = cv2.solvePnPRefineLM(
                                objectPoints=surviving_ref3d[inl_idx].astype(np.float64),
                                imagePoints=surviving_curr_pts[inl_idx].astype(np.float64),
                                cameraMatrix=k0,
                                distCoeffs=None,
                                rvec=rvec,
                                tvec=tvec,
                            )
                        except cv2.error:
                            pass

                    r_cr, _ = cv2.Rodrigues(rvec)
                    t_cr = np.asarray(tvec, dtype=np.float64).reshape(3)
                    r_wc_curr = self._ref_r_wc @ r_cr.T
                    c_w_curr = self._ref_cam_pos - r_wc_curr @ t_cr
                    r_wb_curr = r_wc_curr @ r_bc.T
                    drone_pos_pnp = c_w_curr - r_wb_curr @ offset_b
                    yaw_pnp = math.atan2(float(r_wb_curr[1, 0]), float(r_wb_curr[0, 0]))
                    yaw_diff_deg = math.degrees(abs(wrap_angle(yaw_imu - yaw_pnp)))

                    step_xy = drone_pos_pnp[:2] - self._drone_pos[:2]
                    if (
                        np.all(np.isfinite(drone_pos_pnp))
                        and math.isfinite(yaw_pnp)
                        and yaw_diff_deg <= cfg.pnp_max_yaw_diff_deg
                        and float(np.linalg.norm(step_xy)) <= cfg.max_step_translation_m
                    ):
                        est_yaw = wrap_angle(
                            yaw_pnp + cfg.imu_yaw_weight * wrap_angle(yaw_imu - yaw_pnp)
                        )
                        est_z = (
                            (1.0 - cfg.baro_z_weight) * float(drone_pos_pnp[2])
                            + cfg.baro_z_weight * float(baro_z)
                        )
                        self._vel_xy = 0.5 * step_xy + 0.5 * self._vel_xy
                        self._drone_pos = np.array(
                            [float(drone_pos_pnp[0]), float(drone_pos_pnp[1]), est_z],
                            dtype=np.float64,
                        )
                        self._drone_yaw = est_yaw
                        accepted = True
                        yaw_from_vision = True
                        visual_yaw = yaw_pnp

        if not accepted:
            used_fallback = True
            self._drone_yaw = yaw_imu
            self._vel_xy *= 0.6
            self._drone_pos[:2] += self._vel_xy
            self._drone_pos[2] = float(baro_z)

        r_wb = _euler_to_rot_matrix(roll_rad, pitch_rad, self._drone_yaw)
        cam_pos = self._drone_pos + r_wb @ offset_b
        cam_quat = _euler_to_quat_xyzw(roll_rad, pitch_rad, self._drone_yaw)
        r_wc = r_wb @ r_bc

        dist_from_ref = math.hypot(
            float(self._drone_pos[0] - self._ref_drone_pos[0]),
            float(self._drone_pos[1] - self._ref_drone_pos[1]),
        )
        rot_from_ref_deg = math.degrees(abs(wrap_angle(self._drone_yaw - self._ref_drone_yaw)))
        should_promote = (
            used_fallback
            or num_tracked < cfg.ref_min_tracks
            or dist_from_ref >= cfg.ref_max_translation_m
            or rot_from_ref_deg >= cfg.ref_max_rotation_deg
        )

        if should_promote:
            self._seed_reference_keyframe(gray, depth_m, k0, r_wc, cam_pos)
        else:
            self._ref_pts3d = surviving_ref3d
            self._ref_pts2d = surviving_ref2d
            self._prev_pts = surviving_curr_pts
            self._prev_gray = gray

        return VOEstimate(
            drone_pos=self._drone_pos.copy(),
            drone_yaw=self._drone_yaw,
            camera_pos=cam_pos,
            camera_quat=cam_quat,
            num_tracked=num_tracked,
            num_inliers=num_inliers,
            used_fallback=used_fallback,
            promoted_ref_kf=should_promote,
            yaw_from_vision=yaw_from_vision,
            visual_yaw=visual_yaw,
        )
