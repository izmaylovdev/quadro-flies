"""Integrated classical RGB-D Visual SLAM frontend & loop-closure backend.

Combines:
- :class:`RGBDVisualOdometry` (keyframe-anchored KLT + PnP-RANSAC + IMU yaw/baro z)
- Keyframe selection storing ORB descriptors, clean 3D points, and compact 2D scans
- Geometric loop-closure detection (ORB Hamming matching + Lowe ratio + PnP-RANSAC)
- :class:`PoseGraph2D` Gauss-Newton optimization with Huber IRLS protection
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from quadro_flies.mapping.occupancy_grid import (
    OccupancyGridConfig,
    extract_elevation_points,
    extract_horizontal_scan,
)
from quadro_flies.mapping.pose_graph import (
    Pose2D,
    PoseGraph2D,
    se2_between,
    wrap_angle,
)
from quadro_flies.mapping.visual_odometry import (
    RGBDVisualOdometry,
    VOConfig,
    VOEstimate,
    _body_to_camera_rotation,
    _euler_to_quat_xyzw,
    _euler_to_rot_matrix,
    _sample_clean_depths,
    _zero_indexed_intrinsics,
    backproject_pixels_cam,
)
from quadro_flies.mapping.voxel_grid import VoxelGridConfig, extract_3d_scan


@dataclass(frozen=True)
class SlamConfig:
    """Configuration for keyframe management, loop closure, and pose-graph SLAM."""

    enable_loop_closure: bool = True
    kf_min_translation_m: float = 0.25
    kf_min_rotation_deg: float = 20.0
    max_keyframes: int = 250
    orb_nfeatures: int = 500
    lowe_ratio: float = 0.75
    loop_min_kf_gap: int = 8
    loop_search_radius_m: float = 2.4
    loop_min_matches: int = 20
    loop_min_inliers: int = 22
    loop_min_inlier_ratio: float = 0.25
    loop_max_rel_dist_m: float = 2.0
    loop_max_tilt_deg: float = 12.0
    loop_max_dz_m: float = 0.35
    loop_cooldown_kfs: int = 2
    vo_config: VOConfig = field(default_factory=VOConfig)
    grid_config: OccupancyGridConfig = field(default_factory=OccupancyGridConfig)
    capture_3d_scan: bool = False
    voxel_config: VoxelGridConfig | None = None


@dataclass
class SlamKeyframe:
    """Keyframe storing ORB features for loop closure and a compact 2D scan for map rebuild."""

    kf_id: int
    timestamp_sec: float
    pose: Pose2D
    odom_pose: Pose2D
    z_m: float
    orb_kp_xy: np.ndarray
    orb_desc: np.ndarray | None
    orb_pts3d_cam: np.ndarray
    orb_valid_3d: np.ndarray
    scan_body_xy: np.ndarray
    scan_is_hit: np.ndarray
    elev_body_xyz: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.float32)
    )
    scan_3d_body_xyz: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.float32)
    )
    scan_3d_is_hit: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=bool))
    scan_3d_rgb: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.uint8))


@dataclass(frozen=True)
class LoopClosureEvent:
    """Verified geometric loop closure between an earlier keyframe and a new one."""

    from_kf_id: int
    to_kf_id: int
    num_inliers: int
    rel_pose: Pose2D


@dataclass(frozen=True)
class SlamStepResult:
    """Output of a single :meth:`VisualSlamSystem.step` update."""

    drone_pos: np.ndarray
    drone_yaw: float
    camera_pos: np.ndarray
    camera_quat: np.ndarray
    vo_estimate: VOEstimate
    added_keyframe: bool
    loop_closed: bool
    loop_event: LoopClosureEvent | None


class VisualSlamSystem:
    """Zero-ML GPS-denied RGB-D Visual SLAM with ORB+PnP loop closure."""

    def __init__(self, config: SlamConfig | None = None) -> None:
        self.config = config or SlamConfig()
        self.vo = RGBDVisualOdometry(config=self.config.vo_config)
        self.pose_graph = PoseGraph2D()
        self.keyframes: list[SlamKeyframe] = []
        self.loop_events: list[LoopClosureEvent] = []
        self._orb = cv2.ORB_create(nfeatures=self.config.orb_nfeatures)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._last_loop_kf_id = -999

    def reset(self, initial_pos: np.ndarray, initial_yaw: float = 0.0) -> None:
        """Reset VO, pose graph, keyframes, and loop-closure history."""
        self.vo.reset(initial_pos=initial_pos, initial_yaw=initial_yaw)
        self.pose_graph.reset()
        self.keyframes.clear()
        self.loop_events.clear()
        self._last_loop_kf_id = -999

    def _should_add_keyframe(self, cur_pose: Pose2D, cur_z: float | None = None) -> bool:
        if len(self.keyframes) >= self.config.max_keyframes:
            return False
        if not self.keyframes:
            return True
        prev = self.keyframes[-1]
        dist = math.hypot(cur_pose.x - prev.pose.x, cur_pose.y - prev.pose.y)
        if dist >= self.config.kf_min_translation_m:
            return True
        if cur_z is not None and abs(float(cur_z) - prev.z_m) >= self.config.kf_min_translation_m:
            return True
        rot_deg = math.degrees(abs(wrap_angle(cur_pose.yaw - prev.pose.yaw)))
        return rot_deg >= self.config.kf_min_rotation_deg

    def _extract_orb_features(
        self,
        gray: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
        kps, desc = self._orb.detectAndCompute(gray, None)
        if not kps or desc is None:
            return (
                np.zeros((0, 2), dtype=np.float32),
                None,
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0,), dtype=bool),
            )
        kp_xy = np.array([kp.pt for kp in kps], dtype=np.float32)
        vo_cfg = self.config.vo_config
        depths, valid = _sample_clean_depths(
            depth_m=depth_m,
            pts_uv=kp_xy,
            min_depth_m=vo_cfg.min_depth_m,
            max_depth_m=vo_cfg.max_depth_m,
            max_jump_m=vo_cfg.max_depth_jump_m,
        )
        pts3d = np.zeros((len(kp_xy), 3), dtype=np.float64)
        if np.any(valid):
            k0 = _zero_indexed_intrinsics(intrinsics)
            pts3d[valid] = backproject_pixels_cam(kp_xy[valid], depths[valid], k0)
        return kp_xy, desc, pts3d, valid

    def _detect_loop_closure(
        self,
        new_kf: SlamKeyframe,
        intrinsics: np.ndarray,
        pitch_deg: float = 0.0,
    ) -> LoopClosureEvent | None:
        cfg = self.config
        if new_kf.orb_desc is None or len(new_kf.orb_desc) < cfg.loop_min_matches:
            return None

        max_cand_id = new_kf.kf_id - cfg.loop_min_kf_gap
        if max_cand_id < 0:
            return None

        r_bc = _body_to_camera_rotation(pitch_deg=pitch_deg)
        offset_b = np.array(cfg.vo_config.camera_offset_body, dtype=np.float64)
        k = _zero_indexed_intrinsics(intrinsics)

        best_event: LoopClosureEvent | None = None
        for cand_id in range(0, max_cand_id + 1):
            cand = self.keyframes[cand_id]
            dist = math.hypot(new_kf.pose.x - cand.pose.x, new_kf.pose.y - cand.pose.y)
            if dist > cfg.loop_search_radius_m:
                continue
            if cand.orb_desc is None or len(cand.orb_desc) < cfg.loop_min_matches:
                continue

            raw_matches = self._bf.knnMatch(cand.orb_desc, new_kf.orb_desc, k=2)
            pts3d_list: list[np.ndarray] = []
            pts2d_list: list[np.ndarray] = []
            for pair in raw_matches:
                if len(pair) < 2:
                    continue
                m, n = pair
                if m.distance < cfg.lowe_ratio * n.distance:
                    if bool(cand.orb_valid_3d[m.queryIdx]):
                        pts3d_list.append(cand.orb_pts3d_cam[m.queryIdx])
                        pts2d_list.append(new_kf.orb_kp_xy[m.trainIdx])

            if len(pts3d_list) < cfg.loop_min_matches:
                continue

            pts3d = np.asarray(pts3d_list, dtype=np.float64)
            pts2d = np.asarray(pts2d_list, dtype=np.float64)
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                objectPoints=pts3d,
                imagePoints=pts2d,
                cameraMatrix=k,
                distCoeffs=None,
                iterationsCount=200,
                reprojectionError=3.0,
                confidence=0.99,
                flags=cv2.SOLVEPNP_EPNP,
            )
            if not ok or inliers is None:
                continue
            inl_idx = inliers.reshape(-1)
            num_inliers = int(len(inl_idx))
            inlier_ratio = num_inliers / float(max(1, len(pts3d)))
            if num_inliers < cfg.loop_min_inliers or inlier_ratio < cfg.loop_min_inlier_ratio:
                continue

            if hasattr(cv2, "solvePnPRefineLM") and num_inliers >= 6:
                try:
                    rvec, tvec = cv2.solvePnPRefineLM(
                        objectPoints=pts3d[inl_idx],
                        imagePoints=pts2d[inl_idx],
                        cameraMatrix=k,
                        distCoeffs=None,
                        rvec=rvec,
                        tvec=tvec,
                    )
                except cv2.error:
                    pass

            r_ji, _ = cv2.Rodrigues(rvec)
            t_ji = np.asarray(tvec, dtype=np.float64).reshape(3)
            # P_j = R_ji @ P_i + t_ji => cam_j in cam_i frame is (R_ji^T, -R_ji^T @ t_ji).
            r_cam_ij = r_ji.T
            t_cam_ij = -r_ji.T @ t_ji
            r_body_ij = r_bc @ r_cam_ij @ r_bc.T
            t_body_ij = r_bc @ t_cam_ij + offset_b - r_body_ij @ offset_b

            # Extract Euler roll/pitch/yaw of relative body transform.
            sin_pitch = max(-1.0, min(1.0, float(-r_body_ij[2, 0])))
            pitch_ij_deg = math.degrees(math.asin(sin_pitch))
            roll_ij_deg = math.degrees(math.atan2(float(r_body_ij[2, 1]), float(r_body_ij[2, 2])))
            yaw_ij = math.atan2(float(r_body_ij[1, 0]), float(r_body_ij[0, 0]))
            horiz_dist = math.hypot(float(t_body_ij[0]), float(t_body_ij[1]))

            if (
                abs(roll_ij_deg) > cfg.loop_max_tilt_deg
                or abs(pitch_ij_deg) > cfg.loop_max_tilt_deg
                or abs(float(t_body_ij[2])) > cfg.loop_max_dz_m
                or horiz_dist > cfg.loop_max_rel_dist_m
            ):
                continue

            if best_event is None or num_inliers > best_event.num_inliers:
                best_event = LoopClosureEvent(
                    from_kf_id=cand.kf_id,
                    to_kf_id=new_kf.kf_id,
                    num_inliers=num_inliers,
                    rel_pose=Pose2D(
                        x=float(t_body_ij[0]),
                        y=float(t_body_ij[1]),
                        yaw=wrap_angle(yaw_ij),
                    ),
                )

        return best_event

    def step(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: np.ndarray,
        imu_delta_yaw: float,
        baro_z: float,
        timestamp_sec: float = 0.0,
        pitch_deg: float = 0.0,
        roll_rad: float = 0.0,
        pitch_rad: float = 0.0,
    ) -> SlamStepResult:
        """Process one onboard RGB-D + IMU/baro tick through VO, keyframes, and loop closure."""
        vo_est = self.vo.update(
            rgb=rgb,
            depth_m=depth_m,
            intrinsics=intrinsics,
            imu_delta_yaw=imu_delta_yaw,
            baro_z=baro_z,
            pitch_deg=pitch_deg,
            roll_rad=roll_rad,
            pitch_rad=pitch_rad,
        )
        cur_pose = Pose2D(
            x=float(vo_est.drone_pos[0]),
            y=float(vo_est.drone_pos[1]),
            yaw=wrap_angle(float(vo_est.drone_yaw)),
        )
        drone_pos = vo_est.drone_pos.copy()
        drone_yaw = vo_est.drone_yaw
        cam_pos = vo_est.camera_pos.copy()
        cam_quat = vo_est.camera_quat.copy()

        added_kf = False
        loop_closed = False
        loop_event: LoopClosureEvent | None = None

        if self._should_add_keyframe(cur_pose, cur_z=float(drone_pos[2])):
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            orb_xy, orb_desc, orb_pts3d, orb_valid = self._extract_orb_features(
                gray=gray,
                depth_m=depth_m,
                intrinsics=intrinsics,
            )
            scan_xy, scan_hit = extract_horizontal_scan(
                depth_m=depth_m,
                intrinsics=intrinsics,
                drone_z=float(drone_pos[2]),
                camera_offset_body=self.config.vo_config.camera_offset_body,
                pitch_deg=pitch_deg,
                config=self.config.grid_config,
            )
            if self.config.grid_config.enable_25d:
                elev_pts = extract_elevation_points(
                    depth_m=depth_m,
                    intrinsics=intrinsics,
                    drone_z=float(drone_pos[2]),
                    camera_offset_body=self.config.vo_config.camera_offset_body,
                    pitch_deg=pitch_deg,
                    config=self.config.grid_config,
                )
            else:
                elev_pts = np.zeros((0, 3), dtype=np.float32)
            if self.config.capture_3d_scan:
                s3d_pts, s3d_hit, s3d_rgb = extract_3d_scan(
                    depth_m=depth_m,
                    rgb=rgb,
                    intrinsics=intrinsics,
                    camera_offset_body=self.config.vo_config.camera_offset_body,
                    pitch_deg=pitch_deg,
                    config=self.config.voxel_config,
                )
            else:
                s3d_pts = np.zeros((0, 3), dtype=np.float32)
                s3d_hit = np.zeros((0,), dtype=bool)
                s3d_rgb = np.zeros((0, 3), dtype=np.uint8)
            kf_id = self.pose_graph.add_node(cur_pose)
            new_kf = SlamKeyframe(
                kf_id=kf_id,
                timestamp_sec=float(timestamp_sec),
                pose=cur_pose,
                odom_pose=cur_pose,
                z_m=float(drone_pos[2]),
                orb_kp_xy=orb_xy,
                orb_desc=orb_desc,
                orb_pts3d_cam=orb_pts3d,
                orb_valid_3d=orb_valid,
                scan_body_xy=scan_xy,
                scan_is_hit=scan_hit,
                elev_body_xyz=elev_pts,
                scan_3d_body_xyz=s3d_pts,
                scan_3d_is_hit=s3d_hit,
                scan_3d_rgb=s3d_rgb,
            )
            if kf_id > 0:
                prev_kf = self.keyframes[-1]
                rel_odom = se2_between(prev_kf.odom_pose, new_kf.odom_pose)
                self.pose_graph.add_odometry_edge(prev_kf.kf_id, new_kf.kf_id, rel_odom)
            self.keyframes.append(new_kf)
            added_kf = True

            cooldown_ok = (kf_id - self._last_loop_kf_id) >= self.config.loop_cooldown_kfs
            if self.config.enable_loop_closure and cooldown_ok:
                loop_event = self._detect_loop_closure(
                    new_kf=new_kf,
                    intrinsics=intrinsics,
                    pitch_deg=pitch_deg,
                )
                if loop_event is not None:
                    self.pose_graph.add_loop_edge(
                        from_id=loop_event.from_kf_id,
                        to_id=loop_event.to_kf_id,
                        measurement=loop_event.rel_pose,
                    )
                    self.pose_graph.optimize()
                    for idx, opt_pose in enumerate(self.pose_graph.nodes):
                        self.keyframes[idx].pose = opt_pose

                    opt_latest = self.pose_graph.nodes[kf_id]
                    # VO continues from the corrected pose, so the next odometry edge must
                    # start there too; otherwise it would encode the correction as motion.
                    new_kf.odom_pose = opt_latest
                    self.vo.apply_pose_correction(opt_latest.x, opt_latest.y, opt_latest.yaw)
                    drone_pos = np.array(
                        [opt_latest.x, opt_latest.y, float(drone_pos[2])],
                        dtype=np.float64,
                    )
                    drone_yaw = opt_latest.yaw
                    r_wb = _euler_to_rot_matrix(roll_rad, pitch_rad, drone_yaw)
                    offset_b = np.array(self.config.vo_config.camera_offset_body, dtype=np.float64)
                    cam_pos = drone_pos + r_wb @ offset_b
                    cam_quat = _euler_to_quat_xyzw(roll_rad, pitch_rad, drone_yaw)

                    self.loop_events.append(loop_event)
                    self._last_loop_kf_id = kf_id
                    loop_closed = True

        return SlamStepResult(
            drone_pos=drone_pos,
            drone_yaw=drone_yaw,
            camera_pos=cam_pos,
            camera_quat=cam_quat,
            vo_estimate=vo_est,
            added_keyframe=added_kf,
            loop_closed=loop_closed,
            loop_event=loop_event,
        )

    def keyframe_trail_xy(self) -> list[tuple[float, float]]:
        """Return optimized keyframe XY coordinates for dashboard visualization."""
        return [(kf.pose.x, kf.pose.y) for kf in self.keyframes]

    def loop_closure_segments(self) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        """Return optimized XY line segments connecting loop-closed keyframe pairs."""
        segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
        for ev in self.loop_events:
            p0 = self.keyframes[ev.from_kf_id].pose
            p1 = self.keyframes[ev.to_kf_id].pose
            segments.append(((p0.x, p0.y), (p1.x, p1.y)))
        return segments
