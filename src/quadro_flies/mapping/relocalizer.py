"""Kidnapped-robot visual relocalization against a saved SLAM map bundle.

Strictly zero-ML: uses ORB descriptor matching + Lowe's ratio test +
``cv2.solvePnPRansac`` (EPnP) + IMU-compensated multi-frame consensus.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from quadro_flies.mapping.map_bundle import SlamMapBundle
from quadro_flies.mapping.pose_graph import Pose2D, se2_compose, wrap_angle
from quadro_flies.mapping.visual_odometry import (
    _body_to_camera_rotation,
    _zero_indexed_intrinsics,
)


@dataclass(frozen=True)
class RelocalizerConfig:
    """Parameters governing ORB+PnP relocalization and multi-frame consensus."""

    orb_nfeatures: int = 500
    lowe_ratio: float = 0.75
    baro_z_gate_m: float = 0.75
    top_k_candidates: int = 6
    min_matches: int = 10
    min_inliers: int = 10
    min_inlier_ratio: float = 0.45
    max_rel_dist_m: float = 3.2
    max_tilt_deg: float = 12.0
    max_dz_m: float = 0.50
    min_consensus_frames: int = 3
    strong_match_inliers: int = 26
    consensus_window_sec: float = 3.5
    consensus_pos_tol_m: float = 0.45
    consensus_yaw_tol_deg: float = 20.0
    anchor_search_radius_m: float = 2.0
    anchor_min_inliers: int = 18
    anchor_max_pos_jump_m: float = 0.45
    anchor_max_yaw_jump_deg: float = 8.0


@dataclass(frozen=True)
class RelocalizationMatch:
    """Single-frame pose hypothesis recovered against a saved keyframe."""

    matched_kf_id: int
    pose: Pose2D
    z_m: float
    num_inliers: int
    inlier_ratio: float
    timestamp_sec: float


@dataclass(frozen=True)
class RelocalizationResult:
    """Status returned by :meth:`VisualRelocalizer.update_kidnapped`."""

    localized: bool
    pose: Pose2D | None
    z_m: float
    num_inliers: int
    consensus_count: int
    best_match: RelocalizationMatch | None


class VisualRelocalizer:
    """Recovers global SE(2) pose inside a previously mapped :class:`SlamMapBundle`."""

    def __init__(
        self,
        bundle: SlamMapBundle,
        config: RelocalizerConfig | None = None,
    ) -> None:
        self.bundle = bundle
        self.config = config or RelocalizerConfig()
        self._orb = cv2.ORB_create(nfeatures=self.config.orb_nfeatures)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._hypotheses: list[RelocalizationMatch] = []
        self.localized = False
        self.recovered_pose: Pose2D | None = None

    def reset(self) -> None:
        """Clear hypothesis history and relocalization lock."""
        self._hypotheses.clear()
        self.localized = False
        self.recovered_pose = None

    def _is_valid_map_pose(self, pose: Pose2D) -> bool:
        x_min, x_max = self.bundle.room_x_bounds
        y_min, y_max = self.bundle.room_y_bounds
        if not (x_min <= pose.x <= x_max and y_min <= pose.y <= y_max):
            return False
        grid = self.bundle.grid
        ix, iy = grid.world_to_cell(pose.x, pose.y)
        if grid.in_bounds(ix, iy) and float(grid.log_odds[iy, ix]) > 1.0:
            return False
        return True

    def match_frame(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: np.ndarray,
        baro_z: float,
        timestamp_sec: float = 0.0,
        prior_pose: Pose2D | None = None,
        search_radius_m: float | None = None,
        min_inliers_override: int | None = None,
    ) -> RelocalizationMatch | None:
        """Match one RGB frame against saved keyframes and solve PnP-RANSAC."""
        del depth_m  # Query only uses 2D keypoints; saved keyframes carry 3D landmarks.
        cfg = self.config
        min_inliers = cfg.min_inliers if min_inliers_override is None else int(min_inliers_override)
        if not self.bundle.keyframes:
            return None

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
        kps, desc = self._orb.detectAndCompute(gray, None)
        if not kps or desc is None or len(desc) < cfg.min_matches:
            return None
        kp_xy = np.array([kp.pt for kp in kps], dtype=np.float32)

        # Stage 1: altitude & optional spatial pre-filter + Lowe-ratio match scoring.
        scored: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        for idx, cand in enumerate(self.bundle.keyframes):
            if abs(cand.z_m - float(baro_z)) > cfg.baro_z_gate_m:
                continue
            if prior_pose is not None and search_radius_m is not None:
                dist = math.hypot(cand.pose.x - prior_pose.x, cand.pose.y - prior_pose.y)
                if dist > float(search_radius_m):
                    continue
            if cand.orb_desc is None or len(cand.orb_desc) < cfg.min_matches:
                continue

            raw_matches = self._bf.knnMatch(cand.orb_desc, desc, k=2)
            pts3d_list: list[np.ndarray] = []
            pts2d_list: list[np.ndarray] = []
            seen_train_idx: set[int] = set()
            for pair in raw_matches:
                if len(pair) < 2:
                    continue
                m, n = pair
                if m.distance < cfg.lowe_ratio * n.distance:
                    if m.trainIdx in seen_train_idx:
                        continue
                    if bool(cand.orb_valid_3d[m.queryIdx]):
                        seen_train_idx.add(m.trainIdx)
                        pts3d_list.append(cand.orb_pts3d_cam[m.queryIdx])
                        pts2d_list.append(kp_xy[m.trainIdx])

            if len(pts3d_list) >= cfg.min_matches:
                scored.append(
                    (
                        len(pts3d_list),
                        idx,
                        np.asarray(pts3d_list, dtype=np.float64),
                        np.asarray(pts2d_list, dtype=np.float64),
                    )
                )

        if not scored:
            return None

        scored.sort(key=lambda item: item[0], reverse=True)
        k_mat = _zero_indexed_intrinsics(intrinsics)
        r_bc = _body_to_camera_rotation(pitch_deg=self.bundle.pitch_deg)
        offset_b = np.array(self.bundle.camera_offset_body, dtype=np.float64)

        best: RelocalizationMatch | None = None
        for _, cand_idx, pts3d, pts2d in scored[: max(1, cfg.top_k_candidates)]:
            cand = self.bundle.keyframes[cand_idx]
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                objectPoints=pts3d,
                imagePoints=pts2d,
                cameraMatrix=k_mat,
                distCoeffs=None,
                iterationsCount=200,
                reprojectionError=3.2,
                confidence=0.99,
                flags=cv2.SOLVEPNP_EPNP,
            )
            if not ok or inliers is None:
                continue
            inl_idx = inliers.reshape(-1)
            num_inliers = int(len(inl_idx))
            inlier_ratio = num_inliers / float(max(1, len(pts3d)))
            if num_inliers < min_inliers or inlier_ratio < cfg.min_inlier_ratio:
                continue

            if hasattr(cv2, "solvePnPRefineLM") and num_inliers >= 6:
                try:
                    rvec, tvec = cv2.solvePnPRefineLM(
                        objectPoints=pts3d[inl_idx],
                        imagePoints=pts2d[inl_idx],
                        cameraMatrix=k_mat,
                        distCoeffs=None,
                        rvec=rvec,
                        tvec=tvec,
                    )
                except cv2.error:
                    pass

            r_ji, _ = cv2.Rodrigues(rvec)
            t_ji = np.asarray(tvec, dtype=np.float64).reshape(3)
            r_cam_ij = r_ji.T
            t_cam_ij = -r_ji.T @ t_ji
            r_body_ij = r_bc @ r_cam_ij @ r_bc.T
            t_body_ij = r_bc @ t_cam_ij + offset_b - r_body_ij @ offset_b

            sin_pitch = max(-1.0, min(1.0, float(-r_body_ij[2, 0])))
            pitch_ij_deg = math.degrees(math.asin(sin_pitch))
            roll_ij_deg = math.degrees(math.atan2(float(r_body_ij[2, 1]), float(r_body_ij[2, 2])))
            yaw_ij = math.atan2(float(r_body_ij[1, 0]), float(r_body_ij[0, 0]))
            horiz_dist = math.hypot(float(t_body_ij[0]), float(t_body_ij[1]))

            if (
                abs(roll_ij_deg) > cfg.max_tilt_deg
                or abs(pitch_ij_deg) > cfg.max_tilt_deg
                or abs(float(t_body_ij[2])) > cfg.max_dz_m
                or horiz_dist > cfg.max_rel_dist_m
            ):
                continue

            rel_pose = Pose2D(
                x=float(t_body_ij[0]),
                y=float(t_body_ij[1]),
                yaw=wrap_angle(yaw_ij),
            )
            world_pose = se2_compose(cand.pose, rel_pose)
            if not self._is_valid_map_pose(world_pose):
                continue

            if best is None or num_inliers > best.num_inliers:
                best = RelocalizationMatch(
                    matched_kf_id=cand.kf_id,
                    pose=world_pose,
                    z_m=float(baro_z),
                    num_inliers=num_inliers,
                    inlier_ratio=inlier_ratio,
                    timestamp_sec=float(timestamp_sec),
                )

        return best

    def update_kidnapped(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: np.ndarray,
        baro_z: float,
        imu_delta_yaw: float,
        timestamp_sec: float,
        run_matching: bool = True,
    ) -> RelocalizationResult:
        """Accumulate IMU-compensated hypotheses until multi-frame consensus locks."""
        cfg = self.config
        now = float(timestamp_sec)
        dyaw = float(imu_delta_yaw)

        # Propagate earlier hypotheses forward by the IMU gyro yaw delta.
        propagated: list[RelocalizationMatch] = []
        for h in self._hypotheses:
            if (now - h.timestamp_sec) > cfg.consensus_window_sec:
                continue
            propagated.append(
                RelocalizationMatch(
                    matched_kf_id=h.matched_kf_id,
                    pose=Pose2D(h.pose.x, h.pose.y, wrap_angle(h.pose.yaw + dyaw)),
                    z_m=h.z_m,
                    num_inliers=h.num_inliers,
                    inlier_ratio=h.inlier_ratio,
                    timestamp_sec=h.timestamp_sec,
                )
            )
        self._hypotheses = propagated

        new_match: RelocalizationMatch | None = None
        if run_matching:
            new_match = self.match_frame(
                rgb=rgb,
                depth_m=depth_m,
                intrinsics=intrinsics,
                baro_z=baro_z,
                timestamp_sec=now,
            )
            if new_match is not None:
                self._hypotheses.append(new_match)

        # Find the largest mutually agreeing pose cluster.
        yaw_tol_rad = math.radians(cfg.consensus_yaw_tol_deg)
        best_cluster: list[RelocalizationMatch] = []
        for seed in self._hypotheses:
            cluster = [
                h
                for h in self._hypotheses
                if math.hypot(h.pose.x - seed.pose.x, h.pose.y - seed.pose.y)
                <= cfg.consensus_pos_tol_m
                and abs(wrap_angle(h.pose.yaw - seed.pose.yaw)) <= yaw_tol_rad
            ]
            if len(cluster) > len(best_cluster):
                best_cluster = cluster

        consensus_count = len(best_cluster)
        max_inl = max((m.num_inliers for m in best_cluster), default=0)
        locked = consensus_count >= cfg.min_consensus_frames or (
            consensus_count >= 2 and max_inl >= cfg.strong_match_inliers
        )
        if locked and best_cluster:
            weights = np.array([float(m.num_inliers) for m in best_cluster], dtype=np.float64)
            w_sum = float(np.sum(weights))
            avg_x = float(np.sum(weights * np.array([m.pose.x for m in best_cluster])) / w_sum)
            avg_y = float(np.sum(weights * np.array([m.pose.y for m in best_cluster])) / w_sum)
            avg_sin = float(
                np.sum(weights * np.array([math.sin(m.pose.yaw) for m in best_cluster])) / w_sum
            )
            avg_cos = float(
                np.sum(weights * np.array([math.cos(m.pose.yaw) for m in best_cluster])) / w_sum
            )
            avg_yaw = math.atan2(avg_sin, avg_cos)
            fused = Pose2D(x=avg_x, y=avg_y, yaw=wrap_angle(avg_yaw))
            self.localized = True
            self.recovered_pose = fused
            return RelocalizationResult(
                localized=True,
                pose=fused,
                z_m=float(baro_z),
                num_inliers=max_inl,
                consensus_count=consensus_count,
                best_match=max(best_cluster, key=lambda m: m.num_inliers),
            )

        best_single = max(self._hypotheses, key=lambda m: m.num_inliers, default=None)
        return RelocalizationResult(
            localized=False,
            pose=(None if best_single is None else best_single.pose),
            z_m=float(baro_z),
            num_inliers=(0 if best_single is None else best_single.num_inliers),
            consensus_count=consensus_count,
            best_match=new_match or best_single,
        )

    def try_map_anchor(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: np.ndarray,
        baro_z: float,
        current_pose: Pose2D,
        timestamp_sec: float = 0.0,
    ) -> RelocalizationMatch | None:
        """Attempt a conservative local re-anchor against nearby saved keyframes."""
        cfg = self.config
        match = self.match_frame(
            rgb=rgb,
            depth_m=depth_m,
            intrinsics=intrinsics,
            baro_z=baro_z,
            timestamp_sec=timestamp_sec,
            prior_pose=current_pose,
            search_radius_m=cfg.anchor_search_radius_m,
            min_inliers_override=cfg.anchor_min_inliers,
        )
        if match is None:
            return None
        pos_jump = math.hypot(match.pose.x - current_pose.x, match.pose.y - current_pose.y)
        yaw_jump_deg = math.degrees(abs(wrap_angle(match.pose.yaw - current_pose.yaw)))
        if pos_jump > cfg.anchor_max_pos_jump_m or yaw_jump_deg > cfg.anchor_max_yaw_jump_deg:
            return None
        return match
