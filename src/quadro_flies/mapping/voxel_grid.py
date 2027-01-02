"""Pure-NumPy 3D log-odds voxel grid (lightweight OctoMap) and 3D A* planner.

Zero ML, strictly classical robotics (NumPy, SciPy ndimage, OpenCV).
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from quadro_flies.mapping.colmap_eval import write_ply_xyz_rgb
from quadro_flies.mapping.geometry import backproject_depth_to_world
from quadro_flies.sensors.pov_camera import CameraFrame


@dataclass(frozen=True)
class VoxelGridConfig:
    """Parameters controlling 3D log-odds voxel mapping and 3D A* planning."""

    x_bounds: tuple[float, float] = (-2.7, 2.7)
    y_bounds: tuple[float, float] = (-2.7, 2.7)
    z_bounds: tuple[float, float] = (0.0, 2.5)
    resolution_m: float = 0.10
    min_range_m: float = 0.15
    max_range_m: float = 4.2
    hit_log_odds: float = 0.85
    miss_log_odds: float = -0.35
    enable_dynamic_clearing: bool = False
    dynamic_clear_log_odds: float = -1.10
    log_odds_min: float = -4.0
    log_odds_max: float = 4.0
    free_threshold: float = 0.35
    occ_threshold: float = 0.65
    row_stride: int = 8
    col_stride: int = 8
    drone_clear_radius_xy_m: float = 0.20
    drone_clear_radius_z_m: float = 0.18
    robot_radius_xy_m: float = 0.26
    robot_radius_z_m: float = 0.20
    min_flight_z_m: float = 0.35
    max_flight_z_m: float = 2.05
    default_cruise_z_m: float = 1.0
    dz_cost_weight: float = 1.25
    altitude_pref_weight: float = 0.08


@dataclass(frozen=True)
class FrontierCluster3D:
    """Connected 3D boundary between known free voxels and unknown space."""

    centroid_world: tuple[float, float, float]
    target_world: tuple[float, float, float]
    target_voxel: tuple[int, int, int]
    size_voxels: int


def _bresenham_3d(
    x0: int,
    y0: int,
    z0: int,
    x1: int,
    y1: int,
    z1: int,
) -> list[tuple[int, int, int]]:
    """Exact integer 3D Bresenham line from ``(x0, y0, z0)`` to ``(x1, y1, z1)``."""
    voxels: list[tuple[int, int, int]] = [(x0, y0, z0)]
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    dz = abs(z1 - z0)
    xs = 1 if x1 > x0 else -1
    ys = 1 if y1 > y0 else -1
    zs = 1 if z1 > z0 else -1

    x, y, z = x0, y0, z0
    if dx >= dy and dx >= dz:
        p1 = 2 * dy - dx
        p2 = 2 * dz - dx
        while x != x1:
            x += xs
            if p1 >= 0:
                y += ys
                p1 -= 2 * dx
            if p2 >= 0:
                z += zs
                p2 -= 2 * dx
            p1 += 2 * dy
            p2 += 2 * dz
            voxels.append((x, y, z))
    elif dy >= dx and dy >= dz:
        p1 = 2 * dx - dy
        p2 = 2 * dz - dy
        while y != y1:
            y += ys
            if p1 >= 0:
                x += xs
                p1 -= 2 * dy
            if p2 >= 0:
                z += zs
                p2 -= 2 * dy
            p1 += 2 * dx
            p2 += 2 * dz
            voxels.append((x, y, z))
    else:
        p1 = 2 * dy - dz
        p2 = 2 * dx - dz
        while z != z1:
            z += zs
            if p1 >= 0:
                y += ys
                p1 -= 2 * dz
            if p2 >= 0:
                x += xs
                p2 -= 2 * dz
            p1 += 2 * dy
            p2 += 2 * dx
            voxels.append((x, y, z))
    return voxels


def extract_3d_scan(
    depth_m: np.ndarray,
    rgb: np.ndarray | None,
    intrinsics: np.ndarray,
    camera_offset_body: tuple[float, float, float] = (0.06, 0.0, 0.02),
    pitch_deg: float = 0.0,
    config: VoxelGridConfig | None = None,
    stride_scale: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract a compact body-frame 3D ray scan for loop-closure voxel rebuilds.

    Returns ``(pts_body_xyz, is_hit, pts_rgb)`` with shapes ``(M, 3)`` float32,
    ``(M,)`` bool, and ``(M, 3)`` uint8.
    """
    cfg = config or VoxelGridConfig()
    h, w = depth_m.shape[:2]
    r_step = max(1, int(cfg.row_stride) * max(1, int(stride_scale)))
    c_step = max(1, int(cfg.col_stride) * max(1, int(stride_scale)))
    vs = np.arange(0, h, r_step, dtype=np.int32)
    us = np.arange(0, w, c_step, dtype=np.int32)
    sampled_depth = np.asarray(depth_m[np.ix_(vs, us)], dtype=np.float64)

    k = np.asarray(intrinsics, dtype=np.float64)
    fx = float(k[0, 0])
    fy = float(k[1, 1])
    cx = float(k[0, 2])
    cy = float(k[1, 2])

    uu, vv = np.meshgrid(us.astype(np.float64) + 0.5, vs.astype(np.float64) + 0.5)
    x_c = (uu - cx) * sampled_depth / fx
    y_c = (vv - cy) * sampled_depth / fy
    pts_cam = np.stack([x_c, y_c, sampled_depth], axis=-1)

    pitch_rad = float(np.deg2rad(pitch_deg))
    right_b = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    down_b = np.array([math.sin(pitch_rad), 0.0, -math.cos(pitch_rad)], dtype=np.float64)
    fwd_b = np.array([math.cos(pitch_rad), 0.0, math.sin(pitch_rad)], dtype=np.float64)
    r_bc = np.column_stack([right_b, down_b, fwd_b])
    offset_b = np.array(camera_offset_body, dtype=np.float64)
    pts_body = (pts_cam @ r_bc.T + offset_b).reshape(-1, 3)
    d_flat = sampled_depth.reshape(-1)

    if rgb is not None:
        rgb_flat = np.asarray(rgb[np.ix_(vs, us)], dtype=np.uint8).reshape(-1, 3)
    else:
        rgb_flat = np.full((pts_body.shape[0], 3), 180, dtype=np.uint8)

    valid = np.isfinite(d_flat) & (d_flat >= cfg.min_range_m)
    if not np.any(valid):
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=bool),
            np.zeros((0, 3), dtype=np.uint8),
        )

    pts_sel = pts_body[valid].copy()
    d_sel = d_flat[valid]
    rgb_sel = rgb_flat[valid]
    is_hit = d_sel < cfg.max_range_m

    far = ~is_hit
    if np.any(far):
        vecs = pts_sel[far] - offset_b
        lens = np.linalg.norm(vecs, axis=1, keepdims=True)
        lens = np.maximum(lens, 1e-6)
        pts_sel[far] = offset_b + vecs * (float(cfg.max_range_m) / lens)

    return pts_sel.astype(np.float32), is_hit.astype(bool), rgb_sel.astype(np.uint8)


class VoxelGrid:
    """Real-time 3D log-odds occupancy voxel grid updated from RGB-D frames.

    Memory layout is ``(nz, ny, nx)`` for fast z-slice indexing and compact
    26-connected A* search using flat integer voxel indices.
    """

    def __init__(self, config: VoxelGridConfig | None = None) -> None:
        self.config = config or VoxelGridConfig()
        x_min, x_max = self.config.x_bounds
        y_min, y_max = self.config.y_bounds
        z_min, z_max = self.config.z_bounds
        self.resolution = float(self.config.resolution_m)
        self.nx = int(math.ceil((x_max - x_min) / self.resolution))
        self.ny = int(math.ceil((y_max - y_min) / self.resolution))
        self.nz = int(math.ceil((z_max - z_min) / self.resolution))
        self.x_min = float(x_min)
        self.y_min = float(y_min)
        self.z_min = float(z_min)

        self.log_odds = np.zeros((self.nz, self.ny, self.nx), dtype=np.float32)
        self.color_sum = np.zeros((self.nz, self.ny, self.nx, 3), dtype=np.float32)
        self.color_count = np.zeros((self.nz, self.ny, self.nx), dtype=np.uint16)
        self._inflated_cache: dict[tuple[float, float], np.ndarray] = {}
        self._neighbors_26 = tuple(
            (
                dx,
                dy,
                dz,
                math.sqrt(
                    dx * dx + dy * dy + (dz * float(self.config.dz_cost_weight)) ** 2
                ),
            )
            for dz in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            if not (dx == 0 and dy == 0 and dz == 0)
        )

    def reset(self) -> None:
        """Clear all voxels back to unknown (log-odds = 0, probability = 0.5)."""
        self.log_odds.fill(0.0)
        self.color_sum.fill(0.0)
        self.color_count.fill(0)
        self._inflated_cache.clear()

    def world_to_voxel(self, x: float, y: float, z: float) -> tuple[int, int, int]:
        """Convert world XYZ meters to voxel indices ``(ix, iy, iz)``."""
        ix = int(math.floor((float(x) - self.x_min) / self.resolution))
        iy = int(math.floor((float(y) - self.y_min) / self.resolution))
        iz = int(math.floor((float(z) - self.z_min) / self.resolution))
        return ix, iy, iz

    def voxel_to_world(self, ix: int, iy: int, iz: int) -> tuple[float, float, float]:
        """Convert voxel indices ``(ix, iy, iz)`` to world XYZ center in meters."""
        wx = self.x_min + (float(ix) + 0.5) * self.resolution
        wy = self.y_min + (float(iy) + 0.5) * self.resolution
        wz = self.z_min + (float(iz) + 0.5) * self.resolution
        return wx, wy, wz

    def in_bounds(self, ix: int, iy: int, iz: int) -> bool:
        """Return True if ``(ix, iy, iz)`` lies inside the voxel grid."""
        return 0 <= ix < self.nx and 0 <= iy < self.ny and 0 <= iz < self.nz

    def _clear_footprint(self, ix0: int, iy0: int, iz0: int) -> None:
        cfg = self.config
        lo_min = float(cfg.log_odds_min)
        r_xy = max(1, int(math.ceil(cfg.drone_clear_radius_xy_m / self.resolution)))
        r_z = max(1, int(math.ceil(cfg.drone_clear_radius_z_m / self.resolution)))

        x0 = max(0, ix0 - r_xy)
        x1 = min(self.nx, ix0 + r_xy + 1)
        y0 = max(0, iy0 - r_xy)
        y1 = min(self.ny, iy0 + r_xy + 1)
        z0 = max(0, iz0 - r_z)
        z1 = min(self.nz, iz0 + r_z + 1)
        if x1 <= x0 or y1 <= y0 or z1 <= z0:
            return

        zz, yy, xx = np.ogrid[z0:z1, y0:y1, x0:x1]
        ell = (
            ((xx - ix0) / float(r_xy)) ** 2
            + ((yy - iy0) / float(r_xy)) ** 2
            + ((zz - iz0) / float(r_z)) ** 2
        ) <= 1.0
        sub = self.log_odds[z0:z1, y0:y1, x0:x1]
        clear_mask = ell & (sub < 0.5)
        sub[clear_mask] = np.clip(np.minimum(sub[clear_mask], -0.8), lo_min, 0.5)

    def _raycast_batch(
        self,
        origin_w: np.ndarray,
        endpoints_w: np.ndarray,
        is_hit: np.ndarray,
        rgb: np.ndarray | None = None,
        weight: float = 1.0,
    ) -> None:
        """OctoMap-style vectorized batched 3D raycasting with per-scan deduplication."""
        pts = np.asarray(endpoints_w, dtype=np.float64).reshape(-1, 3)
        hits = np.asarray(is_hit, dtype=bool).reshape(-1)
        if pts.shape[0] == 0:
            return

        cfg = self.config
        orig = np.asarray(origin_w, dtype=np.float64).reshape(3)
        vecs = pts - orig
        lens = np.linalg.norm(vecs, axis=1)
        valid = np.isfinite(lens) & (lens >= cfg.min_range_m)
        if not np.any(valid):
            return

        vecs = vecs[valid]
        lens = lens[valid]
        hits = hits[valid].copy()
        rgb_v = None if rgb is None else np.asarray(rgb, dtype=np.float32).reshape(-1, 3)[valid]

        # Clamp rays exceeding max_range_m and downgrade them to free-air clearing rays.
        too_far = lens > cfg.max_range_m
        if np.any(too_far):
            scale = float(cfg.max_range_m) / lens[too_far]
            vecs[too_far] *= scale[:, None]
            lens[too_far] = float(cfg.max_range_m)
            hits[too_far] = False
        dirs = vecs / lens[:, None]
        ends = orig + vecs

        free_mask = np.zeros((self.nz, self.ny, self.nx), dtype=bool)
        hit_mask = np.zeros((self.nz, self.ny, self.nx), dtype=bool)

        # Vectorized free-space ray marching with step 0.65 * resolution.
        step = 0.65 * self.resolution
        max_len = float(np.max(lens))
        ts = np.arange(0.0, max_len, step, dtype=np.float64)
        if ts.size > 0:
            keep = ts[None, :] < (lens[:, None] - 0.9 * self.resolution)
            if np.any(keep):
                ray_idx, t_idx = np.nonzero(keep)
                sample_pts = orig[None, :] + dirs[ray_idx] * ts[t_idx, None]
                ix = np.floor((sample_pts[:, 0] - self.x_min) / self.resolution).astype(np.int32)
                iy = np.floor((sample_pts[:, 1] - self.y_min) / self.resolution).astype(np.int32)
                iz = np.floor((sample_pts[:, 2] - self.z_min) / self.resolution).astype(np.int32)
                in_b = (
                    (ix >= 0) & (ix < self.nx)
                    & (iy >= 0) & (iy < self.ny)
                    & (iz >= 0) & (iz < self.nz)
                )
                if np.any(in_b):
                    free_mask[iz[in_b], iy[in_b], ix[in_b]] = True

        # Endpoints: hits update occupied + color; non-hits clear endpoint voxel.
        ex = np.floor((ends[:, 0] - self.x_min) / self.resolution).astype(np.int32)
        ey = np.floor((ends[:, 1] - self.y_min) / self.resolution).astype(np.int32)
        ez = np.floor((ends[:, 2] - self.z_min) / self.resolution).astype(np.int32)
        e_in = (
            (ex >= 0) & (ex < self.nx)
            & (ey >= 0) & (ey < self.ny)
            & (ez >= 0) & (ez < self.nz)
        )

        h_sel = e_in & hits
        if np.any(h_sel):
            hz, hy, hx = ez[h_sel], ey[h_sel], ex[h_sel]
            hit_mask[hz, hy, hx] = True
            if rgb_v is not None:
                np.add.at(self.color_sum, (hz, hy, hx), rgb_v[h_sel])
                np.add.at(self.color_count, (hz, hy, hx), 1)

        f_sel = e_in & (~hits)
        if np.any(f_sel):
            free_mask[ez[f_sel], ey[f_sel], ex[f_sel]] = True

        # Deduplicate per-scan: a voxel marked hit in this scan is NOT also cleared.
        free_only = free_mask & (~hit_mask)
        lo_min = float(cfg.log_odds_min)
        lo_max = float(cfg.log_odds_max)
        hit_inc = float(cfg.hit_log_odds) * float(weight)
        miss_inc = float(cfg.miss_log_odds) * float(weight)
        dyn_clear_inc = min(miss_inc, float(cfg.dynamic_clear_log_odds) * float(weight))

        if cfg.enable_dynamic_clearing:
            free_was_occ = free_only & (self.log_odds > 0.0)
            free_other = free_only & (~free_was_occ)
            if np.any(free_was_occ):
                self.log_odds[free_was_occ] = np.clip(
                    self.log_odds[free_was_occ] + dyn_clear_inc, lo_min, lo_max
                )
            if np.any(free_other):
                self.log_odds[free_other] = np.clip(
                    self.log_odds[free_other] + miss_inc, lo_min, lo_max
                )
        elif np.any(free_only):
            self.log_odds[free_only] = np.clip(
                self.log_odds[free_only] + miss_inc, lo_min, lo_max
            )
        if np.any(hit_mask):
            self.log_odds[hit_mask] = np.clip(
                self.log_odds[hit_mask] + hit_inc, lo_min, lo_max
            )

        ix0, iy0, iz0 = self.world_to_voxel(float(orig[0]), float(orig[1]), float(orig[2]))
        self._clear_footprint(ix0, iy0, iz0)
        self._inflated_cache.clear()

    def update(
        self,
        frame: CameraFrame,
        pitch_deg: float = 0.0,
        camera_pos: np.ndarray | None = None,
        camera_quat: np.ndarray | None = None,
    ) -> None:
        """Fuse one RGB-D :class:`CameraFrame` into the 3D voxel grid."""
        cfg = self.config
        eff_pos = frame.camera_pos if camera_pos is None else camera_pos
        eff_quat = frame.camera_quat if camera_quat is None else camera_quat
        pts_world, depths, vs, us = backproject_depth_to_world(
            depth_m=frame.depth_m,
            intrinsics=frame.intrinsics,
            camera_pos=eff_pos,
            camera_quat=eff_quat,
            pitch_deg=pitch_deg,
            row_stride=cfg.row_stride,
            col_stride=cfg.col_stride,
        )
        endpoints = pts_world.reshape(-1, 3)
        d_flat = depths.reshape(-1)
        rgb_flat = frame.rgb[np.ix_(vs, us)].reshape(-1, 3)
        is_hit = d_flat < cfg.max_range_m
        self._raycast_batch(
            origin_w=np.asarray(eff_pos, dtype=np.float64),
            endpoints_w=endpoints,
            is_hit=is_hit,
            rgb=rgb_flat,
            weight=1.0,
        )

    def update_from_3d_scan(
        self,
        drone_x: float,
        drone_y: float,
        drone_z: float,
        drone_yaw: float,
        pts_body_xyz: np.ndarray,
        is_hit: np.ndarray,
        pts_rgb: np.ndarray | None = None,
        camera_offset_body: tuple[float, float, float] = (0.06, 0.0, 0.02),
        weight: float = 1.0,
    ) -> None:
        """Raycast a compact keyframe 3D body-frame scan at the given SE(2)+Z pose."""
        pts = np.asarray(pts_body_xyz, dtype=np.float64).reshape(-1, 3)
        if pts.shape[0] == 0:
            return
        cos_y = math.cos(drone_yaw)
        sin_y = math.sin(drone_yaw)
        ox, oy, oz = camera_offset_body
        origin_w = np.array(
            [
                float(drone_x) + cos_y * ox - sin_y * oy,
                float(drone_y) + sin_y * ox + cos_y * oy,
                float(drone_z) + oz,
            ],
            dtype=np.float64,
        )
        wx = float(drone_x) + cos_y * pts[:, 0] - sin_y * pts[:, 1]
        wy = float(drone_y) + sin_y * pts[:, 0] + cos_y * pts[:, 1]
        wz = float(drone_z) + pts[:, 2]
        endpoints_w = np.column_stack([wx, wy, wz])
        self._raycast_batch(
            origin_w=origin_w,
            endpoints_w=endpoints_w,
            is_hit=is_hit,
            rgb=pts_rgb,
            weight=weight,
        )

    def rebuild_from_keyframes(
        self,
        keyframes: Sequence[object],
        weight: float = 1.5,
        camera_offset_body: tuple[float, float, float] = (0.06, 0.0, 0.02),
    ) -> None:
        """Reset and replay all SLAM keyframes with 3D scans at optimized poses."""
        self.reset()
        for kf in keyframes:
            pts3d = getattr(kf, "scan_3d_body_xyz", None)
            if pts3d is None or len(pts3d) == 0:
                continue
            pose = kf.pose  # type: ignore[attr-defined]
            z_m = float(getattr(kf, "z_m", self.config.default_cruise_z_m))
            is_hit = kf.scan_3d_is_hit  # type: ignore[attr-defined]
            pts_rgb = getattr(kf, "scan_3d_rgb", None)
            self.update_from_3d_scan(
                drone_x=float(pose.x),
                drone_y=float(pose.y),
                drone_z=z_m,
                drone_yaw=float(pose.yaw),
                pts_body_xyz=pts3d,
                is_hit=is_hit,
                pts_rgb=pts_rgb,
                camera_offset_body=camera_offset_body,
                weight=weight,
            )

    def probabilities(self) -> np.ndarray:
        """Return per-voxel occupancy probability ``p in (0, 1)``."""
        return (1.0 / (1.0 + np.exp(-self.log_odds))).astype(np.float32)

    def classification(self) -> np.ndarray:
        """Classify voxels as ``-1`` (unknown), ``0`` (free), or ``1`` (occupied)."""
        probs = self.probabilities()
        cls = np.full((self.nz, self.ny, self.nx), -1, dtype=np.int8)
        cls[probs <= self.config.free_threshold] = 0
        cls[probs >= self.config.occ_threshold] = 1
        return cls

    def occupied_voxel_count(self) -> int:
        """Return the number of voxels classified as occupied."""
        probs = self.probabilities()
        return int(np.sum(probs >= self.config.occ_threshold))

    def inflated_obstacles(
        self,
        robot_radius_xy_m: float | None = None,
        robot_radius_z_m: float | None = None,
    ) -> np.ndarray:
        """Return boolean 3D C-space mask inflated by an anisotropic ellipsoid."""
        cfg = self.config
        r_xy_m = float(cfg.robot_radius_xy_m if robot_radius_xy_m is None else robot_radius_xy_m)
        r_z_m = float(cfg.robot_radius_z_m if robot_radius_z_m is None else robot_radius_z_m)
        cache_key = (round(r_xy_m, 4), round(r_z_m, 4))
        cached = self._inflated_cache.get(cache_key)
        if cached is not None:
            return cached

        cls = self.classification()
        occ = cls == 1
        # Ignore iz == 0 floor voxels in vertical inflation because min_flight_z_m
        # already guards floor clearance (keeps low archway throats navigable).
        occ_for_inflate = occ.copy()
        if self.nz > 1:
            occ_for_inflate[0, :, :] = False

        r_xy = max(1, int(math.ceil(r_xy_m / self.resolution)))
        r_z = max(1, int(math.ceil(r_z_m / self.resolution)))
        zz, yy, xx = np.ogrid[-r_z : r_z + 1, -r_xy : r_xy + 1, -r_xy : r_xy + 1]
        kernel = (
            (xx / float(r_xy)) ** 2
            + (yy / float(r_xy)) ** 2
            + (zz / float(r_z)) ** 2
        ) <= 1.0
        dilated = ndimage.binary_dilation(occ_for_inflate, structure=kernel)
        if self.nz > 1:
            dilated[0, :, :] |= occ[0, :, :]
        self._inflated_cache[cache_key] = dilated
        return dilated

    def coverage_ratio_3d(
        self,
        room_x_bounds: tuple[float, float],
        room_y_bounds: tuple[float, float],
        z_band: tuple[float, float] | None = None,
    ) -> float:
        """Return known fraction of voxels inside the room's navigable 3D volume."""
        cfg = self.config
        z_lo, z_hi = (cfg.min_flight_z_m, cfg.max_flight_z_m) if z_band is None else z_band
        ix0, iy0, iz0 = self.world_to_voxel(room_x_bounds[0], room_y_bounds[0], z_lo)
        ix1, iy1, iz1 = self.world_to_voxel(room_x_bounds[1], room_y_bounds[1], z_hi)
        ix0, ix1 = max(0, ix0), min(self.nx - 1, ix1)
        iy0, iy1 = max(0, iy0), min(self.ny - 1, iy1)
        iz0, iz1 = max(0, iz0), min(self.nz - 1, iz1)
        if ix1 < ix0 or iy1 < iy0 or iz1 < iz0:
            return 0.0
        cls = self.classification()
        roi = cls[iz0 : iz1 + 1, iy0 : iy1 + 1, ix0 : ix1 + 1]
        return float(np.mean(roi != -1))

    def find_frontiers_3d(
        self,
        robot_radius_xy_m: float | None = None,
        robot_radius_z_m: float | None = None,
        min_cluster_voxels: int = 6,
        room_x_bounds: tuple[float, float] | None = None,
        room_y_bounds: tuple[float, float] | None = None,
        z_bounds: tuple[float, float] | None = None,
    ) -> list[FrontierCluster3D]:
        """Detect 26-connected 3D frontier clusters (free next to unknown)."""
        cfg = self.config
        cls = self.classification()
        inflated = self.inflated_obstacles(
            robot_radius_xy_m=robot_radius_xy_m,
            robot_radius_z_m=robot_radius_z_m,
        )

        unknown = cls == -1
        adj_unknown = np.zeros_like(unknown, dtype=bool)
        adj_unknown[:-1, :, :] |= unknown[1:, :, :]
        adj_unknown[1:, :, :] |= unknown[:-1, :, :]
        adj_unknown[:, :-1, :] |= unknown[:, 1:, :]
        adj_unknown[:, 1:, :] |= unknown[:, :-1, :]
        adj_unknown[:, :, :-1] |= unknown[:, :, 1:]
        adj_unknown[:, :, 1:] |= unknown[:, :, :-1]

        frontier_mask = (cls == 0) & (~inflated) & adj_unknown

        z_lo, z_hi = (cfg.min_flight_z_m, cfg.max_flight_z_m) if z_bounds is None else z_bounds
        iz0 = max(0, int(math.floor((z_lo - self.z_min) / self.resolution)))
        iz1 = min(self.nz - 1, int(math.floor((z_hi - self.z_min) / self.resolution)))
        z_roi = np.zeros_like(frontier_mask, dtype=bool)
        z_roi[iz0 : iz1 + 1, :, :] = True
        frontier_mask &= z_roi

        if room_x_bounds is not None and room_y_bounds is not None:
            ix0, iy0, _ = self.world_to_voxel(room_x_bounds[0], room_y_bounds[0], z_lo)
            ix1, iy1, _ = self.world_to_voxel(room_x_bounds[1], room_y_bounds[1], z_hi)
            ix0, ix1 = max(0, ix0), min(self.nx - 1, ix1)
            iy0, iy1 = max(0, iy0), min(self.ny - 1, iy1)
            xy_roi = np.zeros_like(frontier_mask, dtype=bool)
            xy_roi[:, iy0 : iy1 + 1, ix0 : ix1 + 1] = True
            frontier_mask &= xy_roi

        if not np.any(frontier_mask):
            return []

        labels, num_labels = ndimage.label(
            frontier_mask,
            structure=np.ones((3, 3, 3), dtype=np.int8),
        )
        clusters: list[FrontierCluster3D] = []
        for label_id in range(1, int(num_labels) + 1):
            zs, ys, xs = np.nonzero(labels == label_id)
            size = int(xs.size)
            if size < min_cluster_voxels:
                continue
            mx = float(np.mean(xs))
            my = float(np.mean(ys))
            mz = float(np.mean(zs))
            d_sq = (
                (xs.astype(np.float64) - mx) ** 2
                + (ys.astype(np.float64) - my) ** 2
                + (zs.astype(np.float64) - mz) ** 2
            )
            best_i = int(np.argmin(d_sq))
            tx, ty, tz = int(xs[best_i]), int(ys[best_i]), int(zs[best_i])
            centroid_w = (
                self.x_min + (mx + 0.5) * self.resolution,
                self.y_min + (my + 0.5) * self.resolution,
                self.z_min + (mz + 0.5) * self.resolution,
            )
            clusters.append(
                FrontierCluster3D(
                    centroid_world=centroid_w,
                    target_world=self.voxel_to_world(tx, ty, tz),
                    target_voxel=(tx, ty, tz),
                    size_voxels=size,
                )
            )
        clusters.sort(key=lambda c: c.size_voxels, reverse=True)
        return clusters

    def _line_is_clear_3d(
        self,
        v0: tuple[int, int, int],
        v1: tuple[int, int, int],
        blocked: np.ndarray,
    ) -> bool:
        for ix, iy, iz in _bresenham_3d(v0[0], v0[1], v0[2], v1[0], v1[1], v1[2]):
            if not self.in_bounds(ix, iy, iz) or blocked[iz, iy, ix]:
                return False
        return True

    def _simplify_path_3d(
        self,
        voxels: list[tuple[int, int, int]],
        blocked: np.ndarray,
    ) -> list[tuple[int, int, int]]:
        if len(voxels) <= 2:
            return voxels
        simplified: list[tuple[int, int, int]] = [voxels[0]]
        idx = 0
        while idx < len(voxels) - 1:
            next_idx = len(voxels) - 1
            while next_idx > idx + 1:
                if self._line_is_clear_3d(voxels[idx], voxels[next_idx], blocked):
                    break
                next_idx -= 1
            simplified.append(voxels[next_idx])
            idx = next_idx
        return simplified

    def plan_path_astar_3d(
        self,
        start_world: tuple[float, float, float],
        goal_world: tuple[float, float, float],
        robot_radius_xy_m: float | None = None,
        robot_radius_z_m: float | None = None,
        max_expansions: int = 30000,
    ) -> list[tuple[float, float, float]] | None:
        """Plan a 26-connected collision-free 3D A* path in world XYZ meters."""
        cfg = self.config
        cls = self.classification()
        inflated = self.inflated_obstacles(
            robot_radius_xy_m=robot_radius_xy_m,
            robot_radius_z_m=robot_radius_z_m,
        )
        occ = cls == 1
        strict_blocked = inflated | (cls != 0)

        sx, sy, sz = self.world_to_voxel(start_world[0], start_world[1], start_world[2])
        gx, gy, gz = self.world_to_voxel(goal_world[0], goal_world[1], goal_world[2])
        if not self.in_bounds(sx, sy, sz) or not self.in_bounds(gx, gy, gz):
            return None
        if strict_blocked[gz, gy, gx]:
            return None

        iz_min = max(0, int(math.floor((cfg.min_flight_z_m - self.z_min) / self.resolution)))
        iz_max = min(
            self.nz - 1,
            int(math.floor((cfg.max_flight_z_m - self.z_min) / self.resolution)),
        )
        if not (iz_min <= sz <= iz_max):
            sz = max(iz_min, min(iz_max, sz))
        if not (iz_min <= gz <= iz_max):
            return None

        start_in_inflation = bool(strict_blocked[sz, sy, sx])
        nx = self.nx
        ny = self.ny
        stride_z = nx * ny
        cruise_z = float(cfg.default_cruise_z_m)
        alt_pref = float(cfg.altitude_pref_weight)
        z_centers = self.z_min + (np.arange(self.nz, dtype=np.float64) + 0.5) * self.resolution
        alt_penalties = [alt_pref * abs(float(zc) - cruise_z) for zc in z_centers]

        def _flat(ix: int, iy: int, iz: int) -> int:
            return iz * stride_z + iy * nx + ix

        s_idx = _flat(sx, sy, sz)
        g_idx = _flat(gx, gy, gz)

        g_score: dict[int, float] = {s_idx: 0.0}
        came_from: dict[int, int] = {}
        closed: set[int] = set()
        open_heap: list[tuple[float, float, int]] = []
        h0 = math.sqrt((gx - sx) ** 2 + (gy - sy) ** 2 + (gz - sz) ** 2)
        heapq.heappush(open_heap, (h0, 0.0, s_idx))

        expansions = 0
        while open_heap and expansions < max_expansions:
            _, cur_g, cur_idx = heapq.heappop(open_heap)
            if cur_idx in closed:
                continue
            closed.add(cur_idx)
            expansions += 1

            if cur_idx == g_idx:
                raw_voxels: list[tuple[int, int, int]] = []
                node = cur_idx
                while True:
                    cz, rem = divmod(node, stride_z)
                    cy, cx = divmod(rem, nx)
                    raw_voxels.append((cx, cy, cz))
                    if node == s_idx:
                        break
                    node = came_from[node]
                raw_voxels.reverse()
                simplified = self._simplify_path_3d(raw_voxels, strict_blocked)
                return [self.voxel_to_world(ix, iy, iz) for ix, iy, iz in simplified]

            cz, rem = divmod(cur_idx, stride_z)
            cy, cx = divmod(rem, nx)
            cur_in_inflation = bool(strict_blocked[cz, cy, cx])

            for dx, dy, dz, step_cost in self._neighbors_26:
                nx_ = cx + dx
                ny_ = cy + dy
                nz_ = cz + dz
                if nx_ < 0 or nx_ >= nx or ny_ < 0 or ny_ >= ny or nz_ < iz_min or nz_ > iz_max:
                    continue
                n_idx = nz_ * stride_z + ny_ * nx + nx_
                if n_idx in closed or occ[nz_, ny_, nx_]:
                    continue

                is_blocked = bool(strict_blocked[nz_, ny_, nx_])
                if is_blocked:
                    if not (start_in_inflation and cur_in_inflation):
                        continue
                    extra = 3.0
                else:
                    extra = alt_penalties[nz_]
                    # Prevent diagonal corner-cutting through blocked axis-aligned faces.
                    n_axes = (dx != 0) + (dy != 0) + (dz != 0)
                    if n_axes >= 2:
                        if dx != 0 and strict_blocked[cz, cy, nx_]:
                            continue
                        if dy != 0 and strict_blocked[cz, ny_, cx]:
                            continue
                        if dz != 0 and strict_blocked[nz_, cy, cx]:
                            continue

                tentative_g = cur_g + step_cost + extra
                if tentative_g < g_score.get(n_idx, float("inf")):
                    came_from[n_idx] = cur_idx
                    g_score[n_idx] = tentative_g
                    h = math.sqrt((gx - nx_) ** 2 + (gy - ny_) ** 2 + (gz - nz_) ** 2)
                    heapq.heappush(open_heap, (tentative_g + h, tentative_g, n_idx))

        return None

    def occupied_points_and_colors(self) -> tuple[np.ndarray, np.ndarray]:
        probs = self.probabilities()
        zs, ys, xs = np.nonzero(probs >= self.config.occ_threshold)
        if xs.size == 0:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.uint8),
            )
        wx = self.x_min + (xs.astype(np.float64) + 0.5) * self.resolution
        wy = self.y_min + (ys.astype(np.float64) + 0.5) * self.resolution
        wz = self.z_min + (zs.astype(np.float64) + 0.5) * self.resolution
        pts = np.column_stack([wx, wy, wz])

        counts = self.color_count[zs, ys, xs]
        colors = np.empty((xs.size, 3), dtype=np.uint8)
        has_rgb = counts > 0
        if np.any(has_rgb):
            avg = self.color_sum[zs[has_rgb], ys[has_rgb], xs[has_rgb]] / counts[has_rgb, None]
            colors[has_rgb] = np.clip(np.round(avg), 0, 255).astype(np.uint8)
        if np.any(~has_rgb):
            z_span = max(1e-3, self.nz * self.resolution)
            z_norm = np.clip((wz[~has_rgb] - self.z_min) / z_span, 0.0, 1.0)
            colors[~has_rgb, 0] = (90.0 + 145.0 * z_norm).astype(np.uint8)
            colors[~has_rgb, 1] = (140.0 + 60.0 * (1.0 - np.abs(2.0 * z_norm - 1.0))).astype(
                np.uint8
            )
            colors[~has_rgb, 2] = (220.0 - 140.0 * z_norm).astype(np.uint8)
        return pts, colors

    def export_ply(self, path: str | Path) -> Path:
        """Export occupied 3D voxels with fused RGB colors to an ASCII PLY file."""
        pts, colors = self.occupied_points_and_colors()
        return write_ply_xyz_rgb(path, pts, colors)

    def _world_to_canvas_xy(
        self,
        x: float,
        y: float,
        width_px: int,
        height_px: int,
    ) -> tuple[int, int]:
        scale_x = width_px / float(self.nx)
        scale_y = height_px / float(self.ny)
        gx = (float(x) - self.x_min) / self.resolution
        gy = (float(y) - self.y_min) / self.resolution
        px = int(round(gx * scale_x))
        py = int(round((self.ny - gy) * scale_y))
        return px, py

    def render_slice_map(
        self,
        drone_pos: np.ndarray | None = None,
        drone_yaw: float = 0.0,
        trail_world: Sequence[tuple[float, float]] = (),
        frontiers_3d: Sequence[FrontierCluster3D] = (),
        planned_path_3d: Sequence[tuple[float, float, float]] = (),
        robot_radius_xy_m: float | None = None,
        robot_radius_z_m: float | None = None,
        fov_deg: float = 70.0,
        size_px: int = 480,
        gt_trail_world: Sequence[tuple[float, float]] = (),
        gt_drone_pos: np.ndarray | None = None,
        loop_closure_segments: Sequence[tuple[tuple[float, float], tuple[float, float]]] = (),
        home_pos: tuple[float, float] | None = None,
        dynamic_obstacles: Sequence[tuple[float, float]] = (),
        lookahead_point: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Render top-down altitude-band voxel map + bottom XZ side cross-section."""
        cls = self.classification()
        inflated = self.inflated_obstacles(
            robot_radius_xy_m=robot_radius_xy_m,
            robot_radius_z_m=robot_radius_z_m,
        )
        cur_z = (
            float(drone_pos[2])
            if drone_pos is not None
            else float(self.config.default_cruise_z_m)
        )
        cur_y = float(drone_pos[1]) if drone_pos is not None else 0.0
        _, iy_cur, iz_cur = self.world_to_voxel(0.0, cur_y, cur_z)
        iz_cur = max(0, min(self.nz - 1, iz_cur))
        iy_cur = max(0, min(self.ny - 1, iy_cur))

        floor_skip = 1 if self.nz > 1 else 0
        iz_lo = max(floor_skip, iz_cur - 1)
        iz_hi = min(self.nz, max(iz_lo + 1, iz_cur + 2))
        occ = cls == 1
        free_band = np.any(cls[iz_lo:iz_hi] == 0, axis=0)
        inf_band = np.any(inflated[iz_lo:iz_hi], axis=0)
        occ_cur = np.any(occ[iz_lo:iz_hi], axis=0)
        occ_above = (
            np.any(occ[iz_hi:], axis=0) if iz_hi < self.nz else np.zeros((self.ny, self.nx), bool)
        )
        iz_below_start = floor_skip  # Skip floor layer iz == 0.
        occ_below = (
            np.any(occ[iz_below_start:iz_lo], axis=0)
            if iz_lo > iz_below_start
            else np.zeros((self.ny, self.nx), bool)
        )

        base = np.empty((self.ny, self.nx, 3), dtype=np.uint8)
        base[:, :] = (55, 60, 68)                           # unknown: dark slate
        base[free_band] = (235, 238, 242)                   # free at current alt: light gray
        base[free_band & inf_band] = (244, 214, 206)        # inflation halo: soft peach
        base[occ_below & (~occ_cur)] = (232, 168, 72)       # below drone (table/sill): amber
        base[occ_above & (~occ_cur)] = (102, 108, 198)      # above drone (lintel/shelf): indigo
        base[occ_cur] = (178, 42, 42)                       # current altitude obstacle: crimson

        side_h = max(110, int(round(size_px * 0.27)))
        top_h = max(120, int(size_px) - side_h)
        canvas_w = max(1, int(round(top_h * (self.nx / float(self.ny)))))
        top = cv2.resize(base[::-1, :, :], (canvas_w, top_h), interpolation=cv2.INTER_NEAREST)

        # 1m world grid on top-down map.
        x_max = self.x_min + self.nx * self.resolution
        y_max = self.y_min + self.ny * self.resolution
        for gx in range(int(math.ceil(self.x_min)), int(math.floor(x_max)) + 1):
            p0 = self._world_to_canvas_xy(gx, self.y_min, canvas_w, top_h)
            p1 = self._world_to_canvas_xy(gx, y_max, canvas_w, top_h)
            cv2.line(top, p0, p1, (105, 112, 122), 1)
        for gy in range(int(math.ceil(self.y_min)), int(math.floor(y_max)) + 1):
            p0 = self._world_to_canvas_xy(self.x_min, gy, canvas_w, top_h)
            p1 = self._world_to_canvas_xy(x_max, gy, canvas_w, top_h)
            cv2.line(top, p0, p1, (105, 112, 122), 1)

        if home_pos is not None:
            hp = self._world_to_canvas_xy(home_pos[0], home_pos[1], canvas_w, top_h)
            cv2.circle(top, hp, 10, (20, 175, 220), 2, cv2.LINE_AA)
            cv2.circle(top, hp, 7, (24, 150, 195), -1, cv2.LINE_AA)
            cv2.putText(
                top, "H", (hp[0] - 4, hp[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1
            )

        for (x0, y0), (x1, y1) in loop_closure_segments:
            p0 = self._world_to_canvas_xy(x0, y0, canvas_w, top_h)
            p1 = self._world_to_canvas_xy(x1, y1, canvas_w, top_h)
            cv2.line(top, p0, p1, (210, 50, 210), 2, cv2.LINE_AA)

        if len(gt_trail_world) >= 2:
            pts_gt = np.array(
                [self._world_to_canvas_xy(x, y, canvas_w, top_h) for x, y in gt_trail_world],
                dtype=np.int32,
            )
            cv2.polylines(top, [pts_gt], False, (45, 115, 230), 2, cv2.LINE_AA)

        if len(trail_world) >= 2:
            t_col = (235, 115, 25) if len(gt_trail_world) >= 2 else (45, 115, 230)
            pts_t = np.array(
                [self._world_to_canvas_xy(x, y, canvas_w, top_h) for x, y in trail_world],
                dtype=np.int32,
            )
            cv2.polylines(top, [pts_t], False, t_col, 2, cv2.LINE_AA)

        if len(planned_path_3d) >= 2:
            pts_p = np.array(
                [
                    self._world_to_canvas_xy(p[0], p[1], canvas_w, top_h)
                    for p in planned_path_3d
                ],
                dtype=np.int32,
            )
            cv2.polylines(top, [pts_p], False, (35, 185, 75), 2, cv2.LINE_AA)
            cv2.circle(top, tuple(pts_p[-1].tolist()), 4, (35, 185, 75), -1, cv2.LINE_AA)

        if lookahead_point is not None:
            lp = self._world_to_canvas_xy(
                lookahead_point[0], lookahead_point[1], canvas_w, top_h
            )
            cv2.circle(top, lp, 5, (20, 235, 190), 2, cv2.LINE_AA)
            cv2.circle(top, lp, 2, (20, 235, 190), -1, cv2.LINE_AA)

        for fc in frontiers_3d[:30]:
            fp = self._world_to_canvas_xy(
                fc.target_world[0], fc.target_world[1], canvas_w, top_h
            )
            cv2.circle(top, fp, 3, (20, 195, 220), -1, cv2.LINE_AA)

        for ox, oy in dynamic_obstacles:
            op = self._world_to_canvas_xy(ox, oy, canvas_w, top_h)
            cv2.rectangle(top, (op[0] - 5, op[1] - 5), (op[0] + 5, op[1] + 5), (218, 70, 200), -1)
            cv2.rectangle(top, (op[0] - 5, op[1] - 5), (op[0] + 5, op[1] + 5), (40, 20, 40), 1)

        if drone_pos is not None:
            dx, dy = float(drone_pos[0]), float(drone_pos[1])
            dp = self._world_to_canvas_xy(dx, dy, canvas_w, top_h)
            half_fov = math.radians(fov_deg * 0.5)
            cone_len = 1.4
            left_pt = self._world_to_canvas_xy(
                dx + cone_len * math.cos(drone_yaw + half_fov),
                dy + cone_len * math.sin(drone_yaw + half_fov),
                canvas_w,
                top_h,
            )
            right_pt = self._world_to_canvas_xy(
                dx + cone_len * math.cos(drone_yaw - half_fov),
                dy + cone_len * math.sin(drone_yaw - half_fov),
                canvas_w,
                top_h,
            )
            ov = top.copy()
            cv2.fillConvexPoly(ov, np.array([dp, left_pt, right_pt], np.int32), (255, 220, 80))
            top = cv2.addWeighted(ov, 0.22, top, 0.78, 0.0)
            tip = self._world_to_canvas_xy(
                dx + 0.35 * math.cos(drone_yaw),
                dy + 0.35 * math.sin(drone_yaw),
                canvas_w,
                top_h,
            )
            cv2.arrowedLine(top, dp, tip, (250, 200, 30), 2, tipLength=0.45)
            cv2.circle(top, dp, 5, (250, 200, 30), -1, cv2.LINE_AA)

        if gt_drone_pos is not None:
            gp = self._world_to_canvas_xy(
                float(gt_drone_pos[0]), float(gt_drone_pos[1]), canvas_w, top_h
            )
            cv2.circle(top, gp, 6, (45, 115, 230), 2, cv2.LINE_AA)

        # Tiny legend in top-left of XY map.
        cv2.putText(
            top,
            "Red=Level  Indigo=Above  Amber=Below",
            (8, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (245, 245, 248),
            1,
            cv2.LINE_AA,
        )

        # Bottom XZ side-elevation slice (y within +-0.25m of drone_pos[1]).
        y_half_vox = max(1, int(round(0.25 / self.resolution)))
        ys0 = max(0, iy_cur - y_half_vox)
        ys1 = min(self.ny, iy_cur + y_half_vox + 1)
        xz_free = np.any(cls[:, ys0:ys1, :] == 0, axis=1)
        xz_occ = np.any(occ[:, ys0:ys1, :], axis=1)
        side_base = np.empty((self.nz, self.nx, 3), dtype=np.uint8)
        side_base[:, :] = (46, 51, 58)
        side_base[xz_free] = (224, 229, 236)
        side_base[xz_occ] = (178, 42, 42)
        side = cv2.resize(
            side_base[::-1, :, :],
            (canvas_w, side_h),
            interpolation=cv2.INTER_NEAREST,
        )

        def _xz_to_px(x: float, z: float) -> tuple[int, int]:
            px = int(round(((float(x) - self.x_min) / (self.nx * self.resolution)) * canvas_w))
            py = int(
                round((1.0 - (float(z) - self.z_min) / (self.nz * self.resolution)) * side_h)
            )
            return px, py

        # 0.5m / 1.0m elevation guide lines.
        for gz_m in (0.5, 1.0, 1.5, 2.0):
            if self.z_min < gz_m < self.z_min + self.nz * self.resolution:
                py = _xz_to_px(0.0, gz_m)[1]
                cv2.line(side, (0, py), (canvas_w, py), (125, 132, 142), 1)

        if len(planned_path_3d) >= 2:
            pts_xz = np.array([_xz_to_px(p[0], p[2]) for p in planned_path_3d], dtype=np.int32)
            cv2.polylines(side, [pts_xz], False, (35, 195, 75), 2, cv2.LINE_AA)

        if drone_pos is not None:
            dp_xz = _xz_to_px(float(drone_pos[0]), float(drone_pos[2]))
            cv2.circle(side, dp_xz, 5, (250, 200, 30), -1, cv2.LINE_AA)
            cv2.circle(side, dp_xz, 5, (25, 25, 25), 1, cv2.LINE_AA)

        cv2.line(side, (0, 0), (canvas_w, 0), (28, 32, 38), 2)
        cv2.putText(
            side,
            f"XZ Side Slice (y={cur_y:+.2f}m, z={cur_z:.2f}m)",
            (8, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (235, 240, 245),
            1,
            cv2.LINE_AA,
        )
        return np.vstack([top, side])

    def render_isometric_3d(
        self,
        trail_world_3d: Sequence[tuple[float, float, float]] = (),
        home_pos: tuple[float, float, float] | None = None,
        width_px: int = 720,
        height_px: int = 540,
        room_x_bounds: tuple[float, float] | None = None,
        room_y_bounds: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Render a painter's-algorithm colored isometric 3D voxel snapshot."""
        img = np.full((height_px, width_px, 3), (30, 34, 42), dtype=np.uint8)
        pts, colors = self.occupied_points_and_colors()

        # Skip the two front-facing perimeter walls so the interior is clearly visible.
        if pts.shape[0] > 0:
            x_lo = (
                self.x_min + 0.35
                if room_x_bounds is None
                else float(room_x_bounds[0]) + 0.25
            )
            y_lo = (
                self.y_min + 0.35
                if room_y_bounds is None
                else float(room_y_bounds[0]) + 0.25
            )
            keep = ~((pts[:, 0] < x_lo) | (pts[:, 1] < y_lo))
            pts = pts[keep]
            colors = colors[keep]

        # Center coordinates around the room midpoint for clean isometric framing.
        cx_w = self.x_min + 0.5 * self.nx * self.resolution
        cy_w = self.y_min + 0.5 * self.ny * self.resolution
        cz_w = self.z_min + 0.5 * self.nz * self.resolution
        scale = min(width_px, height_px) * 0.115
        ox = width_px * 0.50
        oy = height_px * 0.56
        cos30 = math.cos(math.radians(30.0))
        sin30 = math.sin(math.radians(30.0))

        def _project(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            x = xyz[:, 0] - cx_w
            y = xyz[:, 1] - cy_w
            z = xyz[:, 2] - cz_w
            # Camera sits at front-left (-X, -Y, +Z), looking toward (+X, +Y, 0).
            px = ox + (x - y) * cos30 * scale
            py = oy - ((x + y) * sin30 + z * 1.15) * scale
            depth = (x + y) - 0.15 * z
            return px, py, depth

        if pts.shape[0] > 0:
            px, py, depth = _project(pts)
            order = np.argsort(-depth)  # Far to near painter's order.
            box_w = max(2, int(round(self.resolution * scale * 0.86)))
            box_h = max(2, int(round(self.resolution * scale * 0.92)))
            hw = box_w // 2
            hh = box_h // 2
            for idx in order:
                u = int(round(float(px[idx])))
                v = int(round(float(py[idx])))
                if u < -box_w or u >= width_px + box_w or v < -box_h or v >= height_px + box_h:
                    continue
                c = colors[idx]
                top_c = tuple(int(min(255, ch * 1.08)) for ch in c)
                side_c = tuple(int(ch * 0.72) for ch in c)
                cv2.rectangle(img, (u - hw, v - hh), (u + hw, v + hh), side_c, -1)
                cv2.rectangle(img, (u - hw, v - hh), (u + hw, v), top_c, -1)

        if home_pos is not None:
            hp_arr = np.array([home_pos], dtype=np.float64)
            hpx, hpy, _ = _project(hp_arr)
            hu, hv = int(round(float(hpx[0]))), int(round(float(hpy[0])))
            cv2.circle(img, (hu, hv), 8, (20, 195, 235), -1, cv2.LINE_AA)
            cv2.circle(img, (hu, hv), 11, (255, 255, 255), 2, cv2.LINE_AA)

        if len(trail_world_3d) >= 2:
            tr = np.asarray(trail_world_3d, dtype=np.float64)
            tpx, tpy, _ = _project(tr)
            poly = np.column_stack([np.round(tpx), np.round(tpy)]).astype(np.int32)
            cv2.polylines(img, [poly], False, (255, 165, 35), 3, cv2.LINE_AA)
            cv2.circle(img, tuple(poly[-1].tolist()), 5, (255, 225, 65), -1, cv2.LINE_AA)

        cv2.putText(
            img,
            f"3D Voxel Map ({self.occupied_voxel_count()} occ voxels @ {self.resolution:.2f}m)",
            (14, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (238, 242, 248),
            1,
            cv2.LINE_AA,
        )
        return img

    def save(
        self,
        path_prefix: str | Path,
        drone_pos: np.ndarray | None = None,
        drone_yaw: float = 0.0,
        trail_world: Sequence[tuple[float, float]] = (),
        trail_world_3d: Sequence[tuple[float, float, float]] = (),
        home_pos: tuple[float, float] | None = None,
        room_x_bounds: tuple[float, float] | None = None,
        room_y_bounds: tuple[float, float] | None = None,
        ply_path_override: str | Path | None = None,
    ) -> tuple[Path, Path, Path, Path]:
        """Save slice map PNG, isometric 3D PNG, colored PLY, and raw NPZ."""
        prefix = Path(path_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        png_path = prefix.with_suffix(".png")
        iso_path = prefix.with_name(f"{prefix.stem}_3d.png")
        npz_path = prefix.with_name(f"{prefix.stem}_voxels.npz")
        ply_path = (
            Path(ply_path_override)
            if ply_path_override is not None
            else prefix.with_name(f"{prefix.stem}_voxels.ply")
        )

        slice_rgb = self.render_slice_map(
            drone_pos=drone_pos,
            drone_yaw=drone_yaw,
            trail_world=trail_world,
            home_pos=home_pos,
        )
        cv2.imwrite(str(png_path), cv2.cvtColor(slice_rgb, cv2.COLOR_RGB2BGR))

        home_3d = None if home_pos is None else (home_pos[0], home_pos[1], 0.05)
        iso_rgb = self.render_isometric_3d(
            trail_world_3d=trail_world_3d,
            home_pos=home_3d,
            room_x_bounds=room_x_bounds,
            room_y_bounds=room_y_bounds,
        )
        cv2.imwrite(str(iso_path), cv2.cvtColor(iso_rgb, cv2.COLOR_RGB2BGR))

        self.export_ply(ply_path)
        np.savez_compressed(
            npz_path,
            log_odds=self.log_odds,
            color_sum=self.color_sum,
            color_count=self.color_count,
            x_bounds=np.array(self.config.x_bounds, dtype=np.float64),
            y_bounds=np.array(self.config.y_bounds, dtype=np.float64),
            z_bounds=np.array(self.config.z_bounds, dtype=np.float64),
            resolution_m=np.array([self.resolution], dtype=np.float64),
        )
        return png_path, iso_path, ply_path, npz_path
