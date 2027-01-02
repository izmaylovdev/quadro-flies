"""2D log-odds occupancy grid SLAM, frontier detection, and A* planning (zero ML)."""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pybullet as p

from quadro_flies.mapping.geometry import backproject_depth_to_world
from quadro_flies.sensors.pov_camera import CameraFrame


@dataclass(frozen=True)
class OccupancyGridConfig:
    """Parameters controlling 2D log-odds occupancy mapping."""

    x_bounds: tuple[float, float] = (-2.7, 2.7)
    y_bounds: tuple[float, float] = (-2.7, 2.7)
    resolution_m: float = 0.05
    z_band_m: tuple[float, float] = (0.20, 2.00)
    min_range_m: float = 0.15
    max_range_m: float = 4.5
    hit_log_odds: float = 0.85
    miss_log_odds: float = -0.35
    enable_dynamic_clearing: bool = False
    dynamic_clear_log_odds: float = -1.10
    log_odds_min: float = -4.0
    log_odds_max: float = 4.0
    free_threshold: float = 0.35
    occ_threshold: float = 0.65
    row_stride: int = 4
    col_stride: int = 4
    drone_clear_radius_m: float = 0.16
    enable_25d: bool = True
    floor_z_max_m: float = 0.14
    ceiling_z_min_m: float = 2.25
    max_flyover_height_m: float = 0.95
    vertical_clearance_m: float = 0.35
    default_cruise_z_m: float = 1.0
    max_flight_z_m: float = 1.85
    flyover_cost_weight: float = 0.45


@dataclass(frozen=True)
class FrontierCluster:
    """Connected boundary between known free space and unknown space."""

    centroid_world: tuple[float, float]
    target_world: tuple[float, float]
    target_cell: tuple[int, int]
    size_cells: int


def _bresenham(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    """Trace integer grid cells from ``(x0, y0)`` to ``(x1, y1)`` inclusive."""
    cells: list[tuple[int, int]] = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    x, y = x0, y0
    while True:
        cells.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    return cells


class OccupancyGrid:
    """Real-time 2D log-odds occupancy grid updated from onboard depth frames.

    Each cell stores log-odds ``L = log(p / (1 - p))`` so Bayesian updates are
    simple additions (``+hit_log_odds`` for obstacle endpoints, ``miss_log_odds``
    for rays passing through free air).
    """

    def __init__(self, config: OccupancyGridConfig | None = None) -> None:
        self.config = config or OccupancyGridConfig()
        x_min, x_max = self.config.x_bounds
        y_min, y_max = self.config.y_bounds
        self.resolution = float(self.config.resolution_m)
        self.nx = int(math.ceil((x_max - x_min) / self.resolution))
        self.ny = int(math.ceil((y_max - y_min) / self.resolution))
        self.x_min = float(x_min)
        self.y_min = float(y_min)
        self.log_odds = np.zeros((self.ny, self.nx), dtype=np.float32)
        self.max_height_m = np.full((self.ny, self.nx), np.nan, dtype=np.float32)
        self.height_hits = np.zeros((self.ny, self.nx), dtype=np.uint16)

    def reset(self) -> None:
        """Clear all cells back to unknown (log-odds = 0, probability = 0.5)."""
        self.log_odds.fill(0.0)
        self.max_height_m.fill(np.nan)
        self.height_hits.fill(0)

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        """Convert world XY meters to grid cell ``(ix, iy)``."""
        ix = int(math.floor((float(x) - self.x_min) / self.resolution))
        iy = int(math.floor((float(y) - self.y_min) / self.resolution))
        return ix, iy

    def cell_to_world(self, ix: int, iy: int) -> tuple[float, float]:
        """Convert grid cell ``(ix, iy)`` to world XY center in meters."""
        wx = self.x_min + (float(ix) + 0.5) * self.resolution
        wy = self.y_min + (float(iy) + 0.5) * self.resolution
        return wx, wy

    def in_bounds(self, ix: int, iy: int) -> bool:
        """Return True if ``(ix, iy)`` lies inside the grid."""
        return 0 <= ix < self.nx and 0 <= iy < self.ny

    def update(
        self,
        frame: CameraFrame,
        pitch_deg: float = 0.0,
        camera_pos: np.ndarray | None = None,
        camera_quat: np.ndarray | None = None,
    ) -> None:
        """Fuse one RGB-D :class:`CameraFrame` into the 2D occupancy grid.

        When ``camera_pos`` / ``camera_quat`` are supplied (e.g. from onboard
        visual odometry / SLAM), they override ``frame``'s simulator pose.
        """
        cfg = self.config
        eff_pos = frame.camera_pos if camera_pos is None else camera_pos
        eff_quat = frame.camera_quat if camera_quat is None else camera_quat
        pts_world, depths, _, _ = backproject_depth_to_world(
            depth_m=frame.depth_m,
            intrinsics=frame.intrinsics,
            camera_pos=eff_pos,
            camera_quat=eff_quat,
            pitch_deg=pitch_deg,
            row_stride=cfg.row_stride,
            col_stride=cfg.col_stride,
        )
        cam_x = float(eff_pos[0])
        cam_y = float(eff_pos[1])
        gx0, gy0 = self.world_to_cell(cam_x, cam_y)
        if cfg.enable_25d:
            valid_elev = (
                np.isfinite(depths) & (depths >= cfg.min_range_m) & (depths < cfg.max_range_m)
            )
            if np.any(valid_elev):
                pts_v = pts_world[valid_elev]
                self._update_elevation_world(pts_v[:, 0], pts_v[:, 1], pts_v[:, 2])
            z_min = cfg.max_flyover_height_m
            z_max = cfg.ceiling_z_min_m
        else:
            z_min, z_max = cfg.z_band_m
        lo_min = float(cfg.log_odds_min)
        lo_max = float(cfg.log_odds_max)
        hit_inc = float(cfg.hit_log_odds)
        miss_inc = float(cfg.miss_log_odds)
        dyn_clear_inc = min(miss_inc, float(cfg.dynamic_clear_log_odds))

        num_cols = pts_world.shape[1]
        for j in range(num_cols):
            col_pts = pts_world[:, j, :]
            col_d = depths[:, j]
            in_band = (
                np.isfinite(col_d)
                & (col_pts[:, 2] >= z_min)
                & (col_pts[:, 2] <= z_max)
                & (col_d >= cfg.min_range_m)
            )
            if not np.any(in_band):
                continue

            hit_mask = in_band & (col_d < cfg.max_range_m)
            if np.any(hit_mask):
                hit_indices = np.flatnonzero(hit_mask)
                best_idx = int(hit_indices[int(np.argmin(col_d[hit_indices]))])
                wx = float(col_pts[best_idx, 0])
                wy = float(col_pts[best_idx, 1])
                is_hit = True
            else:
                clear_indices = np.flatnonzero(in_band)
                mid_idx = int(clear_indices[len(clear_indices) // 2])
                dx = float(col_pts[mid_idx, 0]) - cam_x
                dy = float(col_pts[mid_idx, 1]) - cam_y
                horiz_norm = math.hypot(dx, dy)
                if horiz_norm < 1e-6:
                    continue
                scale = cfg.max_range_m / horiz_norm
                wx = cam_x + dx * scale
                wy = cam_y + dy * scale
                is_hit = False

            gx1, gy1 = self.world_to_cell(wx, wy)
            cells = _bresenham(gx0, gy0, gx1, gy1)
            if not cells:
                continue

            for cx, cy in cells[:-1]:
                if 0 <= cx < self.nx and 0 <= cy < self.ny:
                    cur_lo = float(self.log_odds[cy, cx])
                    if cfg.enable_dynamic_clearing and cur_lo > 0.0:
                        step_inc = dyn_clear_inc
                    else:
                        step_inc = miss_inc
                    new_lo = max(lo_min, min(lo_max, cur_lo + step_inc))
                    self.log_odds[cy, cx] = new_lo
                    if (
                        cfg.enable_dynamic_clearing
                        and cfg.enable_25d
                        and new_lo < 0.0
                        and math.isfinite(float(self.max_height_m[cy, cx]))
                        and float(self.max_height_m[cy, cx]) >= float(cfg.max_flyover_height_m)
                    ):
                        self.max_height_m[cy, cx] = np.float32(0.0)
                        self.height_hits[cy, cx] = 0

            ex, ey = cells[-1]
            if 0 <= ex < self.nx and 0 <= ey < self.ny:
                delta = hit_inc if is_hit else miss_inc
                val = float(self.log_odds[ey, ex]) + delta
                self.log_odds[ey, ex] = max(lo_min, min(lo_max, val))

        # Gently mark the drone's immediate footprint as free so planning starts cleanly.
        self._clear_footprint(gx0, gy0)

    def _update_elevation_world(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        zs: np.ndarray,
    ) -> None:
        """Update per-cell maximum surface elevation from world-frame 3D points."""
        cfg = self.config
        xs_f = np.asarray(xs, dtype=np.float64).reshape(-1)
        ys_f = np.asarray(ys, dtype=np.float64).reshape(-1)
        zs_f = np.asarray(zs, dtype=np.float64).reshape(-1)
        if xs_f.size == 0:
            return
        ix = np.floor((xs_f - self.x_min) / self.resolution).astype(np.int32)
        iy = np.floor((ys_f - self.y_min) / self.resolution).astype(np.int32)
        in_grid = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)

        elev = in_grid & (zs_f >= cfg.floor_z_max_m) & (zs_f <= cfg.ceiling_z_min_m)
        if np.any(elev):
            e_iy = iy[elev]
            e_ix = ix[elev]
            e_z = zs_f[elev].astype(np.float32)
            tmp = np.where(np.isnan(self.max_height_m), np.float32(-1.0), self.max_height_m)
            np.maximum.at(tmp, (e_iy, e_ix), e_z)
            self.max_height_m = np.where(tmp < 0.0, np.float32(np.nan), tmp).astype(np.float32)
            np.add.at(self.height_hits, (e_iy, e_ix), 1)

        flr = in_grid & (zs_f >= -0.10) & (zs_f < cfg.floor_z_max_m)
        if np.any(flr):
            f_iy = iy[flr]
            f_ix = ix[flr]
            unseen = np.isnan(self.max_height_m[f_iy, f_ix])
            if np.any(unseen):
                self.max_height_m[f_iy[unseen], f_ix[unseen]] = np.float32(0.0)

    def update_elevation_from_points(
        self,
        drone_x: float,
        drone_y: float,
        drone_yaw: float,
        elev_body_xyz: np.ndarray,
    ) -> None:
        """Transform keyframe body-frame elevation samples to world frame and fuse."""
        pts = np.asarray(elev_body_xyz, dtype=np.float64).reshape(-1, 3)
        if pts.shape[0] == 0:
            return
        cos_y = math.cos(drone_yaw)
        sin_y = math.sin(drone_yaw)
        wx = float(drone_x) + cos_y * pts[:, 0] - sin_y * pts[:, 1]
        wy = float(drone_y) + sin_y * pts[:, 0] + cos_y * pts[:, 1]
        self._update_elevation_world(wx, wy, pts[:, 2])

    def _clear_footprint(self, gx0: int, gy0: int) -> None:
        cfg = self.config
        lo_min = float(cfg.log_odds_min)
        clear_r_cells = max(1, int(math.ceil(cfg.drone_clear_radius_m / self.resolution)))
        r_sq = clear_r_cells * clear_r_cells
        for dy in range(-clear_r_cells, clear_r_cells + 1):
            iy = gy0 + dy
            if not (0 <= iy < self.ny):
                continue
            for dx in range(-clear_r_cells, clear_r_cells + 1):
                ix = gx0 + dx
                if not (0 <= ix < self.nx) or (dx * dx + dy * dy) > r_sq:
                    continue
                if self.log_odds[iy, ix] < 0.5:
                    self.log_odds[iy, ix] = max(lo_min, min(float(self.log_odds[iy, ix]), -0.8))

    def update_from_scan(
        self,
        drone_x: float,
        drone_y: float,
        drone_yaw: float,
        endpoints_body_xy: np.ndarray,
        is_hit: np.ndarray,
        camera_offset_xy: tuple[float, float] = (0.06, 0.0),
        weight: float = 1.0,
    ) -> None:
        """Raycast a compact local 2D scan into the grid at the given SE(2) pose."""
        pts = np.asarray(endpoints_body_xy, dtype=np.float64).reshape(-1, 2)
        hits = np.asarray(is_hit, dtype=bool).reshape(-1)
        if pts.shape[0] == 0:
            return
        cfg = self.config
        lo_min = float(cfg.log_odds_min)
        lo_max = float(cfg.log_odds_max)
        hit_inc = float(cfg.hit_log_odds) * float(weight)
        miss_inc = float(cfg.miss_log_odds) * float(weight)
        dyn_clear_inc = min(miss_inc, float(cfg.dynamic_clear_log_odds) * float(weight))

        cos_y = math.cos(drone_yaw)
        sin_y = math.sin(drone_yaw)
        ox, oy = camera_offset_xy
        cam_x = float(drone_x) + cos_y * ox - sin_y * oy
        cam_y = float(drone_y) + sin_y * ox + cos_y * oy
        gx0, gy0 = self.world_to_cell(cam_x, cam_y)

        for idx in range(pts.shape[0]):
            bx = float(pts[idx, 0])
            by = float(pts[idx, 1])
            wx = float(drone_x) + cos_y * bx - sin_y * by
            wy = float(drone_y) + sin_y * bx + cos_y * by
            gx1, gy1 = self.world_to_cell(wx, wy)
            cells = _bresenham(gx0, gy0, gx1, gy1)
            if not cells:
                continue
            for cx, cy in cells[:-1]:
                if 0 <= cx < self.nx and 0 <= cy < self.ny:
                    cur_lo = float(self.log_odds[cy, cx])
                    if cfg.enable_dynamic_clearing and cur_lo > 0.0:
                        step_inc = dyn_clear_inc
                    else:
                        step_inc = miss_inc
                    new_lo = max(lo_min, min(lo_max, cur_lo + step_inc))
                    self.log_odds[cy, cx] = new_lo
                    if (
                        cfg.enable_dynamic_clearing
                        and cfg.enable_25d
                        and new_lo < 0.0
                        and math.isfinite(float(self.max_height_m[cy, cx]))
                        and float(self.max_height_m[cy, cx]) >= float(cfg.max_flyover_height_m)
                    ):
                        self.max_height_m[cy, cx] = np.float32(0.0)
                        self.height_hits[cy, cx] = 0
            ex, ey = cells[-1]
            if 0 <= ex < self.nx and 0 <= ey < self.ny:
                delta = hit_inc if bool(hits[idx]) else miss_inc
                val = float(self.log_odds[ey, ex]) + delta
                self.log_odds[ey, ex] = max(lo_min, min(lo_max, val))

        self._clear_footprint(gx0, gy0)

    def rebuild_from_keyframes(
        self,
        keyframes: Sequence[object],
        weight: float = 2.0,
        camera_offset_xy: tuple[float, float] = (0.06, 0.0),
    ) -> None:
        """Reset and replay all SLAM keyframes at their pose-graph-optimized poses."""
        self.reset()
        for kf in keyframes:
            pose = kf.pose  # type: ignore[attr-defined]
            self.update_from_scan(
                drone_x=float(pose.x),
                drone_y=float(pose.y),
                drone_yaw=float(pose.yaw),
                endpoints_body_xy=kf.scan_body_xy,  # type: ignore[attr-defined]
                is_hit=kf.scan_is_hit,  # type: ignore[attr-defined]
                camera_offset_xy=camera_offset_xy,
                weight=weight,
            )
            elev_pts = getattr(kf, "elev_body_xyz", None)
            if self.config.enable_25d and elev_pts is not None and len(elev_pts) > 0:
                self.update_elevation_from_points(
                    drone_x=float(pose.x),
                    drone_y=float(pose.y),
                    drone_yaw=float(pose.yaw),
                    elev_body_xyz=elev_pts,
                )

    def probabilities(self) -> np.ndarray:
        """Return per-cell occupancy probability ``p in (0, 1)``."""
        return (1.0 / (1.0 + np.exp(-self.log_odds))).astype(np.float32)

    def classification(self) -> np.ndarray:
        """Classify cells as ``-1`` (unknown), ``0`` (free), or ``1`` (occupied)."""
        probs = self.probabilities()
        cls = np.full((self.ny, self.nx), -1, dtype=np.int8)
        cls[probs <= self.config.free_threshold] = 0
        cls[probs >= self.config.occ_threshold] = 1
        return cls

    def inflated_obstacles(self, robot_radius_m: float = 0.28) -> np.ndarray:
        """Return boolean mask of obstacles dilated by ``robot_radius_m`` (C-space)."""
        cls = self.classification()
        occ = (cls == 1).astype(np.uint8)
        radius_cells = max(1, int(math.ceil(robot_radius_m / self.resolution)))
        ksize = 2 * radius_cells + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        dilated = cv2.dilate(occ, kernel)
        return dilated > 0

    def low_obstacles_mask(self) -> np.ndarray:
        """Return boolean mask of observed fly-overable low furniture cells."""
        if not self.config.enable_25d:
            return np.zeros((self.ny, self.nx), dtype=bool)
        cls = self.classification()
        h = self.max_height_m
        return (
            (cls != 1)
            & (~np.isnan(h))
            & (h >= self.config.floor_z_max_m)
            & (h <= self.config.max_flyover_height_m)
        )

    def required_altitude_map(
        self,
        cruise_z_m: float | None = None,
        clearance_margin_m: float | None = None,
        dilation_radius_m: float = 0.42,
    ) -> np.ndarray:
        """Compute safe fly-over altitude per cell (dilating ONLY low obstacles)."""
        cfg = self.config
        cruise_z = float(cfg.default_cruise_z_m if cruise_z_m is None else cruise_z_m)
        if not cfg.enable_25d:
            return np.full((self.ny, self.nx), cruise_z, dtype=np.float32)
        clearance = float(
            cfg.vertical_clearance_m if clearance_margin_m is None else clearance_margin_m
        )
        low_mask = self.low_obstacles_mask()
        h_low = np.where(low_mask, self.max_height_m, np.float32(0.0)).astype(np.float32)
        radius_cells = max(1, int(math.ceil(dilation_radius_m / self.resolution)))
        ksize = 2 * radius_cells + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        dilated = cv2.dilate(h_low, kernel)
        return np.clip(
            np.maximum(cruise_z, dilated + clearance),
            cruise_z,
            float(cfg.max_flight_z_m),
        ).astype(np.float32)

    def required_altitude_at(
        self,
        x: float,
        y: float,
        cruise_z_m: float | None = None,
        clearance_margin_m: float | None = None,
        dilation_radius_m: float = 0.42,
    ) -> float:
        """Fast local-disk query for safe fly-over altitude at world ``(x, y)``."""
        cfg = self.config
        cruise_z = float(cfg.default_cruise_z_m if cruise_z_m is None else cruise_z_m)
        if not cfg.enable_25d:
            return cruise_z
        clearance = float(
            cfg.vertical_clearance_m if clearance_margin_m is None else clearance_margin_m
        )
        cx, cy = self.world_to_cell(x, y)
        r_cells = max(1, int(math.ceil(dilation_radius_m / self.resolution)))
        x0 = max(0, cx - r_cells)
        x1 = min(self.nx, cx + r_cells + 1)
        y0 = max(0, cy - r_cells)
        y1 = min(self.ny, cy + r_cells + 1)
        if x1 <= x0 or y1 <= y0:
            return cruise_z

        h_patch = self.max_height_m[y0:y1, x0:x1]
        cls_patch = self.classification()[y0:y1, x0:x1]
        ys_idx, xs_idx = np.ogrid[y0:y1, x0:x1]
        in_disk = (xs_idx - cx) ** 2 + (ys_idx - cy) ** 2 <= r_cells * r_cells
        low_patch = (
            in_disk
            & (cls_patch != 1)
            & (~np.isnan(h_patch))
            & (h_patch >= cfg.floor_z_max_m)
            & (h_patch <= cfg.max_flyover_height_m)
        )
        if not np.any(low_patch):
            return cruise_z
        h_max = float(np.max(h_patch[low_patch]))
        return float(np.clip(max(cruise_z, h_max + clearance), cruise_z, float(cfg.max_flight_z_m)))

    def find_frontiers(
        self,
        robot_radius_m: float = 0.28,
        min_cluster_cells: int = 4,
        room_x_bounds: tuple[float, float] | None = None,
        room_y_bounds: tuple[float, float] | None = None,
    ) -> list[FrontierCluster]:
        """Detect clusters of free cells adjacent to unknown space (Yamauchi 1997)."""
        cls = self.classification()
        inflated = self.inflated_obstacles(robot_radius_m=robot_radius_m)

        unknown = cls == -1
        adj_unknown = np.zeros_like(unknown, dtype=bool)
        adj_unknown[:-1, :] |= unknown[1:, :]
        adj_unknown[1:, :] |= unknown[:-1, :]
        adj_unknown[:, :-1] |= unknown[:, 1:]
        adj_unknown[:, 1:] |= unknown[:, :-1]

        frontier_mask = (cls == 0) & (~inflated) & adj_unknown
        if room_x_bounds is not None and room_y_bounds is not None:
            ix0, iy0 = self.world_to_cell(room_x_bounds[0], room_y_bounds[0])
            ix1, iy1 = self.world_to_cell(room_x_bounds[1], room_y_bounds[1])
            ix0 = max(0, ix0)
            iy0 = max(0, iy0)
            ix1 = min(self.nx - 1, ix1)
            iy1 = min(self.ny - 1, iy1)
            roi = np.zeros_like(frontier_mask, dtype=bool)
            roi[iy0 : iy1 + 1, ix0 : ix1 + 1] = True
            frontier_mask &= roi

        num_labels, labels = cv2.connectedComponents(
            frontier_mask.astype(np.uint8),
            connectivity=8,
        )
        clusters: list[FrontierCluster] = []
        for label_id in range(1, num_labels):
            ys, xs = np.nonzero(labels == label_id)
            size = int(xs.size)
            if size < min_cluster_cells:
                continue
            mean_x = float(np.mean(xs))
            mean_y = float(np.mean(ys))
            dists_sq = (xs.astype(np.float64) - mean_x) ** 2 + (
                ys.astype(np.float64) - mean_y
            ) ** 2
            best_i = int(np.argmin(dists_sq))
            tx = int(xs[best_i])
            ty = int(ys[best_i])
            centroid_w = (
                self.x_min + (mean_x + 0.5) * self.resolution,
                self.y_min + (mean_y + 0.5) * self.resolution,
            )
            clusters.append(
                FrontierCluster(
                    centroid_world=centroid_w,
                    target_world=self.cell_to_world(tx, ty),
                    target_cell=(tx, ty),
                    size_cells=size,
                )
            )
        clusters.sort(key=lambda c: c.size_cells, reverse=True)
        return clusters

    def _line_is_clear(
        self,
        c0: tuple[int, int],
        c1: tuple[int, int],
        blocked: np.ndarray,
    ) -> bool:
        for ix, iy in _bresenham(c0[0], c0[1], c1[0], c1[1]):
            if not self.in_bounds(ix, iy) or blocked[iy, ix]:
                return False
        return True

    def _simplify_path(
        self,
        cells: list[tuple[int, int]],
        blocked: np.ndarray,
    ) -> list[tuple[int, int]]:
        if len(cells) <= 2:
            return cells
        simplified: list[tuple[int, int]] = [cells[0]]
        idx = 0
        while idx < len(cells) - 1:
            next_idx = len(cells) - 1
            while next_idx > idx + 1:
                if self._line_is_clear(cells[idx], cells[next_idx], blocked):
                    break
                next_idx -= 1
            simplified.append(cells[next_idx])
            idx = next_idx
        return simplified

    def plan_path_astar(
        self,
        start_world: tuple[float, float],
        goal_world: tuple[float, float],
        robot_radius_m: float = 0.28,
        prefer_open_floor: bool = True,
    ) -> list[tuple[float, float]] | None:
        """Plan an 8-connected collision-free A* path in world XY coordinates."""
        cfg = self.config
        cls = self.classification()
        inflated = self.inflated_obstacles(robot_radius_m=robot_radius_m)
        occ = cls == 1
        strict_blocked = inflated | (cls != 0)
        low_obs = self.low_obstacles_mask() if (cfg.enable_25d and prefer_open_floor) else None

        sx, sy = self.world_to_cell(start_world[0], start_world[1])
        gx, gy = self.world_to_cell(goal_world[0], goal_world[1])
        if not self.in_bounds(sx, sy) or not self.in_bounds(gx, gy):
            return None
        if strict_blocked[gy, gx]:
            return None

        start_in_inflation = bool(strict_blocked[sy, sx])
        neighbors = (
            (1, 0, 1.0),
            (-1, 0, 1.0),
            (0, 1, 1.0),
            (0, -1, 1.0),
            (1, 1, math.sqrt(2.0)),
            (1, -1, math.sqrt(2.0)),
            (-1, 1, math.sqrt(2.0)),
            (-1, -1, math.sqrt(2.0)),
        )

        open_heap: list[tuple[float, float, int, int]] = []
        g_score: dict[tuple[int, int], float] = {(sx, sy): 0.0}
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        closed: set[tuple[int, int]] = set()

        def _h(ix: int, iy: int) -> float:
            return math.hypot(gx - ix, gy - iy)

        heapq.heappush(open_heap, (_h(sx, sy), 0.0, sx, sy))
        max_expansions = self.nx * self.ny
        expansions = 0

        while open_heap and expansions < max_expansions:
            _, cur_g, cx, cy = heapq.heappop(open_heap)
            cur = (cx, cy)
            if cur in closed:
                continue
            closed.add(cur)
            expansions += 1

            if cx == gx and cy == gy:
                raw_path: list[tuple[int, int]] = [cur]
                while cur in came_from:
                    cur = came_from[cur]
                    raw_path.append(cur)
                raw_path.reverse()
                simplified = self._simplify_path(raw_path, strict_blocked)
                return [self.cell_to_world(ix, iy) for ix, iy in simplified]

            cur_in_inflation = bool(strict_blocked[cy, cx])
            for dx, dy, step_cost in neighbors:
                nx_, ny_ = cx + dx, cy + dy
                if not self.in_bounds(nx_, ny_):
                    continue
                nxt = (nx_, ny_)
                if nxt in closed or occ[ny_, nx_]:
                    continue

                is_blocked = bool(strict_blocked[ny_, nx_])
                if is_blocked:
                    # Allow escaping only if we started inside an inflation halo.
                    if not (start_in_inflation and cur_in_inflation):
                        continue
                    extra_penalty = 3.0
                else:
                    extra_penalty = 0.0
                    if low_obs is not None and bool(low_obs[ny_, nx_]):
                        climb_needed = max(
                            0.0,
                            float(self.max_height_m[ny_, nx_])
                            + float(cfg.vertical_clearance_m)
                            - float(cfg.default_cruise_z_m),
                        )
                        extra_penalty = float(cfg.flyover_cost_weight) * (1.0 + climb_needed)

                # Prevent diagonal corner-cutting through occupied/inflated cells.
                if dx != 0 and dy != 0 and not is_blocked:
                    if strict_blocked[cy, nx_] or strict_blocked[ny_, cx]:
                        continue

                tentative_g = cur_g + step_cost + extra_penalty
                if tentative_g < g_score.get(nxt, float("inf")):
                    came_from[nxt] = cur
                    g_score[nxt] = tentative_g
                    heapq.heappush(
                        open_heap,
                        (tentative_g + _h(nx_, ny_), tentative_g, nx_, ny_),
                    )

        return None

    def coverage_ratio(
        self,
        room_x_bounds: tuple[float, float],
        room_y_bounds: tuple[float, float],
    ) -> float:
        """Return the fraction of interior room cells classified as known."""
        cls = self.classification()
        ix0, iy0 = self.world_to_cell(room_x_bounds[0], room_y_bounds[0])
        ix1, iy1 = self.world_to_cell(room_x_bounds[1], room_y_bounds[1])
        ix0 = max(0, ix0)
        iy0 = max(0, iy0)
        ix1 = min(self.nx - 1, ix1)
        iy1 = min(self.ny - 1, iy1)
        if ix1 < ix0 or iy1 < iy0:
            return 0.0
        roi = cls[iy0 : iy1 + 1, ix0 : ix1 + 1]
        return float(np.mean(roi != -1))

    def _world_to_canvas(
        self,
        x: float,
        y: float,
        width_px: int,
        height_px: int | None = None,
    ) -> tuple[int, int]:
        h_px = width_px if height_px is None else height_px
        scale_x = width_px / float(self.nx)
        scale_y = h_px / float(self.ny)
        gx = (float(x) - self.x_min) / self.resolution
        gy = (float(y) - self.y_min) / self.resolution
        px = int(round(gx * scale_x))
        py = int(round((self.ny - gy) * scale_y))
        return px, py

    def render_map(
        self,
        drone_pos: np.ndarray | None = None,
        drone_yaw: float = 0.0,
        trail_world: Sequence[tuple[float, float]] = (),
        frontiers: Sequence[FrontierCluster] = (),
        planned_path: Sequence[tuple[float, float]] = (),
        robot_radius_m: float = 0.28,
        fov_deg: float = 70.0,
        size_px: int = 480,
        gt_trail_world: Sequence[tuple[float, float]] = (),
        gt_drone_pos: np.ndarray | None = None,
        loop_closure_segments: Sequence[tuple[tuple[float, float], tuple[float, float]]] = (),
        home_pos: tuple[float, float] | None = None,
        dynamic_obstacles: Sequence[tuple[float, float]] = (),
        lookahead_point: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Render a top-down RGB visualization of the occupancy grid (+Y up)."""
        cls = self.classification()
        inflated = self.inflated_obstacles(robot_radius_m=robot_radius_m)
        low_obs = self.low_obstacles_mask()

        base = np.empty((self.ny, self.nx, 3), dtype=np.uint8)
        base[:, :] = (55, 60, 68)                         # unknown: dark slate
        base[cls == 0] = (235, 238, 242)                  # free: light gray
        base[(cls == 0) & inflated] = (244, 214, 206)     # inflation halo: soft peach

        if np.any(low_obs):
            h_safe = np.where(low_obs, self.max_height_m, np.float32(self.config.floor_z_max_m))
            h_norm = np.clip(
                (h_safe - self.config.floor_z_max_m)
                / max(1e-3, self.config.max_flyover_height_m - self.config.floor_z_max_m),
                0.0,
                1.0,
            )
            r_ch = (235.0 - 7.0 * h_norm).astype(np.uint8)
            g_ch = (198.0 - 76.0 * h_norm).astype(np.uint8)
            b_ch = (95.0 - 57.0 * h_norm).astype(np.uint8)
            base[low_obs, 0] = r_ch[low_obs]
            base[low_obs, 1] = g_ch[low_obs]
            base[low_obs, 2] = b_ch[low_obs]

        base[cls == 1] = (178, 42, 42)                    # full-height walls: crimson

        canvas_h = int(size_px)
        canvas_w = max(1, int(round(size_px * (self.nx / float(self.ny)))))
        canvas = cv2.resize(
            base[::-1, :, :],
            (canvas_w, canvas_h),
            interpolation=cv2.INTER_NEAREST,
        )

        # Draw subtle 1m world grid lines.
        x_max = self.x_min + self.nx * self.resolution
        y_max = self.y_min + self.ny * self.resolution
        for gx in range(int(math.ceil(self.x_min)), int(math.floor(x_max)) + 1):
            p0 = self._world_to_canvas(gx, self.y_min, canvas_w, canvas_h)
            p1 = self._world_to_canvas(gx, y_max, canvas_w, canvas_h)
            cv2.line(canvas, p0, p1, (105, 112, 122), 1)
        for gy in range(int(math.ceil(self.y_min)), int(math.floor(y_max)) + 1):
            p0 = self._world_to_canvas(self.x_min, gy, canvas_w, canvas_h)
            p1 = self._world_to_canvas(x_max, gy, canvas_w, canvas_h)
            cv2.line(canvas, p0, p1, (105, 112, 122), 1)

        # Home charging pad marker (cyan ring + H).
        if home_pos is not None:
            hp = self._world_to_canvas(home_pos[0], home_pos[1], canvas_w, canvas_h)
            cv2.circle(canvas, hp, 11, (20, 175, 220), 2, cv2.LINE_AA)
            cv2.circle(canvas, hp, 8, (24, 150, 195), -1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                "H",
                (hp[0] - 5, hp[1] + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # Loop-closure links (magenta).
        for (x0, y0), (x1, y1) in loop_closure_segments:
            p0 = self._world_to_canvas(x0, y0, canvas_w, canvas_h)
            p1 = self._world_to_canvas(x1, y1, canvas_w, canvas_h)
            cv2.line(canvas, p0, p1, (210, 50, 210), 2, cv2.LINE_AA)
            cv2.circle(canvas, p0, 3, (210, 50, 210), -1, cv2.LINE_AA)
            cv2.circle(canvas, p1, 3, (210, 50, 210), -1, cv2.LINE_AA)

        # Ground-truth trail (blue) when running SLAM/VO comparison mode.
        if len(gt_trail_world) >= 2:
            pts_gt = np.array(
                [self._world_to_canvas(x, y, canvas_w, canvas_h) for x, y in gt_trail_world],
                dtype=np.int32,
            )
            cv2.polylines(canvas, [pts_gt], False, (45, 115, 230), 2, cv2.LINE_AA)

        # Trajectory trail: orange in dual GT-vs-SLAM mode, blue in standalone GT mode.
        if len(trail_world) >= 2:
            trail_color = (235, 115, 25) if len(gt_trail_world) >= 2 else (45, 115, 230)
            pts = np.array(
                [self._world_to_canvas(x, y, canvas_w, canvas_h) for x, y in trail_world],
                dtype=np.int32,
            )
            cv2.polylines(canvas, [pts], False, trail_color, 2, cv2.LINE_AA)

        # Active A* / smooth spline planned path (green).
        if len(planned_path) >= 2:
            pts = np.array(
                [self._world_to_canvas(x, y, canvas_w, canvas_h) for x, y in planned_path],
                dtype=np.int32,
            )
            cv2.polylines(canvas, [pts], False, (35, 185, 75), 2, cv2.LINE_AA)
            cv2.circle(canvas, tuple(pts[-1].tolist()), 5, (35, 185, 75), -1, cv2.LINE_AA)

        # Lookahead pursuit "carrot" ring (cyan-green).
        if lookahead_point is not None:
            lp = self._world_to_canvas(
                lookahead_point[0], lookahead_point[1], canvas_w, canvas_h
            )
            cv2.circle(canvas, lp, 6, (20, 235, 190), 2, cv2.LINE_AA)
            cv2.circle(canvas, lp, 2, (20, 235, 190), -1, cv2.LINE_AA)

        # Frontier cluster targets (cyan dots).
        for cluster in frontiers:
            fp = self._world_to_canvas(
                cluster.target_world[0],
                cluster.target_world[1],
                canvas_w,
                canvas_h,
            )
            cv2.circle(canvas, fp, 4, (20, 195, 220), -1, cv2.LINE_AA)
            cv2.circle(canvas, fp, 5, (20, 80, 100), 1, cv2.LINE_AA)

        # Dynamic obstacle ground-truth markers (magenta squares).
        for ox, oy in dynamic_obstacles:
            op = self._world_to_canvas(ox, oy, canvas_w, canvas_h)
            cv2.rectangle(
                canvas, (op[0] - 6, op[1] - 6), (op[0] + 6, op[1] + 6), (218, 70, 200), -1
            )
            cv2.rectangle(
                canvas, (op[0] - 6, op[1] - 6), (op[0] + 6, op[1] + 6), (40, 20, 40), 1
            )

        # Drone pose + translucent FOV cone.
        if drone_pos is not None:
            dx = float(drone_pos[0])
            dy = float(drone_pos[1])
            dp = self._world_to_canvas(dx, dy, canvas_w, canvas_h)
            half_fov = math.radians(fov_deg * 0.5)
            cone_len = 1.6
            left_pt = self._world_to_canvas(
                dx + cone_len * math.cos(drone_yaw + half_fov),
                dy + cone_len * math.sin(drone_yaw + half_fov),
                canvas_w,
                canvas_h,
            )
            right_pt = self._world_to_canvas(
                dx + cone_len * math.cos(drone_yaw - half_fov),
                dy + cone_len * math.sin(drone_yaw - half_fov),
                canvas_w,
                canvas_h,
            )
            overlay = canvas.copy()
            triangle = np.array([dp, left_pt, right_pt], dtype=np.int32)
            cv2.fillConvexPoly(overlay, triangle, (255, 220, 80))
            canvas = cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0.0)

            tip = self._world_to_canvas(
                dx + 0.35 * math.cos(drone_yaw),
                dy + 0.35 * math.sin(drone_yaw),
                canvas_w,
                canvas_h,
            )
            cv2.arrowedLine(canvas, dp, tip, (250, 200, 30), 2, tipLength=0.45)
            cv2.circle(canvas, dp, 6, (250, 200, 30), -1, cv2.LINE_AA)
            cv2.circle(canvas, dp, 6, (30, 30, 30), 1, cv2.LINE_AA)

        # Optional ground-truth drone marker (blue ring) for visual drift inspection.
        if gt_drone_pos is not None:
            gp = self._world_to_canvas(
                float(gt_drone_pos[0]),
                float(gt_drone_pos[1]),
                canvas_w,
                canvas_h,
            )
            cv2.circle(canvas, gp, 7, (45, 115, 230), 2, cv2.LINE_AA)

        return canvas

    def save(
        self,
        path_prefix: str | Path,
        drone_pos: np.ndarray | None = None,
        drone_yaw: float = 0.0,
        trail_world: Sequence[tuple[float, float]] = (),
        home_pos: tuple[float, float] | None = None,
    ) -> tuple[Path, Path]:
        """Save rendered map ``<prefix>.png`` and raw log-odds/elevation ``<prefix>.npz``."""
        prefix = Path(path_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        png_path = prefix.with_suffix(".png")
        npz_path = prefix.with_suffix(".npz")

        rgb = self.render_map(
            drone_pos=drone_pos,
            drone_yaw=drone_yaw,
            trail_world=trail_world,
            home_pos=home_pos,
        )
        cv2.imwrite(str(png_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        np.savez_compressed(
            npz_path,
            log_odds=self.log_odds,
            max_height_m=self.max_height_m,
            x_bounds=np.array(self.config.x_bounds, dtype=np.float64),
            y_bounds=np.array(self.config.y_bounds, dtype=np.float64),
            resolution_m=np.array([self.resolution], dtype=np.float64),
        )
        return png_path, npz_path


def extract_horizontal_scan(
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    drone_z: float,
    camera_offset_body: tuple[float, float, float] = (0.06, 0.0, 0.02),
    pitch_deg: float = 0.0,
    config: OccupancyGridConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract compact 2D ray endpoints in the drone's horizontal body frame.

    Storing ``(endpoints_body_xy, is_hit)`` per keyframe (~60 rays, < 1 KB) lets
    :meth:`OccupancyGrid.rebuild_from_keyframes` redraw the entire map in a few
    milliseconds whenever a loop closure optimizes keyframe poses.
    """
    cfg = config or OccupancyGridConfig()
    h, w = depth_m.shape[:2]
    vs = np.arange(0, h, max(1, int(cfg.row_stride)), dtype=np.int32)
    us = np.arange(0, w, max(1, int(cfg.col_stride)), dtype=np.int32)
    sampled_depth = np.asarray(depth_m[np.ix_(vs, us)], dtype=np.float64)

    k = np.asarray(intrinsics, dtype=np.float64)
    fx = float(k[0, 0])
    fy = float(k[1, 1])
    cx = float(k[0, 2])
    cy = float(k[1, 2])

    uu, vv = np.meshgrid(us.astype(np.float64) + 0.5, vs.astype(np.float64) + 0.5)
    x_c = (uu - cx) * sampled_depth / fx
    y_c = (vv - cy) * sampled_depth / fy
    z_c = sampled_depth
    pts_cam = np.stack([x_c, y_c, z_c], axis=-1)

    pitch_rad = float(np.deg2rad(pitch_deg))
    right_b = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    down_b = np.array([math.sin(pitch_rad), 0.0, -math.cos(pitch_rad)], dtype=np.float64)
    fwd_b = np.array([math.cos(pitch_rad), 0.0, math.sin(pitch_rad)], dtype=np.float64)
    r_bc = np.column_stack([right_b, down_b, fwd_b])
    offset_b = np.array(camera_offset_body, dtype=np.float64)
    pts_body = pts_cam @ r_bc.T + offset_b

    cam_x = float(offset_b[0])
    cam_y = float(offset_b[1])
    if cfg.enable_25d:
        z_min = cfg.max_flyover_height_m
        z_max = cfg.ceiling_z_min_m
    else:
        z_min, z_max = cfg.z_band_m
    endpoints: list[tuple[float, float]] = []
    hits: list[bool] = []

    num_cols = pts_body.shape[1]
    for j in range(num_cols):
        col_pts = pts_body[:, j, :]
        col_d = sampled_depth[:, j]
        col_z_world = col_pts[:, 2] + float(drone_z)
        in_band = (
            np.isfinite(col_d)
            & (col_z_world >= z_min)
            & (col_z_world <= z_max)
            & (col_d >= cfg.min_range_m)
        )
        if not np.any(in_band):
            continue
        hit_mask = in_band & (col_d < cfg.max_range_m)
        if np.any(hit_mask):
            hit_indices = np.flatnonzero(hit_mask)
            best_idx = int(hit_indices[int(np.argmin(col_d[hit_indices]))])
            endpoints.append((float(col_pts[best_idx, 0]), float(col_pts[best_idx, 1])))
            hits.append(True)
        else:
            clear_indices = np.flatnonzero(in_band)
            mid_idx = int(clear_indices[len(clear_indices) // 2])
            dx = float(col_pts[mid_idx, 0]) - cam_x
            dy = float(col_pts[mid_idx, 1]) - cam_y
            horiz_norm = math.hypot(dx, dy)
            if horiz_norm < 1e-6:
                continue
            scale = cfg.max_range_m / horiz_norm
            endpoints.append((cam_x + dx * scale, cam_y + dy * scale))
            hits.append(False)

    if not endpoints:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=bool)
    return np.array(endpoints, dtype=np.float32), np.array(hits, dtype=bool)


def extract_elevation_points(
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    drone_z: float,
    camera_offset_body: tuple[float, float, float] = (0.06, 0.0, 0.02),
    pitch_deg: float = 0.0,
    config: OccupancyGridConfig | None = None,
    stride_scale: int = 2,
) -> np.ndarray:
    """Extract compact ``(M, 3)`` body-frame XY + world-Z elevation samples.

    Storing these alongside each SLAM keyframe lets
    :meth:`OccupancyGrid.rebuild_from_keyframes` restore aligned low-furniture
    heights after a loop-closure pose-graph optimization.
    """
    cfg = config or OccupancyGridConfig()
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
    pts_body = pts_cam @ r_bc.T + offset_b
    world_z = pts_body[..., 2] + float(drone_z)

    mask = (
        np.isfinite(sampled_depth)
        & (sampled_depth >= cfg.min_range_m)
        & (sampled_depth < cfg.max_range_m)
        & (world_z >= cfg.floor_z_max_m)
        & (world_z <= cfg.ceiling_z_min_m)
    )
    if not np.any(mask):
        return np.zeros((0, 3), dtype=np.float32)
    bx = pts_body[..., 0][mask]
    by = pts_body[..., 1][mask]
    wz = world_z[mask]
    return np.stack([bx, by, wz], axis=-1).astype(np.float32)


def yaw_from_quaternion(quat: np.ndarray) -> float:
    """Extract yaw angle (radians) from a PyBullet XYZW quaternion."""
    _, _, yaw = p.getEulerFromQuaternion(np.asarray(quat, dtype=np.float64))
    return float(yaw)
