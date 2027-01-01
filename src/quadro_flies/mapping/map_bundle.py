"""Persistent SLAM map bundles for save/reload and visual relocalization.

Stores:
- ``manifest.json``: layout metadata, room bounds, grid/voxel configs, camera
  extrinsics, and named room waypoints.
- ``grid_25d.npz``: 2.5D log-odds occupancy grid and elevation height map.
- ``voxel_3d.npz`` *(optional)*: 3D log-odds voxel grid and accumulated RGB.
- ``keyframes.npz``: CSR-packed ORB keyframe descriptors and 3D landmarks
  (strictly numeric arrays — never requires ``allow_pickle=True``).
- ``map_preview.png``: rendered map preview with named waypoint pins.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from quadro_flies.mapping.occupancy_grid import OccupancyGrid, OccupancyGridConfig
from quadro_flies.mapping.pose_graph import Pose2D
from quadro_flies.mapping.slam_frontend import SlamKeyframe
from quadro_flies.mapping.voxel_grid import VoxelGrid, VoxelGridConfig


@dataclass(frozen=True)
class NamedWaypoint:
    """Named room or inspection point inside a persistent map."""

    name: str
    xyz: tuple[float, float, float]
    yaw_deg: float = 0.0


DEFAULT_LAYOUT_WAYPOINTS: dict[str, tuple[NamedWaypoint, ...]] = {
    "apartment": (
        NamedWaypoint("home", (-2.4, -1.1, 1.0), 0.0),
        NamedWaypoint("living_room", (-1.6, -0.4, 1.0), 0.0),
        NamedWaypoint("hallway", (0.55, 0.0, 1.0), 0.0),
        NamedWaypoint("bedroom", (1.2, -1.35, 1.0), 0.0),
        NamedWaypoint("study", (1.2, 1.45, 1.0), 0.0),
    ),
    "default": (
        NamedWaypoint("home", (-1.2, 0.0, 1.0), 0.0),
        NamedWaypoint("center", (0.0, 0.0, 1.0), 0.0),
        NamedWaypoint("northeast", (1.4, 1.3, 1.0), 0.0),
        NamedWaypoint("southeast", (1.4, -1.3, 1.0), 0.0),
    ),
    "cluttered": (
        NamedWaypoint("home", (-1.6, -1.2, 1.0), 0.0),
        NamedWaypoint("northwest", (-1.5, 1.3, 1.0), 0.0),
        NamedWaypoint("southeast", (1.6, -1.4, 1.0), 0.0),
        NamedWaypoint("northeast", (1.6, 1.6, 1.0), 0.0),
    ),
    "furniture": (
        NamedWaypoint("home", (-1.6, 0.0, 1.0), 0.0),
        NamedWaypoint("west_room", (-1.4, 0.9, 1.0), 0.0),
        NamedWaypoint("east_room", (1.7, -1.1, 1.0), 0.0),
    ),
    "multilevel": (
        NamedWaypoint("home", (-2.0, -1.0, 1.0), 0.0),
        NamedWaypoint("west_low", (-1.5, -1.1, 0.70), 0.0),
        NamedWaypoint("east_low", (1.3, -0.4, 0.75), 0.0),
        NamedWaypoint("east_high", (1.3, 1.1, 1.45), 0.0),
    ),
}


@dataclass
class SavedKeyframe:
    """Compact ORB visual landmark entry stored inside a map bundle."""

    kf_id: int
    pose: Pose2D
    z_m: float
    orb_kp_xy: np.ndarray
    orb_desc: np.ndarray | None
    orb_pts3d_cam: np.ndarray
    orb_valid_3d: np.ndarray


def build_saved_keyframes_from_slam(
    keyframes: Sequence[SlamKeyframe],
) -> list[SavedKeyframe]:
    """Convert runtime :class:`SlamKeyframe` objects into serializable entries."""
    out: list[SavedKeyframe] = []
    for kf in keyframes:
        kp_xy = np.asarray(kf.orb_kp_xy, dtype=np.float32).reshape(-1, 2)
        pts3d = np.asarray(kf.orb_pts3d_cam, dtype=np.float64).reshape(-1, 3)
        valid = np.asarray(kf.orb_valid_3d, dtype=bool).reshape(-1)
        desc = (
            None
            if kf.orb_desc is None or len(kf.orb_desc) == 0
            else np.asarray(kf.orb_desc, dtype=np.uint8).copy()
        )
        out.append(
            SavedKeyframe(
                kf_id=int(kf.kf_id),
                pose=Pose2D(float(kf.pose.x), float(kf.pose.y), float(kf.pose.yaw)),
                z_m=float(kf.z_m),
                orb_kp_xy=kp_xy.copy(),
                orb_desc=desc,
                orb_pts3d_cam=pts3d.copy(),
                orb_valid_3d=valid.copy(),
            )
        )
    return out


def _grid_cfg_to_dict(cfg: OccupancyGridConfig) -> dict[str, Any]:
    raw = asdict(cfg)
    for key in ("x_bounds", "y_bounds", "z_band_m"):
        raw[key] = list(raw[key])
    return raw


def _grid_cfg_from_dict(data: dict[str, Any]) -> OccupancyGridConfig:
    parsed = dict(data)
    for key in ("x_bounds", "y_bounds", "z_band_m"):
        if key in parsed:
            parsed[key] = tuple(float(v) for v in parsed[key])
    return OccupancyGridConfig(**parsed)


def _voxel_cfg_to_dict(cfg: VoxelGridConfig) -> dict[str, Any]:
    raw = asdict(cfg)
    for key in ("x_bounds", "y_bounds", "z_bounds"):
        raw[key] = list(raw[key])
    return raw


def _voxel_cfg_from_dict(data: dict[str, Any]) -> VoxelGridConfig:
    parsed = dict(data)
    for key in ("x_bounds", "y_bounds", "z_bounds"):
        if key in parsed:
            parsed[key] = tuple(float(v) for v in parsed[key])
    return VoxelGridConfig(**parsed)


@dataclass
class SlamMapBundle:
    """Reusable persistent SLAM map containing geometry, voxels, ORB DB, and waypoints."""

    layout: str
    home_xyz: tuple[float, float, float]
    room_x_bounds: tuple[float, float]
    room_y_bounds: tuple[float, float]
    room_z_bounds: tuple[float, float]
    grid: OccupancyGrid
    voxel_grid: VoxelGrid | None
    keyframes: list[SavedKeyframe]
    named_waypoints: dict[str, NamedWaypoint]
    camera_offset_body: tuple[float, float, float] = (0.06, 0.0, 0.02)
    pitch_deg: float = 0.0

    def _render_preview(self) -> np.ndarray:
        home_xy = (float(self.home_xyz[0]), float(self.home_xyz[1]))
        if self.voxel_grid is not None:
            rgb = self.voxel_grid.render_slice_map(
                drone_pos=np.array(self.home_xyz, dtype=np.float64),
                drone_yaw=0.0,
                home_pos=home_xy,
                size_px=560,
            )
            map_h = int(round(560 * 0.68))
            x_min = self.voxel_grid.x_min
            y_min = self.voxel_grid.y_min
            span_x = self.voxel_grid.nx * self.voxel_grid.resolution
            span_y = self.voxel_grid.ny * self.voxel_grid.resolution
        else:
            rgb = self.grid.render_map(
                home_pos=home_xy,
                size_px=560,
            )
            map_h = rgb.shape[0]
            x_min = self.grid.x_min
            y_min = self.grid.y_min
            span_x = self.grid.nx * self.grid.resolution
            span_y = self.grid.ny * self.grid.resolution

        out = rgb.copy()
        canvas_w = out.shape[1]
        for wp in self.named_waypoints.values():
            px = int(round(((wp.xyz[0] - x_min) / span_x) * canvas_w))
            py = int(round((1.0 - (wp.xyz[1] - y_min) / span_y) * map_h))
            col = (20, 175, 220) if wp.name == "home" else (245, 165, 30)
            cv2.circle(out, (px, py), 6, col, -1, cv2.LINE_AA)
            cv2.circle(out, (px, py), 6, (25, 25, 25), 1, cv2.LINE_AA)
            cv2.putText(
                out,
                wp.name,
                (px + 8, py + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (20, 24, 30),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                out,
                wp.name,
                (px + 8, py + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (250, 250, 252),
                1,
                cv2.LINE_AA,
            )
        return out

    def save(self, bundle_dir: str | Path) -> Path:
        """Persist the full map bundle into ``bundle_dir``."""
        root = Path(bundle_dir)
        root.mkdir(parents=True, exist_ok=True)

        manifest = {
            "version": 1,
            "layout": self.layout,
            "home_xyz": [float(v) for v in self.home_xyz],
            "room_x_bounds": [float(v) for v in self.room_x_bounds],
            "room_y_bounds": [float(v) for v in self.room_y_bounds],
            "room_z_bounds": [float(v) for v in self.room_z_bounds],
            "grid_config": _grid_cfg_to_dict(self.grid.config),
            "has_voxel_grid": self.voxel_grid is not None,
            "voxel_config": (
                None if self.voxel_grid is None else _voxel_cfg_to_dict(self.voxel_grid.config)
            ),
            "camera_offset_body": [float(v) for v in self.camera_offset_body],
            "pitch_deg": float(self.pitch_deg),
            "named_waypoints": {
                name: {
                    "name": wp.name,
                    "xyz": [float(v) for v in wp.xyz],
                    "yaw_deg": float(wp.yaw_deg),
                }
                for name, wp in self.named_waypoints.items()
            },
            "num_keyframes": len(self.keyframes),
        }
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        np.savez_compressed(
            root / "grid_25d.npz",
            log_odds=np.asarray(self.grid.log_odds, dtype=np.float32),
            max_height_m=np.asarray(self.grid.max_height_m, dtype=np.float32),
            height_hits=np.asarray(self.grid.height_hits, dtype=np.uint16),
        )

        if self.voxel_grid is not None:
            np.savez_compressed(
                root / "voxel_3d.npz",
                log_odds=np.asarray(self.voxel_grid.log_odds, dtype=np.float32),
                color_sum=np.asarray(self.voxel_grid.color_sum, dtype=np.float32),
                color_count=np.asarray(self.voxel_grid.color_count, dtype=np.uint16),
            )

        # CSR-pack all keyframe ORB features without pickle.
        n_kf = len(self.keyframes)
        kf_ids = np.zeros((n_kf,), dtype=np.int32)
        poses_xyyaw = np.zeros((n_kf, 3), dtype=np.float64)
        z_arr = np.zeros((n_kf,), dtype=np.float64)
        offsets = np.zeros((n_kf + 1,), dtype=np.int32)

        kp_chunks: list[np.ndarray] = []
        desc_chunks: list[np.ndarray] = []
        pts3d_chunks: list[np.ndarray] = []
        valid_chunks: list[np.ndarray] = []
        cursor = 0
        for idx, kf in enumerate(self.keyframes):
            kf_ids[idx] = int(kf.kf_id)
            poses_xyyaw[idx] = (float(kf.pose.x), float(kf.pose.y), float(kf.pose.yaw))
            z_arr[idx] = float(kf.z_m)
            if kf.orb_desc is not None and len(kf.orb_desc) > 0:
                m = int(len(kf.orb_desc))
                kp_chunks.append(np.asarray(kf.orb_kp_xy, dtype=np.float32).reshape(m, 2))
                desc_chunks.append(np.asarray(kf.orb_desc, dtype=np.uint8).reshape(m, 32))
                pts3d_chunks.append(np.asarray(kf.orb_pts3d_cam, dtype=np.float64).reshape(m, 3))
                valid_chunks.append(np.asarray(kf.orb_valid_3d, dtype=bool).reshape(m))
                cursor += m
            offsets[idx + 1] = cursor

        if kp_chunks:
            orb_kp_xy = np.vstack(kp_chunks)
            orb_desc = np.vstack(desc_chunks)
            orb_pts3d_cam = np.vstack(pts3d_chunks)
            orb_valid_3d = np.concatenate(valid_chunks)
        else:
            orb_kp_xy = np.zeros((0, 2), dtype=np.float32)
            orb_desc = np.zeros((0, 32), dtype=np.uint8)
            orb_pts3d_cam = np.zeros((0, 3), dtype=np.float64)
            orb_valid_3d = np.zeros((0,), dtype=bool)

        np.savez_compressed(
            root / "keyframes.npz",
            kf_ids=kf_ids,
            poses_xyyaw=poses_xyyaw,
            z_m=z_arr,
            kf_orb_offsets=offsets,
            orb_kp_xy=orb_kp_xy,
            orb_desc=orb_desc,
            orb_pts3d_cam=orb_pts3d_cam,
            orb_valid_3d=orb_valid_3d,
        )

        preview_rgb = self._render_preview()
        cv2.imwrite(str(root / "map_preview.png"), cv2.cvtColor(preview_rgb, cv2.COLOR_RGB2BGR))
        return root

    @classmethod
    def load(cls, bundle_dir: str | Path) -> SlamMapBundle:
        """Load a previously saved :class:`SlamMapBundle` from ``bundle_dir``."""
        root = Path(bundle_dir)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))

        grid_cfg = _grid_cfg_from_dict(manifest["grid_config"])
        grid = OccupancyGrid(config=grid_cfg)
        with np.load(root / "grid_25d.npz", allow_pickle=False) as g_data:
            grid.log_odds = np.asarray(g_data["log_odds"], dtype=np.float32).copy()
            grid.max_height_m = np.asarray(g_data["max_height_m"], dtype=np.float32).copy()
            grid.height_hits = np.asarray(g_data["height_hits"], dtype=np.uint16).copy()

        voxel_grid: VoxelGrid | None = None
        voxel_path = root / "voxel_3d.npz"
        if manifest.get("has_voxel_grid") and manifest.get("voxel_config") and voxel_path.exists():
            voxel_cfg = _voxel_cfg_from_dict(manifest["voxel_config"])
            voxel_grid = VoxelGrid(config=voxel_cfg)
            with np.load(voxel_path, allow_pickle=False) as v_data:
                voxel_grid.log_odds = np.asarray(v_data["log_odds"], dtype=np.float32).copy()
                voxel_grid.color_sum = np.asarray(v_data["color_sum"], dtype=np.float32).copy()
                voxel_grid.color_count = np.asarray(v_data["color_count"], dtype=np.uint16).copy()

        keyframes: list[SavedKeyframe] = []
        with np.load(root / "keyframes.npz", allow_pickle=False) as k_data:
            kf_ids = np.asarray(k_data["kf_ids"], dtype=np.int32)
            poses_xyyaw = np.asarray(k_data["poses_xyyaw"], dtype=np.float64)
            z_arr = np.asarray(k_data["z_m"], dtype=np.float64)
            offsets = np.asarray(k_data["kf_orb_offsets"], dtype=np.int32)
            orb_kp_xy = np.asarray(k_data["orb_kp_xy"], dtype=np.float32)
            orb_desc = np.asarray(k_data["orb_desc"], dtype=np.uint8)
            orb_pts3d_cam = np.asarray(k_data["orb_pts3d_cam"], dtype=np.float64)
            orb_valid_3d = np.asarray(k_data["orb_valid_3d"], dtype=bool)
            for idx in range(len(kf_ids)):
                s = int(offsets[idx])
                e = int(offsets[idx + 1])
                if e > s:
                    kp_slice = orb_kp_xy[s:e].copy()
                    desc_slice: np.ndarray | None = orb_desc[s:e].copy()
                    pts_slice = orb_pts3d_cam[s:e].copy()
                    val_slice = orb_valid_3d[s:e].copy()
                else:
                    kp_slice = np.zeros((0, 2), dtype=np.float32)
                    desc_slice = None
                    pts_slice = np.zeros((0, 3), dtype=np.float64)
                    val_slice = np.zeros((0,), dtype=bool)
                keyframes.append(
                    SavedKeyframe(
                        kf_id=int(kf_ids[idx]),
                        pose=Pose2D(
                            float(poses_xyyaw[idx, 0]),
                            float(poses_xyyaw[idx, 1]),
                            float(poses_xyyaw[idx, 2]),
                        ),
                        z_m=float(z_arr[idx]),
                        orb_kp_xy=kp_slice,
                        orb_desc=desc_slice,
                        orb_pts3d_cam=pts_slice,
                        orb_valid_3d=val_slice,
                    )
                )

        named_waypoints: dict[str, NamedWaypoint] = {}
        for name, wp_data in manifest.get("named_waypoints", {}).items():
            xyz_list = wp_data["xyz"]
            named_waypoints[str(name)] = NamedWaypoint(
                name=str(wp_data["name"]),
                xyz=(float(xyz_list[0]), float(xyz_list[1]), float(xyz_list[2])),
                yaw_deg=float(wp_data.get("yaw_deg", 0.0)),
            )

        home_list = manifest["home_xyz"]
        rx = manifest["room_x_bounds"]
        ry = manifest["room_y_bounds"]
        rz = manifest["room_z_bounds"]
        cam_off = manifest.get("camera_offset_body", [0.06, 0.0, 0.02])

        return cls(
            layout=str(manifest["layout"]),
            home_xyz=(float(home_list[0]), float(home_list[1]), float(home_list[2])),
            room_x_bounds=(float(rx[0]), float(rx[1])),
            room_y_bounds=(float(ry[0]), float(ry[1])),
            room_z_bounds=(float(rz[0]), float(rz[1])),
            grid=grid,
            voxel_grid=voxel_grid,
            keyframes=keyframes,
            named_waypoints=named_waypoints,
            camera_offset_body=(float(cam_off[0]), float(cam_off[1]), float(cam_off[2])),
            pitch_deg=float(manifest.get("pitch_deg", 0.0)),
        )
