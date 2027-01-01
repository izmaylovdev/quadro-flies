"""COLMAP 3D dataset exporter for simulated drone flights (zero ML)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from quadro_flies.mapping.geometry import (
    backproject_depth_to_world,
    camera_to_world_rotation,
    world_to_colmap_pose,
)
from quadro_flies.sensors.pov_camera import CameraFrame


@dataclass(frozen=True)
class ColmapExportConfig:
    """Keyframe baseline filtering and point-cloud export settings."""

    min_translation_m: float = 0.20
    min_rotation_deg: float = 12.0
    max_keyframes: int = 300
    export_points3d: bool = True
    point_voxel_m: float = 0.05
    point_stride: int = 6
    min_depth_m: float = 0.15
    max_depth_m: float = 4.5


@dataclass(frozen=True)
class ColmapExportSummary:
    """Paths and counts produced by :meth:`ColmapExporter.finalize`."""

    output_dir: Path
    num_keyframes: int
    num_points3d: int
    cameras_txt: Path
    images_txt: Path
    points3d_txt: Path
    ply_path: Path


@dataclass(frozen=True)
class _KeyframeRecord:
    image_id: int
    filename: str
    q_wxyz: np.ndarray
    t_cw: np.ndarray


class ColmapExporter:
    """Export camera keyframes, intrinsics, poses, and sparse points for COLMAP.

    Writes the exact text format expected by COLMAP's ``sparse/0/`` model:

    - ``images/frame_XXXXXX.png``
    - ``sparse/0/cameras.txt`` (``PINHOLE`` model)
    - ``sparse/0/images.txt`` (world-to-camera ``QW QX QY QZ TX TY TZ``)
    - ``sparse/0/points3D.txt`` (voxel-downsampled colored world points)
    - ``sparse_cloud.ply`` (standard ASCII PLY viewable in MeshLab / CloudCompare)
    """

    def __init__(
        self,
        output_dir: str | Path,
        config: ColmapExportConfig | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.config = config or ColmapExportConfig()
        self.images_dir = self.output_dir / "images"
        self.sparse_dir = self.output_dir / "sparse" / "0"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.sparse_dir.mkdir(parents=True, exist_ok=True)

        self._keyframes: list[_KeyframeRecord] = []
        self._last_pos: np.ndarray | None = None
        self._last_rot_wc: np.ndarray | None = None
        self._width: int | None = None
        self._height: int | None = None
        self._intrinsics: np.ndarray | None = None
        # Voxel key -> [sum_x, sum_y, sum_z, sum_r, sum_g, sum_b, count]
        self._voxels: dict[tuple[int, int, int], np.ndarray] = {}

    @property
    def num_keyframes(self) -> int:
        return len(self._keyframes)

    def _should_accept(self, pos: np.ndarray, rot_wc: np.ndarray) -> bool:
        if len(self._keyframes) >= self.config.max_keyframes:
            return False
        if self._last_pos is None or self._last_rot_wc is None:
            return True
        dist = float(np.linalg.norm(pos - self._last_pos))
        if dist >= self.config.min_translation_m:
            return True
        r_rel = self._last_rot_wc.T @ rot_wc
        cos_angle = float(np.clip((np.trace(r_rel) - 1.0) * 0.5, -1.0, 1.0))
        angle_deg = math.degrees(math.acos(cos_angle))
        return angle_deg >= self.config.min_rotation_deg

    def _accumulate_points(self, frame: CameraFrame, pitch_deg: float) -> None:
        cfg = self.config
        pts_world, depths, vs, us = backproject_depth_to_world(
            depth_m=frame.depth_m,
            intrinsics=frame.intrinsics,
            camera_pos=frame.camera_pos,
            camera_quat=frame.camera_quat,
            pitch_deg=pitch_deg,
            row_stride=cfg.point_stride,
            col_stride=cfg.point_stride,
        )
        rgb = frame.rgb[np.ix_(vs, us)]
        valid = (depths >= cfg.min_depth_m) & (depths < cfg.max_depth_m)
        if not np.any(valid):
            return
        sel_pts = pts_world[valid]
        sel_rgb = rgb[valid].astype(np.float64)
        voxel_size = float(cfg.point_voxel_m)
        keys = np.floor(sel_pts / voxel_size).astype(np.int64)
        for idx in range(sel_pts.shape[0]):
            key = (int(keys[idx, 0]), int(keys[idx, 1]), int(keys[idx, 2]))
            acc = self._voxels.get(key)
            if acc is None:
                self._voxels[key] = np.array(
                    [
                        sel_pts[idx, 0],
                        sel_pts[idx, 1],
                        sel_pts[idx, 2],
                        sel_rgb[idx, 0],
                        sel_rgb[idx, 1],
                        sel_rgb[idx, 2],
                        1.0,
                    ],
                    dtype=np.float64,
                )
            else:
                acc[0:3] += sel_pts[idx]
                acc[3:6] += sel_rgb[idx]
                acc[6] += 1.0

    def maybe_add_frame(self, frame: CameraFrame, pitch_deg: float = 0.0) -> bool:
        """Accept and save ``frame`` as a COLMAP keyframe if baseline is sufficient."""
        pos = np.asarray(frame.camera_pos, dtype=np.float64).reshape(3)
        rot_wc = camera_to_world_rotation(frame.camera_quat, pitch_deg=pitch_deg)
        if not self._should_accept(pos, rot_wc):
            return False

        if self._intrinsics is None:
            self._height, self._width = frame.rgb.shape[:2]
            self._intrinsics = np.asarray(frame.intrinsics, dtype=np.float64).copy()

        image_id = len(self._keyframes) + 1
        filename = f"frame_{image_id:06d}.png"
        cv2.imwrite(
            str(self.images_dir / filename),
            cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR),
        )

        q_wxyz, t_cw = world_to_colmap_pose(pos, frame.camera_quat, pitch_deg=pitch_deg)
        self._keyframes.append(
            _KeyframeRecord(
                image_id=image_id,
                filename=filename,
                q_wxyz=q_wxyz,
                t_cw=t_cw,
            )
        )
        self._last_pos = pos.copy()
        self._last_rot_wc = rot_wc.copy()

        if self.config.export_points3d:
            self._accumulate_points(frame, pitch_deg=pitch_deg)
        return True

    def finalize(self) -> ColmapExportSummary:
        """Write ``cameras.txt``, ``images.txt``, ``points3D.txt``, PLY, and README."""
        cameras_txt = self.sparse_dir / "cameras.txt"
        images_txt = self.sparse_dir / "images.txt"
        points3d_txt = self.sparse_dir / "points3D.txt"
        ply_path = self.output_dir / "sparse_cloud.ply"
        readme_path = self.output_dir / "README.txt"

        w = self._width or 240
        h = self._height or 180
        if self._intrinsics is not None:
            fx = float(self._intrinsics[0, 0])
            fy = float(self._intrinsics[1, 1])
            cx = float(self._intrinsics[0, 2])
            cy = float(self._intrinsics[1, 2])
        else:
            fx = fy = 120.0
            cx = w / 2.0
            cy = h / 2.0

        cam_lines = [
            "# Camera list with one line of data per camera:",
            "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
            "# Number of cameras: 1",
            f"1 PINHOLE {w} {h} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}",
        ]
        cameras_txt.write_text("\n".join(cam_lines) + "\n", encoding="utf-8")

        img_lines = [
            "# Image list with two lines of data per image:",
            "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
            "#   POINTS2D[] as (X, Y, POINT3D_ID)",
            f"# Number of images: {len(self._keyframes)}",
        ]
        for rec in self._keyframes:
            qw, qx, qy, qz = rec.q_wxyz
            tx, ty, tz = rec.t_cw
            img_lines.append(
                f"{rec.image_id} {qw:.8f} {qx:.8f} {qy:.8f} {qz:.8f} "
                f"{tx:.8f} {ty:.8f} {tz:.8f} 1 {rec.filename}"
            )
            img_lines.append("")
        images_txt.write_text("\n".join(img_lines) + "\n", encoding="utf-8")

        pt_rows: list[tuple[float, float, float, int, int, int]] = []
        for acc in self._voxels.values():
            cnt = acc[6]
            x, y, z = acc[0:3] / cnt
            r = int(np.clip(round(acc[3] / cnt), 0, 255))
            g = int(np.clip(round(acc[4] / cnt), 0, 255))
            b = int(np.clip(round(acc[5] / cnt), 0, 255))
            pt_rows.append((float(x), float(y), float(z), r, g, b))

        pt_lines = [
            "# 3D point list with one line of data per point:",
            "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)",
            f"# Number of points: {len(pt_rows)}",
        ]
        for idx, (x, y, z, r, g, b) in enumerate(pt_rows, start=1):
            pt_lines.append(f"{idx} {x:.6f} {y:.6f} {z:.6f} {r} {g} {b} 0.0")
        points3d_txt.write_text("\n".join(pt_lines) + "\n", encoding="utf-8")

        ply_lines = [
            "ply",
            "format ascii 1.0",
            f"element vertex {len(pt_rows)}",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "end_header",
        ]
        for x, y, z, r, g, b in pt_rows:
            ply_lines.append(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}")
        ply_path.write_text("\n".join(ply_lines) + "\n", encoding="utf-8")

        readme_text = "\n".join(
            [
                "COLMAP dataset exported by quadro-flies",
                "======================================",
                f"Keyframes: {len(self._keyframes)}",
                f"Sparse 3D points (depth back-projection): {len(pt_rows)}",
                "",
                "View the depth-projected point cloud immediately:",
                f"  Open {ply_path.name} in MeshLab, CloudCompare, or Blender.",
                "",
                "Recommended: Automated end-to-end verification with pycolmap:",
                f"  quadro-flies colmap-verify {self.output_dir}",
                "",
                "Option A: Full automatic COLMAP Structure-from-Motion (from images only):",
                f"  colmap automatic_reconstructor --workspace_path {self.output_dir} "
                f"--image_path {self.images_dir}",
                "",
                "Option B: Triangulate using the exported known camera poses:",
                f"  colmap feature_extractor --database_path {self.output_dir / 'database.db'} "
                f"--image_path {self.images_dir}",
                f"  colmap exhaustive_matcher --database_path {self.output_dir / 'database.db'}",
                f"  colmap point_triangulator --database_path {self.output_dir / 'database.db'} "
                f"--image_path {self.images_dir} --input_path {self.sparse_dir} "
                f"--output_path {self.output_dir / 'triangulated'}",
            ]
        )
        readme_path.write_text(readme_text + "\n", encoding="utf-8")

        return ColmapExportSummary(
            output_dir=self.output_dir,
            num_keyframes=len(self._keyframes),
            num_points3d=len(pt_rows),
            cameras_txt=cameras_txt,
            images_txt=images_txt,
            points3d_txt=points3d_txt,
            ply_path=ply_path,
        )
