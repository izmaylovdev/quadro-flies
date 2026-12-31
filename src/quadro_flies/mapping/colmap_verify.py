"""End-to-end COLMAP 3D reconstruction verification using ``pycolmap`` (zero ML)."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from quadro_flies.mapping.colmap_eval import (
    ColmapCamera,
    ColmapImagePose,
    PoseComparisonMetrics,
    evaluate_poses_against_gt,
    load_colmap_cameras_txt,
    load_colmap_images_txt,
    render_trajectory_comparison,
    write_ply_xyz_rgb,
)
from quadro_flies.mapping.geometry import rotation_matrix_to_wxyz


@dataclass(frozen=True)
class ColmapVerifyConfig:
    """Configuration for automated ``pycolmap`` reconstruction verification."""

    mode: Literal["both", "sfm", "triangulate"] = "both"
    max_num_features: int = 4096
    sift_peak_threshold: float = 0.003
    structure_less_fallback: bool = False
    use_known_intrinsics: bool = True
    refine_intrinsics: bool = False
    use_gpu: bool = False
    room_x_bounds: tuple[float, float] = (-2.5, 2.5)
    room_y_bounds: tuple[float, float] = (-2.5, 2.5)


@dataclass(frozen=True)
class ReconstructionReport:
    """Metrics and artifact paths for a single COLMAP reconstruction run."""

    mode: str
    output_dir: Path
    ply_path: Path
    num_input_images: int
    num_registered_images: int
    num_points3d: int
    mean_reprojection_error_px: float
    mean_track_length: float
    pose_metrics: PoseComparisonMetrics | None
    elapsed_sec: float


@dataclass(frozen=True)
class ColmapVerifyResult:
    """Combined result returned by :func:`run_colmap_verification`."""

    dataset_dir: Path
    work_dir: Path
    triangulate: ReconstructionReport | None
    sfm: ReconstructionReport | None
    comparison_png: Path | None
    report_json: Path


def _import_pycolmap():
    try:
        import pycolmap
    except ImportError as exc:
        raise RuntimeError(
            "pycolmap is required for COLMAP verification; "
            "install with: pip install -e '.[colmap]'"
        ) from exc
    return pycolmap


def _extract_points_xyz_rgb(rec) -> tuple[np.ndarray, np.ndarray]:
    points = rec.points3D
    if not points:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.uint8),
        )
    xyz = np.array([pt.xyz for pt in points.values()], dtype=np.float64)
    rgb = np.array([pt.color for pt in points.values()], dtype=np.uint8)
    return xyz, rgb


def _extract_poses_from_reconstruction(rec) -> dict[str, ColmapImagePose]:
    poses: dict[str, ColmapImagePose] = {}
    for image_id, image in rec.images.items():
        if not image.has_pose:
            continue
        cfw_attr = image.cam_from_world
        cfw = cfw_attr() if callable(cfw_attr) else cfw_attr
        r_cw = np.asarray(cfw.rotation.matrix(), dtype=np.float64).reshape(3, 3)
        t_cw = np.asarray(cfw.translation, dtype=np.float64).reshape(3)
        q_wxyz = rotation_matrix_to_wxyz(r_cw)
        camera_center_w = -r_cw.T @ t_cw
        poses[str(image.name)] = ColmapImagePose(
            image_id=int(image_id),
            name=str(image.name),
            q_wxyz=q_wxyz,
            t_cw=t_cw,
            r_cw=r_cw,
            camera_center_w=camera_center_w,
        )
    return poses


def _write_gt_model_synced_to_db(
    database_path: Path,
    synced_dir: Path,
    gt_camera: ColmapCamera,
    gt_poses: dict[str, ColmapImagePose],
) -> None:
    """Write GT ``cameras.txt``, ``images.txt``, and empty ``points3D.txt`` with DB IDs."""
    synced_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(database_path)) as conn:
        rows = conn.execute(
            "SELECT image_id, name, camera_id FROM images ORDER BY image_id"
        ).fetchall()

    cam_ids = sorted({int(row[2]) for row in rows}) or [gt_camera.camera_id]
    params_str = " ".join(f"{v:.8f}" for v in gt_camera.params)
    cam_lines = [
        "# Camera list with one line of data per camera:",
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
        f"# Number of cameras: {len(cam_ids)}",
    ]
    for cid in cam_ids:
        cam_lines.append(
            f"{cid} {gt_camera.model} {gt_camera.width} {gt_camera.height} {params_str}"
        )
    (synced_dir / "cameras.txt").write_text("\n".join(cam_lines) + "\n", encoding="utf-8")

    img_lines = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
    ]
    matched = 0
    for image_id, name, camera_id in rows:
        pose = gt_poses.get(str(name))
        if pose is None:
            continue
        qw, qx, qy, qz = pose.q_wxyz
        tx, ty, tz = pose.t_cw
        img_lines.append(
            f"{int(image_id)} {qw:.8f} {qx:.8f} {qy:.8f} {qz:.8f} "
            f"{tx:.8f} {ty:.8f} {tz:.8f} {int(camera_id)} {name}"
        )
        img_lines.append("")
        matched += 1
    img_lines.insert(3, f"# Number of images: {matched}")
    (synced_dir / "images.txt").write_text("\n".join(img_lines) + "\n", encoding="utf-8")

    pt_lines = [
        "# 3D point list with one line of data per point:",
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)",
        "# Number of points: 0",
    ]
    (synced_dir / "points3D.txt").write_text("\n".join(pt_lines) + "\n", encoding="utf-8")


def _build_pipeline_options(
    pycolmap,
    refine_intrinsics: bool,
    use_gpu: bool,
    structure_less_fallback: bool = False,
):
    opts = pycolmap.IncrementalPipelineOptions()
    opts.ba_refine_focal_length = bool(refine_intrinsics)
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = False
    opts.ba_use_gpu = bool(use_gpu)
    opts.structure_less_registration_fallback = bool(structure_less_fallback)
    return opts


def _select_largest_model(maps):
    if isinstance(maps, dict):
        candidates = list(maps.values())
    else:
        candidates = list(maps)
    if not candidates:
        return None
    return max(candidates, key=lambda rec: (rec.num_reg_images(), rec.num_points3D()))


def _report_to_dict(report: ReconstructionReport | None) -> dict | None:
    if report is None:
        return None
    data: dict = {
        "mode": report.mode,
        "output_dir": str(report.output_dir),
        "ply_path": str(report.ply_path),
        "num_input_images": report.num_input_images,
        "num_registered_images": report.num_registered_images,
        "num_points3d": report.num_points3d,
        "mean_reprojection_error_px": report.mean_reprojection_error_px,
        "mean_track_length": report.mean_track_length,
        "elapsed_sec": report.elapsed_sec,
    }
    if report.pose_metrics is not None:
        pm = report.pose_metrics
        data["pose_metrics"] = {
            "num_gt_images": pm.num_gt_images,
            "num_registered": pm.num_registered,
            "registration_ratio": pm.registration_ratio,
            "sim3_scale": pm.sim3_scale,
            "ate_rmse_m": pm.ate_rmse_m,
            "ate_median_m": pm.ate_median_m,
            "ate_max_m": pm.ate_max_m,
            "rot_mean_deg": pm.rot_mean_deg,
            "rot_median_deg": pm.rot_median_deg,
            "rot_max_deg": pm.rot_max_deg,
        }
    return data


def run_colmap_verification(
    dataset_dir: str | Path,
    output_dir: str | Path | None = None,
    config: ColmapVerifyConfig | None = None,
) -> ColmapVerifyResult:
    """Run automated ``pycolmap`` SIFT extraction, matching, triangulation, and SfM."""
    pycolmap = _import_pycolmap()
    cfg = config or ColmapVerifyConfig()

    ds_dir = Path(dataset_dir)
    images_dir = ds_dir / "images"
    sparse_gt_dir = ds_dir / "sparse" / "0"
    cameras_txt = sparse_gt_dir / "cameras.txt"
    images_txt = sparse_gt_dir / "images.txt"

    if not images_dir.is_dir():
        raise FileNotFoundError(f"COLMAP images directory not found: {images_dir}")
    if not cameras_txt.is_file() or not images_txt.is_file():
        raise FileNotFoundError(
            f"Expected cameras.txt and images.txt under {sparse_gt_dir}"
        )

    gt_cameras = load_colmap_cameras_txt(cameras_txt)
    gt_camera = gt_cameras[min(gt_cameras)]
    gt_poses = load_colmap_images_txt(images_txt)
    num_input_images = len(gt_poses)

    work_dir = Path(output_dir) if output_dir is not None else ds_dir / "colmap_verify"
    work_dir.mkdir(parents=True, exist_ok=True)
    db_path = work_dir / "database.db"
    if db_path.exists():
        db_path.unlink()

    device = pycolmap.Device.auto if cfg.use_gpu else pycolmap.Device.cpu

    reader_opts = pycolmap.ImageReaderOptions()
    if cfg.use_known_intrinsics:
        reader_opts.camera_model = gt_camera.model
        reader_opts.camera_params = ",".join(f"{v:.6f}" for v in gt_camera.params)

    ext_opts = pycolmap.FeatureExtractionOptions()
    ext_opts.use_gpu = bool(cfg.use_gpu)
    ext_opts.sift.max_num_features = int(cfg.max_num_features)
    ext_opts.sift.peak_threshold = float(cfg.sift_peak_threshold)

    pycolmap.extract_features(
        database_path=str(db_path),
        image_path=str(images_dir),
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader_opts,
        extraction_options=ext_opts,
        device=device,
    )

    match_opts = pycolmap.FeatureMatchingOptions()
    match_opts.use_gpu = bool(cfg.use_gpu)
    pycolmap.match_exhaustive(
        database_path=str(db_path),
        matching_options=match_opts,
        device=device,
    )

    tri_report: ReconstructionReport | None = None
    sfm_report: ReconstructionReport | None = None
    comparison_png: Path | None = None

    # Mode A: Triangulate points using known ground-truth camera poses.
    if cfg.mode in ("triangulate", "both"):
        t0 = time.perf_counter()
        synced_dir = work_dir / "gt_synced"
        _write_gt_model_synced_to_db(db_path, synced_dir, gt_camera, gt_poses)
        gt_rec = pycolmap.Reconstruction(str(synced_dir))

        tri_out = work_dir / "triangulated"
        tri_out.mkdir(parents=True, exist_ok=True)
        tri_opts = _build_pipeline_options(
            pycolmap,
            refine_intrinsics=cfg.refine_intrinsics,
            use_gpu=cfg.use_gpu,
            structure_less_fallback=cfg.structure_less_fallback,
        )
        tri_rec = pycolmap.triangulate_points(
            reconstruction=gt_rec,
            database_path=str(db_path),
            image_path=str(images_dir),
            output_path=str(tri_out),
            clear_points=True,
            options=tri_opts,
            refine_intrinsics=bool(cfg.refine_intrinsics),
        )
        tri_rec.write_text(str(tri_out))
        pts_xyz, pts_rgb = _extract_points_xyz_rgb(tri_rec)
        tri_ply = write_ply_xyz_rgb(work_dir / "triangulated_cloud.ply", pts_xyz, pts_rgb)
        tri_reproj = (
            float(tri_rec.compute_mean_reprojection_error())
            if tri_rec.num_points3D() > 0
            else float("inf")
        )
        tri_track = (
            float(tri_rec.compute_mean_track_length())
            if tri_rec.num_points3D() > 0
            else 0.0
        )
        tri_report = ReconstructionReport(
            mode="triangulate",
            output_dir=tri_out,
            ply_path=tri_ply,
            num_input_images=num_input_images,
            num_registered_images=int(tri_rec.num_reg_images()),
            num_points3d=int(tri_rec.num_points3D()),
            mean_reprojection_error_px=tri_reproj,
            mean_track_length=tri_track,
            pose_metrics=None,
            elapsed_sec=time.perf_counter() - t0,
        )

    # Mode B: Full image-only incremental Structure-from-Motion.
    if cfg.mode in ("sfm", "both"):
        t0 = time.perf_counter()
        sfm_out = work_dir / "sfm"
        sfm_out.mkdir(parents=True, exist_ok=True)
        sfm_opts = _build_pipeline_options(
            pycolmap,
            refine_intrinsics=cfg.refine_intrinsics,
            use_gpu=cfg.use_gpu,
            structure_less_fallback=cfg.structure_less_fallback,
        )
        maps = pycolmap.incremental_mapping(
            database_path=str(db_path),
            image_path=str(images_dir),
            output_path=str(sfm_out),
            options=sfm_opts,
        )
        best = _select_largest_model(maps)
        if best is None:
            raise RuntimeError("COLMAP incremental_mapping produced no valid reconstructions.")

        best_dir = sfm_out / "best"
        best_dir.mkdir(parents=True, exist_ok=True)
        best.write_text(str(best_dir))

        est_poses = _extract_poses_from_reconstruction(best)
        pose_metrics, sim3 = evaluate_poses_against_gt(
            est_poses=est_poses,
            gt_poses=gt_poses,
            align_sim3=True,
        )

        pts_xyz, pts_rgb = _extract_points_xyz_rgb(best)
        if len(pts_xyz) > 0:
            pts_metric = sim3.scale * (pts_xyz @ sim3.rotation.T) + sim3.translation
        else:
            pts_metric = pts_xyz
        sfm_ply = write_ply_xyz_rgb(work_dir / "sfm_cloud.ply", pts_metric, pts_rgb)

        comparison_rgb = render_trajectory_comparison(
            metrics=pose_metrics,
            points_xyz=pts_metric,
            points_rgb=pts_rgb,
            x_bounds=(cfg.room_x_bounds[0] - 0.25, cfg.room_x_bounds[1] + 0.25),
            y_bounds=(cfg.room_y_bounds[0] - 0.25, cfg.room_y_bounds[1] + 0.25),
        )
        comparison_png = work_dir / "colmap_trajectory_comparison.png"
        cv2.imwrite(
            str(comparison_png),
            cv2.cvtColor(comparison_rgb, cv2.COLOR_RGB2BGR),
        )

        sfm_reproj = (
            float(best.compute_mean_reprojection_error())
            if best.num_points3D() > 0
            else float("inf")
        )
        sfm_track = (
            float(best.compute_mean_track_length())
            if best.num_points3D() > 0
            else 0.0
        )
        sfm_report = ReconstructionReport(
            mode="sfm",
            output_dir=best_dir,
            ply_path=sfm_ply,
            num_input_images=num_input_images,
            num_registered_images=int(best.num_reg_images()),
            num_points3d=int(best.num_points3D()),
            mean_reprojection_error_px=sfm_reproj,
            mean_track_length=sfm_track,
            pose_metrics=pose_metrics,
            elapsed_sec=time.perf_counter() - t0,
        )

    report_json = work_dir / "verify_report.json"
    payload = {
        "dataset_dir": str(ds_dir),
        "work_dir": str(work_dir),
        "triangulate": _report_to_dict(tri_report),
        "sfm": _report_to_dict(sfm_report),
        "comparison_png": str(comparison_png) if comparison_png is not None else None,
    }
    report_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return ColmapVerifyResult(
        dataset_dir=ds_dir,
        work_dir=work_dir,
        triangulate=tri_report,
        sfm=sfm_report,
        comparison_png=comparison_png,
        report_json=report_json,
    )
