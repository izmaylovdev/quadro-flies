"""Classical OpenCV ArUco marker detector and 3D world-space target tracker.

Zero ML: uses ``cv2.aruco.ArucoDetector`` (``DICT_4X4_50`` by default) and
back-projects each detected marker's center depth into world 3D coordinates
using the drone's estimated camera pose.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import cv2
import numpy as np

from quadro_flies.mapping.geometry import camera_to_world_rotation


@dataclass(frozen=True)
class ArucoDetection:
    """Single-frame ArUco marker sighting with estimated 3D world position."""

    marker_id: int
    center_px: tuple[float, float]
    corners_px: np.ndarray
    depth_m: float
    world_xyz: tuple[float, float, float]


@dataclass
class TrackedArucoTarget:
    """Multi-frame fused ArUco target sighting logged onto the mission map."""

    marker_id: int
    world_xyz: tuple[float, float, float]
    sightings: int
    first_seen_sec: float
    last_seen_sec: float
    best_depth_m: float


class ArucoTargetDetector:
    """Detects ArUco tags and aggregates outlier-resistant 3D target locations."""

    def __init__(
        self,
        dictionary_id: int = cv2.aruco.DICT_4X4_50,
        min_depth_m: float = 0.20,
        max_depth_m: float = 4.50,
    ) -> None:
        self.dictionary_id = int(dictionary_id)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        aruco_dict = cv2.aruco.getPredefinedDictionary(self.dictionary_id)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.minMarkerPerimeterRate = 0.02
        params.polygonalApproxAccuracyRate = 0.05
        self._detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        self._samples_xyz: dict[int, list[tuple[float, float, float]]] = {}
        self.tracked_targets: dict[int, TrackedArucoTarget] = {}

    def reset(self) -> None:
        """Clear accumulated target sightings."""
        self._samples_xyz.clear()
        self.tracked_targets.clear()

    def detect(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: np.ndarray,
        camera_pos: np.ndarray,
        camera_quat: np.ndarray,
        pitch_deg: float = 0.0,
        timestamp_sec: float = 0.0,
        target_ids: Collection[int] | None = None,
    ) -> list[ArucoDetection]:
        """Detect ArUco markers in ``rgb`` and estimate their 3D world positions."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
        corners_list, ids, _ = self._detector.detectMarkers(gray)
        if ids is None or len(ids) == 0:
            return []

        allowed = None if target_ids is None else {int(i) for i in target_ids}
        h, w = depth_m.shape[:2]
        k = np.asarray(intrinsics, dtype=np.float64)
        fx, fy = float(k[0, 0]), float(k[1, 1])
        cx, cy = float(k[0, 2]), float(k[1, 2])
        r_wc = camera_to_world_rotation(camera_quat, pitch_deg=pitch_deg)
        cam_p = np.asarray(camera_pos, dtype=np.float64).reshape(3)

        detections: list[ArucoDetection] = []
        for idx, raw_id in enumerate(ids.reshape(-1)):
            mid = int(raw_id)
            if allowed is not None and mid not in allowed:
                continue
            pts = np.asarray(corners_list[idx], dtype=np.float32).reshape(4, 2)
            cu = float(np.mean(pts[:, 0]))
            cv = float(np.mean(pts[:, 1]))
            ui = int(round(cu))
            vi = int(round(cv))
            if not (0 <= ui < w and 0 <= vi < h):
                continue

            x0, x1 = max(0, ui - 2), min(w, ui + 3)
            y0, y1 = max(0, vi - 2), min(h, vi + 3)
            patch = depth_m[y0:y1, x0:x1]
            valid = np.isfinite(patch) & (patch >= self.min_depth_m) & (patch <= self.max_depth_m)
            if not np.any(valid):
                continue
            dist_m = float(np.median(patch[valid]))

            # PyBullet pixel centers sit at (u + 0.5, v + 0.5).
            p_cam = np.array(
                [
                    (cu + 0.5 - cx) * dist_m / fx,
                    (cv + 0.5 - cy) * dist_m / fy,
                    dist_m,
                ],
                dtype=np.float64,
            )
            p_world = cam_p + r_wc @ p_cam
            w_xyz = (float(p_world[0]), float(p_world[1]), float(p_world[2]))
            detections.append(
                ArucoDetection(
                    marker_id=mid,
                    center_px=(cu, cv),
                    corners_px=pts,
                    depth_m=dist_m,
                    world_xyz=w_xyz,
                )
            )

            samples = self._samples_xyz.setdefault(mid, [])
            samples.append(w_xyz)
            med = np.median(np.asarray(samples, dtype=np.float64), axis=0)
            med_xyz = (float(med[0]), float(med[1]), float(med[2]))
            prev = self.tracked_targets.get(mid)
            if prev is None:
                self.tracked_targets[mid] = TrackedArucoTarget(
                    marker_id=mid,
                    world_xyz=med_xyz,
                    sightings=1,
                    first_seen_sec=float(timestamp_sec),
                    last_seen_sec=float(timestamp_sec),
                    best_depth_m=dist_m,
                )
            else:
                prev.world_xyz = med_xyz
                prev.sightings += 1
                prev.last_seen_sec = float(timestamp_sec)
                prev.best_depth_m = min(prev.best_depth_m, dist_m)

        return detections

    def confirmed_targets(self, min_sightings: int = 2) -> dict[int, TrackedArucoTarget]:
        """Return targets seen at least ``min_sightings`` times."""
        need = max(1, int(min_sightings))
        return {
            mid: tgt for mid, tgt in self.tracked_targets.items() if tgt.sightings >= need
        }


def render_aruco_overlay(
    rgb: np.ndarray,
    detections: Collection[ArucoDetection],
) -> np.ndarray:
    """Draw green bounding boxes, IDs, and distances over detected ArUco tags."""
    out = rgb.copy()
    for det in detections:
        poly = np.round(det.corners_px).astype(np.int32)
        cv2.polylines(out, [poly], True, (40, 235, 95), 2, cv2.LINE_AA)
        cu, cv = int(round(det.center_px[0])), int(round(det.center_px[1]))
        cv2.circle(out, (cu, cv), 3, (40, 235, 95), -1, cv2.LINE_AA)
        label = f"ID:{det.marker_id} {det.depth_m:.2f}m"
        tx = max(4, min(out.shape[1] - 90, int(np.min(poly[:, 0]))))
        ty = max(14, int(np.min(poly[:, 1])) - 6)
        cv2.putText(
            out, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 25, 18), 3, cv2.LINE_AA
        )
        cv2.putText(
            out, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 255, 120), 1, cv2.LINE_AA
        )
    return out
