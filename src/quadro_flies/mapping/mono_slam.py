"""Monocular visual SLAM from plain video: no depth sensor, IMU, or learned model.

Corners are followed from frame to frame with optical flow. Two views with enough sideways
motion start the map, every later frame is located against it, and keyframes add points and
refine everything with bundle adjustment. Revisited places are recognised by ORB descriptors.

One camera cannot measure size, so the map has the right shape but an arbitrary scale.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.spatial import cKDTree

from quadro_flies.mapping.bundle_adjust import bundle_adjust, project, refine_pose

INITIALIZING = "initializing"
TRACKING = "tracking"
LOST = "lost"

_ORB_OCTAVES = (0, 2, 4)
# Everything else a ``MonocularSlam`` holds belongs to the map piece it is working on.
_NOT_IN_PIECE = frozenset(
    ("config", "restarts", "_orb", "_matcher", "_focal_guess", "_scale", "_input_shape")
    + ("_job", "_pieces")
)
_BITS = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


@dataclass(frozen=True)
class MonoSlamConfig:
    """Tuning for monocular SLAM. Pixel values are at the working size."""

    working_size: int = 960         # longer side of the image
    max_tracks: int = 700
    min_corner_strength: float = 2e-4
    flow_check_px: float = 1.0
    inlier_px: float = 2.5
    min_tracked_points: int = 20
    init_min_motion_px: float = 12.0
    init_min_points: int = 60
    init_min_parallax_deg: float = 1.5
    min_parallax_deg: float = 1.0
    keyframe_min_gap: int = 3
    local_window: int = 7
    local_fixed: int = 12
    global_period: int = 10         # keyframes between whole-map refinements
    revisit_gap: int = 6            # keyframes before a place counts as revisited
    revisit_min_inliers: int = 25
    reuse_radius: float = 0.015     # how far off a known point may appear, in image widths
    restart_after: int = 30         # lost frames before a new map piece is started
    min_piece_keyframes: int = 6    # smaller pieces are thrown away
    refine_focal: bool = False      # for cameras without a real calibration
    background: bool = False        # refine the whole map without pausing live video


@dataclass(frozen=True)
class MonoSlamResult:
    """What one frame did."""

    state: str
    pose_cw: np.ndarray | None  # (4, 4) world-to-camera, if located
    tracked_points: int
    is_keyframe: bool


@dataclass
class _Keyframe:
    frame_index: int
    pose: np.ndarray        # (4, 4) world-to-camera
    uv: np.ndarray          # (N, 2)
    track: np.ndarray       # (N,)
    good: np.ndarray        # (N,) False once an observation proved wrong
    desc: np.ndarray = field(default_factory=lambda: np.zeros((0, 32), np.uint8))
    desc_track: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))


class _GrowingArray:
    """Append-only array with room to spare."""

    def __init__(self, width: int | None, dtype: type, fill: float = 0) -> None:
        self._shape = () if width is None else (width,)
        self._fill = fill
        self._data = np.full((1024, *self._shape), fill, dtype=dtype)
        self.size = 0

    def grow(self, count: int) -> np.ndarray:
        """Add ``count`` rows and return their indices."""
        while self.size + count > len(self._data):
            extra = np.full_like(self._data, self._fill)
            self._data = np.concatenate([self._data, extra])
        new = np.arange(self.size, self.size + count)
        self.size += count
        return new

    @property
    def view(self) -> np.ndarray:
        return self._data[: self.size]


@dataclass
class _GlobalJob:
    """A whole-map refinement working on a copy of the map."""

    last_keyframe: int
    poses: np.ndarray
    points: np.ndarray           # every map point when the copy was made
    used: np.ndarray             # indices of the points being refined
    merges: dict[int, int]       # duplicate point -> the point that replaces it
    args: tuple
    refine_focal: bool
    focal_guess: float
    iterations: int
    is_loop: bool
    result: object = None
    error: BaseException | None = None
    thread: threading.Thread | None = None

    def run(self) -> None:
        try:
            self.result = bundle_adjust(
                *self.args,
                iterations=self.iterations,
                refine_focal=self.refine_focal,
                focal_guess=self.focal_guess,
            )
        except BaseException as exc:  # re-raised on the tracking thread
            self.error = exc


class MonocularSlam:
    """Builds a sparse 3D map and the camera path from RGB frames."""

    def __init__(self, config: MonoSlamConfig | None = None) -> None:
        self.config = config or MonoSlamConfig()
        self._orb = cv2.ORB_create(nfeatures=2000)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self._k: np.ndarray | None = None
        self._focal_guess = 1.0
        self._scale = 1.0
        self._input_shape: tuple[int, int] | None = None
        self.restarts = 0
        self._pieces: list[dict] = []  # finished maps, each with its own place and scale
        self._job: _GlobalJob | None = None
        self._clear_map()

    def _clear_map(self) -> None:
        self._finish_job(discard=True)
        self.state = INITIALIZING
        self.keyframes: list[_Keyframe] = []
        self.loop_closures = 0
        self._points = _GrowingArray(3, np.float64)
        self._colors = _GrowingArray(3, np.uint8)
        self._alive = _GrowingArray(None, bool)
        self._looks = _GrowingArray(32 * len(_ORB_OCTAVES), np.uint8)  # latest descriptors
        self._track_point = _GrowingArray(None, np.int64, fill=-1)
        self._gray: np.ndarray | None = None
        self._uv = np.zeros((0, 2), np.float32)
        self._track = np.zeros(0, np.int64)
        self._birth = np.zeros(0, np.int64)
        self._pose = np.eye(4)
        self._velocity = np.eye(4)
        self._since_keyframe = 0
        self._keyframe_points = 0
        self._lost_frames = 0
        self._reloc_cursor = 0
        self._next_global = self.config.global_period
        self._path: list[tuple[int, np.ndarray]] = []  # nearest keyframe, pose relative to it

    # ---- results -------------------------------------------------------------------

    @property
    def points(self) -> np.ndarray:
        """``(N, 3)`` map points. World axes are the first camera's: right, down, forward."""
        return self._points.view[self._reliable()].copy()

    @property
    def colors(self) -> np.ndarray:
        """``(N, 3)`` uint8 RGB colour of each map point."""
        return self._colors.view[self._reliable()].copy()

    @property
    def point_count(self) -> int:
        """Number of map points, including ones not confirmed by a third view yet."""
        return int(np.count_nonzero(self._alive.view))

    def _reliable(self) -> np.ndarray:
        """Points seen from at least three keyframes, once there are enough keyframes."""
        alive = self._alive.view
        if len(self.keyframes) < 4:
            return alive.copy()
        _, pt, _ = self._observations(range(len(self.keyframes)))
        return alive & (np.bincount(pt, minlength=len(alive)) >= 3)

    @property
    def trajectory(self) -> np.ndarray:
        """``(N, 3)`` camera positions, one per located frame."""
        return np.array([-p[:3, :3].T @ p[:3, 3] for p in self.path_poses]).reshape(-1, 3)

    @property
    def path_poses(self) -> list[np.ndarray]:
        """World-to-camera pose of each located frame, after all refinements so far."""
        return [rel @ self.keyframes[kf].pose for kf, rel in self._path]

    @property
    def horizontal_fov_deg(self) -> float | None:
        """Field of view in use, which changes if the focal length is being refined."""
        if self._k is None or self._input_shape is None:
            return None
        width = self._input_shape[1] * self._scale
        return float(np.degrees(2.0 * np.arctan(width / 2.0 / self._k[0, 0])))

    @property
    def piece_count(self) -> int:
        """Number of separate maps, which have unrelated positions and scales."""
        return len(self._pieces) + (self.state != INITIALIZING)

    def show_largest_piece(self) -> None:
        """Make the piece that located the most frames the current map."""
        self._finish_job()
        if not self._pieces:
            return
        self._pieces.append(self._take_piece())
        sizes = [len(piece["_path"]) for piece in self._pieces]
        vars(self).update(self._pieces.pop(int(np.argmax(sizes))))

    def _take_piece(self) -> dict:
        return {name: value for name, value in vars(self).items() if name not in _NOT_IN_PIECE}

    def _start_new_piece(self) -> None:
        self._finish_job()
        if len(self.keyframes) >= self.config.min_piece_keyframes:
            self._pieces.append(self._take_piece())
        self.restarts += 1
        self._clear_map()

    def _resume_piece(self, small: np.ndarray, index: int) -> int:
        """Go back to the last piece if this frame shows a place in it."""
        unstarted, gray = self._take_piece(), self._gray
        vars(self).update(self._pieces.pop())
        self._gray = gray
        found = self._relocalize(small, index)
        if self.state != TRACKING:
            self._pieces.append(self._take_piece())
            vars(self).update(unstarted)
        return found

    def close(self) -> None:
        """Wait for background work to stop."""
        self._finish_job(discard=True)

    # ---- one frame -----------------------------------------------------------------

    def process(self, rgb: np.ndarray, intrinsics: np.ndarray, index: int = 0) -> MonoSlamResult:
        """Locate one frame, extending the map when needed.

        ``intrinsics`` follows ``CameraFrame``, with the first pixel's centre at (0.5, 0.5).
        """
        gray, small = self._prepare(rgb, intrinsics)
        if self._job is not None and (self._job.thread is None or not self._job.thread.is_alive()):
            self._finish_job()

        is_keyframe = False
        tracked = 0
        if self._gray is not None and self.state != LOST:
            self._follow_tracks(gray)
        self._gray = gray

        if self.state == INITIALIZING:
            if not self.keyframes or len(self._track) < max(
                self.config.init_min_points, 0.35 * self._keyframe_points
            ):
                self._start_reference(small, index)
            elif self._try_initialize(small, index):
                is_keyframe = True
                tracked = len(self._track)
            if self.state == INITIALIZING and self._pieces:
                tracked = self._resume_piece(small, index)
                is_keyframe = self.state == TRACKING
        elif self.state == TRACKING:
            tracked = self._locate()
            if tracked < self.config.min_tracked_points:
                self.state = LOST
                self._lost_frames = 0
            else:
                self._since_keyframe += 1
                if self._needs_keyframe(tracked):
                    self._add_keyframe(small, index)
                    is_keyframe = True
        if self.state == LOST:
            tracked = self._relocalize(small, index)
            is_keyframe = self.state == TRACKING
            if not is_keyframe:
                self._lost_frames += 1
                if self._lost_frames > self.config.restart_after:
                    self._start_new_piece()
                return MonoSlamResult(self.state, None, 0, False)

        if self.state != TRACKING:
            return MonoSlamResult(self.state, None, len(self._track), False)
        last = len(self.keyframes) - 1
        relative = self._pose @ np.linalg.inv(self.keyframes[last].pose)
        self._path.append((last, relative))
        return MonoSlamResult(self.state, self._pose.copy(), tracked, is_keyframe)

    def _prepare(self, rgb: np.ndarray, intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = rgb.shape[:2]
        if self._input_shape != (h, w):
            if self._input_shape is not None:
                self._pieces.clear()  # another image size means another camera mode
                self._clear_map()
            self._input_shape = (h, w)
            self._scale = min(1.0, self.config.working_size / max(h, w))
            k = np.asarray(intrinsics, dtype=np.float64).copy()
            k[:2] *= self._scale
            k[:2, 2] -= 0.5
            self._k = k
            self._focal_guess = float(k[0, 0])
        small = rgb
        if self._scale < 1.0:
            size = (round(w * self._scale), round(h * self._scale))
            small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), small

    def _follow_tracks(self, gray: np.ndarray) -> None:
        """Move every track to its place in the new frame and drop unreliable ones."""
        if len(self._track) == 0:
            return
        old = self._uv.reshape(-1, 1, 2)
        params = dict(
            winSize=(21, 21),
            maxLevel=4,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02),
        )
        new, ok, _ = cv2.calcOpticalFlowPyrLK(self._gray, gray, old, None, **params)
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(gray, self._gray, new, None, **params)
        drift = np.linalg.norm((back - old).reshape(-1, 2), axis=1)
        uv = new.reshape(-1, 2)
        h, w = self._gray.shape
        keep = (
            (ok.ravel() == 1)
            & (ok_back.ravel() == 1)
            & (drift < self.config.flow_check_px)
            & np.all((uv > 4) & (uv < (w - 5, h - 5)), axis=1)
        )
        self._uv = uv
        self._keep_tracks(keep)

    def _keep_tracks(self, keep: np.ndarray) -> None:
        self._uv, self._track, self._birth = self._uv[keep], self._track[keep], self._birth[keep]

    def _detect(self, room: int) -> np.ndarray:
        """Find evenly spread corners away from the current tracks."""
        gray = self._gray
        h, w = gray.shape
        distance = max(6, w // 70)
        mask = np.full((h, w), 255, np.uint8)
        for x, y in self._uv:
            cv2.circle(mask, (int(x), int(y)), distance, 0, -1)
        strength = cv2.cornerMinEigenVal(gray, 5)
        rows, cols = 4, 6
        quota = int(np.ceil(1.5 * self.config.max_tracks / (rows * cols)))
        found = []
        for r in range(rows):
            for c in range(cols):
                y0, y1 = h * r // rows, h * (r + 1) // rows
                x0, x1 = w * c // cols, w * (c + 1) // cols
                corners = cv2.goodFeaturesToTrack(
                    gray[y0:y1, x0:x1],
                    quota,
                    0.02,
                    distance,
                    mask=mask[y0:y1, x0:x1],
                    blockSize=5,
                )
                if corners is not None:
                    found.append(corners.reshape(-1, 2) + (x0, y0))
        if not found or room <= 0:
            return np.zeros((0, 2), np.float32)
        uv = np.concatenate(found).astype(np.float32)
        px = uv.astype(int)
        inside = np.all((uv > 8) & (uv < (w - 9, h - 9)), axis=1)
        value = strength[px[:, 1], px[:, 0]]
        uv, value = uv[inside], value[inside]
        uv = uv[value > self.config.min_corner_strength]
        value = value[value > self.config.min_corner_strength]
        if len(uv) == 0:
            return uv
        uv = uv[np.argsort(-value)[:room]]
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02)
        return cv2.cornerSubPix(gray, uv.reshape(-1, 1, 2), (3, 3), (-1, -1), criteria).reshape(
            -1, 2
        )

    def _top_up_tracks(self) -> None:
        uv = self._detect(self.config.max_tracks - len(self._track))
        new = self._track_point.grow(len(uv))
        self._uv = np.concatenate([self._uv, uv])
        self._track = np.concatenate([self._track, new])
        birth = np.full(len(uv), len(self.keyframes))
        self._birth = np.concatenate([self._birth, birth])

    def _describe(
        self, uv: np.ndarray, octaves: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ORB descriptors, and ``level * len(uv) + row`` for each one.

        ``level`` counts through ``octaves``, and ``row`` is the corner's place in ``uv``.
        """
        keypoints = [
            cv2.KeyPoint(float(x), float(y), 31.0 * 1.2**o, 0.0, 1.0, o, level * len(uv) + i)
            for level, o in enumerate(octaves)
            for i, (x, y) in enumerate(uv)
        ]
        if not keypoints:
            return np.zeros((0, 32), np.uint8), np.zeros(0, np.int64)
        keypoints, desc = self._orb.compute(self._gray, keypoints)
        if desc is None:
            return np.zeros((0, 32), np.uint8), np.zeros(0, np.int64)
        return desc, np.array([kp.class_id for kp in keypoints], dtype=np.int64)

    def _make_keyframe(self, index: int) -> _Keyframe:
        desc, place = self._describe(self._uv, _ORB_OCTAVES)
        row = place % max(len(self._uv), 1)
        self._remember_looks(desc, place, self._track)
        return _Keyframe(
            frame_index=index,
            pose=self._pose.copy(),
            uv=self._uv.astype(np.float64),
            track=self._track.copy(),
            good=np.ones(len(self._track), dtype=bool),
            desc=desc,
            desc_track=self._track[row],
        )

    # ---- starting the map ----------------------------------------------------------

    def _start_reference(self, small: np.ndarray, index: int) -> None:
        self.keyframes = []
        self._uv = np.zeros((0, 2), np.float32)
        self._track = np.zeros(0, np.int64)
        self._birth = np.zeros(0, np.int64)
        self._pose = np.eye(4)
        self._top_up_tracks()
        self._keyframe_points = len(self._track)
        if self._keyframe_points >= self.config.init_min_points:
            self.keyframes.append(self._make_keyframe(index))

    def _try_initialize(self, small: np.ndarray, index: int) -> bool:
        cfg = self.config
        ref = self.keyframes[0]
        row = np.searchsorted(ref.track, self._track)  # track numbers only ever increase
        a, b = ref.uv[row], self._uv.astype(np.float64)
        if np.median(np.linalg.norm(b - a, axis=1)) < cfg.init_min_motion_px:
            return False
        best = self._best_two_view(a, b)
        if best is None:
            return False
        pose, points, good = best
        depth = np.median(points[good, 2])
        pose[:3, 3] /= depth
        points = points / depth

        self._pose = pose
        agreeing = self._track[good]
        self._add_points(small, agreeing, points[good], b[good])
        self.keyframes.append(self._make_keyframe(index))
        self._optimize_local()
        alive = self._point_of(self._track) >= 0
        if np.count_nonzero(alive) < cfg.init_min_points:
            # Start over from this view instead of building on a bad pair.
            self._alive.view[:] = False
            self._track_point.view[:] = -1
            self._start_reference(small, index)
            return False
        # Tracks that disagree with the first pair would only bring errors along.
        # Refinement may have dropped tracks already, so go by track number.
        self._keep_tracks(alive & np.isin(self._track, agreeing))
        self._pose = self.keyframes[-1].pose.copy()
        self._velocity = np.eye(4)
        self.state = TRACKING
        self._top_up_after_keyframe()
        return True

    def _best_two_view(self, a: np.ndarray, b: np.ndarray):
        """Recover the motion between two views, or ``None`` if it is ambiguous."""
        k = self._k
        candidates: list[tuple[np.ndarray, np.ndarray]] = []
        essential, mask_e = cv2.findEssentialMat(a, b, k, cv2.RANSAC, 0.999, 1.0)
        if essential is not None and essential.shape[0] >= 3:
            r1, r2, t = cv2.decomposeEssentialMat(essential[:3])
            for r in (r1, r2):
                for sign in (1.0, -1.0):
                    candidates.append((r, sign * t.ravel()))
        # A flat wall or floor confuses the essential matrix, but suits a homography.
        homography, mask_h = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
        if homography is not None and mask_h.sum() > 0.8 * len(a):
            _, rots, trans, _ = cv2.decomposeHomographyMat(homography, k)
            for r, t in zip(rots, trans):
                norm = np.linalg.norm(t)
                if norm > 1e-6:
                    candidates.append((r, t.ravel() / norm))

        scored = []
        for r, t in candidates:
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = r, t
            points, good, angle = self._triangulate(np.eye(4), pose, a, b, max_error=1.5)
            scored.append((np.count_nonzero(good), pose, points, good, angle))
        if not scored:
            return None
        scored.sort(key=lambda item: -item[0])
        count, pose, points, good, angle = scored[0]
        if count < max(self.config.init_min_points, 0.6 * len(a)):
            return None
        if np.median(angle[good]) < self.config.init_min_parallax_deg:
            return None
        for other_count, other, *_ in scored[1:]:
            turn = np.degrees(cv2.norm(cv2.Rodrigues(other[:3, :3] @ pose[:3, :3].T)[0]))
            same = turn < 3.0 and other[:3, 3] @ pose[:3, 3] > 0.97
            if not same and other_count > 0.8 * count:
                return None
        return pose, points, good

    def _triangulate(
        self,
        pose_a: np.ndarray,
        pose_b: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
        max_error: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return points, a validity mask, and the angle between the two rays in degrees."""
        k = self._k
        hom = cv2.triangulatePoints(
            k @ pose_a[:3],
            k @ pose_b[:3],
            np.ascontiguousarray(a.T, dtype=np.float64),
            np.ascontiguousarray(b.T, dtype=np.float64),
        ).T
        w = np.where(np.abs(hom[:, 3]) < 1e-12, 1e-12, hom[:, 3])
        points = hom[:, :3] / w[:, None]
        cam_a = points @ pose_a[:3, :3].T + pose_a[:3, 3]
        cam_b = points @ pose_b[:3, :3].T + pose_b[:3, 3]
        ray_a = points + pose_a[:3, :3].T @ pose_a[:3, 3]
        ray_b = points + pose_b[:3, :3].T @ pose_b[:3, 3]
        cos = np.einsum("ij,ij->i", ray_a, ray_b) / np.maximum(
            np.linalg.norm(ray_a, axis=1) * np.linalg.norm(ray_b, axis=1), 1e-12
        )
        angle = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        good = (
            np.isfinite(points).all(axis=1)
            & (cam_a[:, 2] > 1e-3)
            & (cam_b[:, 2] > 1e-3)
            & (np.linalg.norm(project(cam_a, k) - a, axis=1) < max_error)
            & (np.linalg.norm(project(cam_b, k) - b, axis=1) < max_error)
        )
        return points, good, angle

    # ---- following the camera ------------------------------------------------------

    def _point_of(self, tracks: np.ndarray) -> np.ndarray:
        return self._track_point.view[tracks]

    def _locate(self) -> int:
        """Solve this frame's pose from tracked map points; return how many agree."""
        pt = self._point_of(self._track)
        rows = np.flatnonzero(pt >= 0)
        if len(rows) < self.config.min_tracked_points:
            return 0
        xyz = self._points.view[pt[rows]]
        uv = self._uv[rows].astype(np.float64)
        previous = self._pose
        pose, inliers = refine_pose(
            self._velocity @ previous, xyz, uv, self._k, self.config.inlier_px
        )
        if inliers.mean() < 0.6:
            pose, inliers = self._robust_pose(xyz, uv, pose, inliers)
        if np.count_nonzero(inliers) < max(self.config.min_tracked_points, 0.3 * len(rows)):
            return 0
        self._velocity = pose @ np.linalg.inv(previous)
        self._pose = pose
        keep = np.ones(len(self._track), dtype=bool)
        keep[rows[~inliers]] = False
        self._keep_tracks(keep)
        return int(np.count_nonzero(inliers))

    def _robust_pose(
        self,
        xyz: np.ndarray,
        uv: np.ndarray,
        pose: np.ndarray | None = None,
        inliers: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solve a pose from scratch, keeping ``pose`` if it already explains more points."""
        if pose is None or inliers is None:
            pose, inliers = np.eye(4), np.zeros(len(xyz), dtype=bool)
        if len(xyz) < 8:
            return pose, inliers
        ok, rvec, tvec, _ = cv2.solvePnPRansac(
            xyz,
            uv,
            self._k,
            None,
            iterationsCount=300,
            reprojectionError=2.0 * self.config.inlier_px,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok:
            return pose, inliers
        guess = np.eye(4)
        guess[:3, :3] = cv2.Rodrigues(rvec)[0]
        guess[:3, 3] = tvec.ravel()
        refined, mask = refine_pose(guess, xyz, uv, self._k, self.config.inlier_px)
        return (refined, mask) if mask.sum() > inliers.sum() else (pose, inliers)

    def _needs_keyframe(self, tracked: int) -> bool:
        cfg = self.config
        if self._since_keyframe < cfg.keyframe_min_gap:
            return False
        if tracked < 0.7 * self._keyframe_points or tracked < 3 * cfg.min_tracked_points:
            return self._moved_px() > 4.0
        return self._moved_px() > 0.05 * self._gray.shape[1]

    def _moved_px(self) -> float:
        """Median image motion of the tracks since the last keyframe."""
        last = self.keyframes[-1]
        _, i, j = np.intersect1d(last.track, self._track, return_indices=True)
        if len(i) == 0:
            return np.inf
        return float(np.median(np.linalg.norm(last.uv[i] - self._uv[j], axis=1)))

    # ---- growing the map -----------------------------------------------------------

    def _add_points(
        self, small: np.ndarray, tracks: np.ndarray, xyz: np.ndarray, uv: np.ndarray
    ) -> None:
        new = self._points.grow(len(tracks))
        self._colors.grow(len(tracks))
        self._alive.grow(len(tracks))
        self._looks.grow(len(tracks))
        px = np.round(uv).astype(int)
        self._points.view[new] = xyz
        self._colors.view[new] = small[px[:, 1], px[:, 0]]
        self._alive.view[new] = True
        self._track_point.view[tracks] = new

    def _add_keyframe(self, small: np.ndarray, index: int) -> None:
        self._triangulate_waiting(small)
        self.keyframes.append(self._make_keyframe(index))
        revisit = self._find_revisit()
        needs_global = False
        if revisit is not None:
            merges, gap_px = revisit
            if gap_px < 2.0 * self.config.inlier_px:
                self._merge(merges)
            elif self._job is None:
                self._start_global(merges)
                needs_global = True
        self._optimize_local()
        if not needs_global and self._job is None and len(self.keyframes) >= self._next_global:
            self._start_global({})
        if self._job is not None and self._job.thread is None:
            self._finish_job()
        self._pose = self.keyframes[-1].pose.copy()
        self._top_up_after_keyframe()

    def _top_up_after_keyframe(self) -> None:
        """Start new tracks and record them in the newest keyframe."""
        before = len(self._track)
        last = self.keyframes[-1]
        self._top_up_tracks()
        self._birth[before:] = len(self.keyframes) - 1
        last.uv = np.concatenate([last.uv, self._uv[before:].astype(np.float64)])
        last.track = np.concatenate([last.track, self._track[before:]])
        last.good = np.concatenate([last.good, np.ones(len(self._track) - before, dtype=bool)])
        desc, place = self._describe(self._uv[before:], _ORB_OCTAVES)
        row = place % max(len(self._track) - before, 1)
        last.desc = np.concatenate([last.desc, desc])
        last.desc_track = np.concatenate([last.desc_track, self._track[before:][row]])
        self._reuse_points()
        self._keyframe_points = int(np.count_nonzero(self._point_of(self._track) >= 0))
        self._since_keyframe = 0

    def _triangulate_waiting(self, small: np.ndarray) -> None:
        """Turn tracks seen from two different enough places into map points."""
        waiting = np.flatnonzero(self._point_of(self._track) < 0)
        wrong = np.zeros(len(self._track), dtype=bool)
        for kf_id in np.unique(self._birth[waiting]):
            rows = waiting[self._birth[waiting] == kf_id]
            first = self.keyframes[kf_id]
            _, i, j = np.intersect1d(first.track, self._track[rows], return_indices=True)
            if len(i) == 0:
                continue
            rows = rows[j]
            b = self._uv[rows].astype(np.float64)
            xyz, good, angle = self._triangulate(first.pose, self._pose, first.uv[i], b, 2.0)
            wide = angle > self.config.min_parallax_deg
            add = good & wide
            self._add_points(small, self._track[rows[add]], xyz[add], b[add])
            # With this much parallax, a mismatch is a bad track, not a distant point.
            wrong[rows[wide & ~good]] = True
        self._keep_tracks(~wrong)

    def _observations(self, kf_ids) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return keyframe, point, and pixel of every valid observation in ``kf_ids``."""
        cams, pts, uvs = [], [], []
        for kf_id in kf_ids:
            kf = self.keyframes[kf_id]
            pt = self._point_of(kf.track)
            ok = (pt >= 0) & kf.good
            cams.append(np.full(np.count_nonzero(ok), kf_id))
            pts.append(pt[ok])
            uvs.append(kf.uv[ok])
        if not cams:
            return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2))
        return np.concatenate(cams), np.concatenate(pts), np.concatenate(uvs)

    def _optimize_local(self) -> None:
        """Refine the newest keyframes and the points they see."""
        count = len(self.keyframes)
        window = np.arange(max(0, count - self.config.local_window), count)
        _, local_pts, _ = self._observations(window)
        seen = np.zeros(self._points.size, dtype=bool)
        seen[local_pts] = True
        # Older views of the same points hold the window in place.
        overlap = []
        for kf_id in range(window[0]):
            kf = self.keyframes[kf_id]
            pt = self._point_of(kf.track)
            shared = np.count_nonzero(seen[pt[(pt >= 0) & kf.good]])
            if shared >= 15:
                overlap.append((shared, kf_id))
        anchors = sorted(kf_id for _, kf_id in sorted(overlap)[-self.config.local_fixed :])
        cams = np.array([*anchors, *window])
        cam, pt, uv = self._observations(cams)
        use = seen[pt]
        cam, pt, uv = cam[use], pt[use], uv[use]
        used, pt_idx, views = np.unique(pt, return_inverse=True, return_counts=True)
        enough = views[pt_idx] >= 2
        used, pt_idx = np.unique(pt[enough], return_inverse=True)
        if len(used) < 10:
            return
        fixed = np.isin(cams, anchors)
        if np.count_nonzero(fixed) < 2:
            fixed[: 1 if count <= 2 else 2] = True  # also pins the arbitrary scale
        cam_idx = np.searchsorted(cams, cam[enough])
        result = bundle_adjust(
            np.stack([self.keyframes[c].pose for c in cams]),
            self._points.view[used],
            cam_idx,
            pt_idx,
            uv[enough],
            self._k,
            fixed,
            iterations=6,
        )
        for c, pose in zip(cams, result.poses):
            self.keyframes[c].pose = pose
        self._points.view[used] = result.points
        self._reject(cams[cam_idx], used[pt_idx], result.errors_px)

    def _reject(self, cam: np.ndarray, pt: np.ndarray, err: np.ndarray) -> None:
        """Forget observations that don't fit, and points left with fewer than two."""
        bad = err > self.config.inlier_px
        if not bad.any():
            return
        for kf_id in np.unique(cam[bad]):
            kf = self.keyframes[kf_id]
            kf.good &= ~np.isin(self._point_of(kf.track), pt[bad & (cam == kf_id)])
        _, all_pts, _ = self._observations(range(len(self.keyframes)))
        views = np.bincount(all_pts, minlength=self._points.size)
        doubtful = np.unique(pt[bad])
        dead = doubtful[views[doubtful] < 2]
        self._alive.view[dead] = False
        links = self._track_point.view
        gone = np.isin(links, dead) & (links >= 0)
        self._keep_tracks(~gone[self._track])
        links[gone] = -1

    # ---- recognising places --------------------------------------------------------

    def _remember_looks(self, desc: np.ndarray, place: np.ndarray, tracks: np.ndarray) -> None:
        """Keep each map point's newest appearance, at every scale."""
        if len(place) == 0:
            return
        level, row = np.divmod(place, len(tracks))
        pt = self._point_of(tracks[row])
        ok = pt >= 0
        looks = self._looks.view.reshape(self._points.size, len(_ORB_OCTAVES), 32)
        looks[pt[ok], level[ok]] = desc[ok]

    def _reuse_points(self) -> None:
        """Give tracks without a point the known one they show, found by position and looks.

        Without this, turning away and back would map everything a second time.
        """
        pt_now = self._point_of(self._track)
        idle = np.flatnonzero(pt_now < 0)
        candidates = self._alive.view.copy()
        candidates[pt_now[pt_now >= 0]] = False
        known = np.flatnonzero(candidates)
        if len(idle) < 5 or len(known) < 5:
            return
        h, w = self._gray.shape
        radius = self.config.reuse_radius * w
        cam = self._points.view[known] @ self._pose[:3, :3].T + self._pose[:3, 3]
        px = project(cam, self._k)
        visible = (cam[:, 2] > 1e-3) & np.all((px > -radius) & (px < (w + radius, h + radius)), 1)
        known, px = known[visible], px[visible]
        if len(known) == 0:
            return
        desc, place = self._describe(self._uv[idle], (_ORB_OCTAVES[1],))
        idle = idle[place]
        if len(idle) == 0:
            return
        near = cKDTree(px).query_ball_point(self._uv[idle], radius)
        a = np.repeat(np.arange(len(idle)), [len(n) for n in near])
        b = np.fromiter((i for n in near for i in n), dtype=np.int64, count=len(a))
        if len(a) == 0:
            return
        looks = self._looks.view[known[b]].reshape(len(b), len(_ORB_OCTAVES), 32)
        distance = _hamming(looks, desc[a][:, None]).min(axis=1)
        order = np.lexsort((distance, a))
        a, b, distance = a[order], b[order], distance[order]
        first = np.flatnonzero(np.r_[True, a[1:] != a[:-1]])
        following = np.minimum(first + 1, len(a) - 1)
        rival = np.where((following > first) & (a[following] == a[first]), distance[following], 256)
        good = first[(distance[first] <= 50) & (distance[first] < 0.8 * rival)]
        # A point can only be in one place.
        good = good[np.argsort(distance[good])]
        good = good[np.unique(b[good], return_index=True)[1]]
        if len(good) < 5:
            return
        # Drift shifts all matches alike, so one that moved differently is wrong.
        shift = self._uv[idle[a[good]]] - px[b[good]]
        agree = np.linalg.norm(shift - np.median(shift, axis=0), axis=1) < 2 * self.config.inlier_px
        if np.count_nonzero(agree) < max(5, 0.4 * len(good)):
            return
        good = good[agree]
        self._track_point.view[self._track[idle[a[good]]]] = known[b[good]]

    def _match_keyframe(
        self, kf: _Keyframe, desc: np.ndarray, rows: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Match descriptors to a keyframe; return rows here and map points there."""
        none = np.zeros(0, np.int64), np.zeros(0, np.int64)
        pt_all = self._point_of(kf.desc_track)
        mapped = np.flatnonzero(pt_all >= 0)
        if len(mapped) < 20 or len(desc) < 20:
            return none
        pt = pt_all[mapped]
        train = kf.desc[mapped]
        pairs = self._matcher.knnMatch(desc, train, k=6)
        best: dict[int, tuple[float, int]] = {}
        for near in pairs:
            first = near[0]
            if first.distance > 60:
                continue
            target = int(pt[first.trainIdx])
            # Each point has one descriptor per scale, so compare with the next *point*.
            rival = next((m.distance for m in near[1:] if pt[m.trainIdx] != target), 256)
            if first.distance > 0.8 * rival:
                continue
            if target not in best or first.distance < best[target][0]:
                best[target] = (first.distance, int(rows[first.queryIdx]))
        if not best:
            return none
        targets = np.array(list(best), dtype=np.int64)
        return np.array([best[t][1] for t in best], dtype=np.int64), targets

    def _find_revisit(self) -> tuple[dict[int, int], float] | None:
        """Look for old keyframes that show what the newest one sees under other points."""
        last_id = len(self.keyframes) - 1
        last = self.keyframes[last_id]
        h, w = self._gray.shape
        mine = np.unique(self._point_of(last.track))
        ranked = []
        for kf_id in range(0, last_id - self.config.revisit_gap):
            kf = self.keyframes[kf_id]
            # Opposite views of a place share no features.
            if kf.pose[2, :3] @ last.pose[2, :3] < 0.6:
                continue
            pt = self._point_of(kf.track)
            pt = pt[pt >= 0]
            if len(pt) < self.config.revisit_min_inliers:
                continue
            cam = self._points.view[pt] @ last.pose[:3, :3].T + last.pose[:3, 3]
            px = project(cam, self._k)
            margin = 0.15 * w  # drift may have moved the prediction
            visible = (cam[:, 2] > 0) & np.all((px > -margin) & (px < (w + margin, h + margin)), 1)
            unknown = visible & ~np.isin(pt, mine)
            if np.count_nonzero(unknown) >= 2 * self.config.revisit_min_inliers:
                ranked.append((np.count_nonzero(unknown), kf_id))
        if not ranked:
            return None
        desc, rows = self._describe(self._uv, (2,))
        for _, kf_id in sorted(ranked, reverse=True)[:3]:
            row, target = self._match_keyframe(self.keyframes[kf_id], desc, rows)
            if len(row) < self.config.revisit_min_inliers:
                continue
            xyz, uv = self._points.view[target], self._uv[row].astype(np.float64)
            _, inliers = self._robust_pose(xyz, uv)
            if inliers.sum() < max(self.config.revisit_min_inliers, 0.4 * len(row)):
                continue
            row, target = row[inliers], target[inliers]
            current = self._point_of(self._track[row])
            new = current != target
            if np.count_nonzero(new) < 10:
                return None
            cam = xyz[inliers] @ last.pose[:3, :3].T + last.pose[:3, 3]
            gap = np.linalg.norm(project(cam, self._k) - uv[inliers], axis=1)
            # Tracks without a point yet simply adopt the old one.
            fresh = new & (current < 0)
            merges = {
                int(c): int(t) for c, t in zip(current[new & ~fresh], target[new & ~fresh])
            }
            if np.median(gap) < 2.0 * self.config.inlier_px:
                self._track_point.view[self._track[row[fresh]]] = target[fresh]
            return merges, float(np.median(gap))
        return None

    def _merge(self, merges: dict[int, int]) -> None:
        """Replace duplicate points by the older point they turned out to be."""
        links = self._track_point.view
        lookup = np.arange(self._points.size + 1)
        for old, new in merges.items():
            if self._alive.view[new]:
                lookup[old] = new
                self._alive.view[old] = False
        links[:] = np.where(links >= 0, lookup[links], -1)

    def _relocalize(self, small: np.ndarray, index: int) -> int:
        """Recognise a mapped place after tracking was lost."""
        self._keep_tracks(np.zeros(len(self._track), dtype=bool))
        uv = self._detect(self.config.max_tracks)
        if len(uv) < self.config.revisit_min_inliers:
            return 0
        desc, rows = self._describe(uv, (2,))
        count = len(self.keyframes)
        # The latest views first, then a few more of the map on every frame.
        recent = list(range(max(0, count - 3), count))
        others = [(self._reloc_cursor + i) % count for i in range(min(5, count))]
        self._reloc_cursor = (self._reloc_cursor + len(others)) % count
        for kf_id in dict.fromkeys(recent[::-1] + others):
            row, target = self._match_keyframe(self.keyframes[kf_id], desc, rows)
            if len(row) < self.config.revisit_min_inliers:
                continue
            pose, inliers = self._robust_pose(self._points.view[target], uv[row].astype(float))
            found = int(inliers.sum())
            if found < max(self.config.revisit_min_inliers, 0.4 * len(row)):
                continue
            self._pose, self._velocity = pose, np.eye(4)
            self._uv = uv
            self._track = self._track_point.grow(len(uv))
            self._birth = np.full(len(uv), count)
            self._track_point.view[self._track[row[inliers]]] = target[inliers]
            self.keyframes.append(self._make_keyframe(index))
            self.state = TRACKING
            self._optimize_local()
            self._pose = self.keyframes[-1].pose.copy()
            self._top_up_after_keyframe()
            return found
        return 0

    # ---- refining the whole map ----------------------------------------------------

    def _start_global(self, merges: dict[int, int]) -> None:
        """Refine every keyframe and point, on another thread for live video."""
        count = len(self.keyframes)
        merges = {old: new for old, new in merges.items() if self._alive.view[new]}
        cam, pt, uv = self._observations(range(count))
        lookup = np.arange(self._points.size)
        for old, new in merges.items():
            lookup[old] = new
        pt = lookup[pt]
        views = np.bincount(pt, minlength=self._points.size)
        ok = views[pt] >= 2
        used, pt_idx = np.unique(pt[ok], return_inverse=True)
        poses = np.stack([kf.pose for kf in self.keyframes])
        fixed = np.zeros(count, dtype=bool)
        fixed[0] = True
        job = _GlobalJob(
            last_keyframe=count - 1,
            poses=poses,
            points=self._points.view.copy(),
            used=used,
            merges=merges,
            args=(poses, self._points.view[used], cam[ok], pt_idx, uv[ok], self._k.copy(), fixed),
            refine_focal=self.config.refine_focal and count >= 8,
            focal_guess=self._focal_guess,
            iterations=30 if merges else 10,
            is_loop=bool(merges),
        )
        # Large maps cost more and change less.
        self._next_global = count + max(self.config.global_period, count // 5)
        self._job = job
        if self.config.background:
            job.thread = threading.Thread(target=job.run, name="slam-refine", daemon=True)
            job.thread.start()
        else:
            job.run()

    def _finish_job(self, discard: bool = False) -> None:
        """Bring a finished refinement into the live map."""
        job, self._job = self._job, None
        if job is None:
            return
        if job.thread is not None:
            job.thread.join()
        if discard:
            return
        if job.error is not None:
            raise job.error
        result = job.result
        last = job.last_keyframe
        old_last, new_last = job.poses[last], result.poses[last]
        before = job.points[job.used] @ old_last[2, :3] + old_last[2, 3]
        after = result.points @ new_last[2, :3] + new_last[2, 3]
        near = (before > 1e-3) & (after > 1e-3)
        seen = np.isin(job.used, self._point_of(self.keyframes[last].track)) & near
        scale = float(np.median(after[seen] / before[seen])) if seen.any() else 1.0

        # What was added meanwhile hangs off the last refined keyframe, so it moves with it.
        # Local refinement may have moved that keyframe since, so use where it is now.
        anchor = self.keyframes[last].pose.copy()

        def carried(pose: np.ndarray) -> np.ndarray:
            relative = pose @ np.linalg.inv(anchor)
            relative[:3, 3] *= scale
            return relative @ new_last

        current = carried(self._pose)
        for kf_id, kf in enumerate(self.keyframes):
            kf.pose = result.poses[kf_id].copy() if kf_id <= last else carried(kf.pose)
        refined = np.zeros(self._points.size, dtype=bool)
        refined[job.used] = True
        rest = ~refined
        in_last = (self._points.view[rest] @ anchor[:3, :3].T + anchor[:3, 3]) * scale
        self._points.view[rest] = (in_last - new_last[:3, 3]) @ new_last[:3, :3]
        self._points.view[job.used] = result.points
        self._path = [
            (kf_id, _scaled_translation(rel, scale)) for kf_id, rel in self._path
        ]
        self._k = result.intrinsics
        self._pose = current
        self._velocity = _scaled_translation(self._velocity, scale)
        if job.is_loop:
            self._merge(job.merges)
            self.loop_closures += 1
        self._reject(job.args[2], job.used[job.args[3]], result.errors_px)


def _hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Count differing bits along the last axis."""
    return _BITS[np.bitwise_xor(a, b)].sum(axis=-1, dtype=np.int64)


def _scaled_translation(pose: np.ndarray, scale: float) -> np.ndarray:
    out = pose.copy()
    out[:3, 3] *= scale
    return out
