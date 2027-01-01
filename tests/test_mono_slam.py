"""Tests for monocular SLAM, scored against the simulator's true camera path."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pybullet as p
import pytest

from quadro_flies.envs import RoomAviary
from quadro_flies.mapping.bundle_adjust import apply_twist, bundle_adjust, project
from quadro_flies.mapping.mono_slam import (
    INITIALIZING,
    LOST,
    TRACKING,
    MonocularSlam,
    MonoSlamConfig,
)
from quadro_flies.sensors.pov_camera import CameraConfig, DronePOVCamera
from quadro_flies.sim.explore_demo import make_room_config
from quadro_flies.ui import DashboardServer, run_video
from quadro_flies.video import VideoFrame


@pytest.fixture(scope="module")
def film():
    """Return a function that films the furnished room along a path of (x, y, z, yaw)."""
    env = RoomAviary(gui=False, config=make_room_config("furniture", 60.0))
    env.reset()
    p.resetBasePositionAndOrientation(env.DRONE_IDS[0], [0, 0, -5], [0, 0, 0, 1], env.CLIENT)
    camera = DronePOVCamera(
        CameraConfig(width=480, height=270, fov_deg=44.0, offset_body=(0.0, 0.0, 0.0))
    )

    def render(path: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        frames = [
            camera.capture(env.CLIENT, pose[:3], p.getQuaternionFromEuler([0, 0, pose[3]])).rgb
            for pose in path
        ]
        return frames, camera.intrinsics_matrix()

    yield render
    env.close()


def _sway(count: int) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, count)
    return np.column_stack(
        [-1.8 + 0.3 * np.sin(t / 2), 0.9 * np.sin(t), 1.1 + 0.2 * np.sin(2 * t), -0.2 * np.sin(t)]
    )


def _path_error(estimate: np.ndarray, truth: np.ndarray) -> float:
    """RMS distance after fitting scale, rotation, and position."""
    a, b = estimate - estimate.mean(0), truth - truth.mean(0)
    u, d, vt = np.linalg.svd(b.T @ a)
    sign = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    scale = (d * np.diag(sign)).sum() / (a**2).sum()
    return float(np.sqrt(((b - scale * a @ (u @ sign @ vt).T) ** 2).sum(1).mean()))


def test_bundle_adjustment_recovers_cameras_points_and_focal_length():
    rng = np.random.default_rng(0)
    k = np.array([[700.0, 0.0, 480.0], [0.0, 700.0, 270.0], [0.0, 0.0, 1.0]])
    points = rng.uniform([-2, -1.5, 3], [2, 1.5, 7], (150, 3))
    motion = np.column_stack([rng.normal(0, 0.4, (6, 3)), rng.normal(0, 0.08, (6, 3))])
    motion[0] = 0.0
    poses = apply_twist(np.tile(np.eye(4), (6, 1, 1)), motion)
    cam, pt = np.repeat(np.arange(6), 150), np.tile(np.arange(150), 6)
    seen = np.einsum("nij,nj->ni", poses[cam, :3, :3], points[pt]) + poses[cam, :3, 3]
    wrong_k = k.copy()
    wrong_k[[0, 1], [0, 1]] *= 1.12
    start = poses.copy()
    start[1:] = apply_twist(poses[1:], rng.normal(0, 0.03, (5, 6)))
    shaken = points + rng.normal(0, 0.1, points.shape)

    def solve(focal_guess: float):
        return bundle_adjust(
            start,
            shaken,
            cam,
            pt,
            project(seen, k),
            wrong_k,
            np.arange(6) == 0,
            iterations=40,
            refine_focal=True,
            focal_guess=focal_guess,
        )

    result = solve(700.0)
    assert result.errors_px.max() < 0.05
    assert result.intrinsics[0, 0] == pytest.approx(700.0, rel=0.005)
    # A guess that's 12% off holds the answer back a little, but must not win.
    assert abs(solve(784.0).intrinsics[0, 0] - 700.0) < 0.25 * 84.0


def test_maps_a_room_and_recovers_when_lost(film):
    path = _sway(150)
    frames, k = film(path)
    slam = MonocularSlam()
    found = []
    for i, frame in enumerate(frames):
        if slam.process(frame, k, i).pose_cw is not None:
            found.append(i)
    assert slam.state == TRACKING and slam.restarts == 0
    assert len(found) > 135
    assert len(slam.points) > 200 and len(slam.points) == len(slam.colors)
    length = np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1).sum()
    assert _path_error(slam.trajectory, path[found, :3]) < 0.01 * length

    assert slam.process(np.zeros_like(frames[0]), k).state == LOST
    for frame in frames[70:75]:
        again = slam.process(frame, k)
    assert again.state == TRACKING
    # The same view must be placed where it was the first time.
    where = -again.pose_cw[:3, :3].T @ again.pose_cw[:3, 3]
    spread = np.ptp(slam.trajectory, axis=0).max()
    assert np.linalg.norm(where - slam.trajectory[found.index(74)]) < 0.03 * spread


def test_turning_on_the_spot_makes_no_map(film):
    yaw = np.linspace(0.0, 2.0, 60)
    still = np.full(60, 1.2)
    frames, k = film(np.column_stack([still * -1.2, still * 0.0, still, yaw]))
    slam = MonocularSlam()
    assert {slam.process(frame, k).state for frame in frames} == {INITIALIZING}
    assert len(slam.points) == 0


def test_dashboard_shows_a_map_from_plain_video(film):
    frames, k = film(_sway(80))

    class Recording:
        is_live = True

        def __init__(self) -> None:
            self.frames = iter(enumerate(frames))

        def read(self) -> VideoFrame | None:
            step = next(self.frames, None)
            return None if step is None else VideoFrame(step[1], step[0] / 15.0, step[0], k)

        def close(self) -> None:
            pass

    config = replace(MonoSlamConfig(), refine_focal=True, background=True)
    with DashboardServer(port=0) as server:
        assert run_video(server, Recording(), "Camera", MonocularSlam(config)) == 80
        status = server.status()
    assert status["images"] == ["cloud", "map", "video"]
    metrics = dict(status["metrics"])
    assert int(metrics["Map points"]) > 100


def test_dashboard_survives_losing_a_tiny_map(film):
    frames, k = film(_sway(150)[:12])
    frames += [np.zeros_like(frames[0])] * 6 + frames[:2]

    class Recording:
        is_live = True

        def __init__(self) -> None:
            self.frames = iter(enumerate(frames))

        def read(self) -> VideoFrame | None:
            step = next(self.frames, None)
            return None if step is None else VideoFrame(step[1], step[0] / 15.0, step[0], k)

        def close(self) -> None:
            pass

    slam = MonocularSlam(MonoSlamConfig(restart_after=3))
    with DashboardServer(port=0) as server:
        assert run_video(server, Recording(), "Camera", slam) == len(frames)
    assert slam.restarts == 1
    assert slam.horizontal_fov_deg == pytest.approx(71.4, abs=0.1)


def test_track_lists_stay_in_step_when_refinement_drops_tracks(film, monkeypatch):
    frames, k = film(_sway(150)[:12])
    slam = MonocularSlam()
    refine = slam._optimize_local

    def refine_and_drop() -> None:
        refine()
        slam._keep_tracks(np.arange(len(slam._track)) != 0)

    monkeypatch.setattr(slam, "_optimize_local", refine_and_drop)
    states = [slam.process(frame, k).state for frame in frames]
    assert states[-1] == TRACKING
    assert slam.process(np.zeros_like(frames[0]), k).state == LOST
    # A background refinement can finish now and edit the tracks.
    assert len(slam._uv) == len(slam._track) == len(slam._birth) == 0


def test_keeps_old_map_pieces_and_returns_to_them(film):
    frames, k = film(_sway(90))
    slam = MonocularSlam(MonoSlamConfig(restart_after=4))
    blank = [np.full_like(frames[0], 128)] * 8

    def watch(images) -> None:
        for image in images:
            slam.process(image, k)

    watch(frames[:60])
    first_size = len(slam.trajectory)
    assert slam.state == TRACKING
    watch(blank)
    assert slam.state == INITIALIZING and slam.piece_count == 1

    # A mirrored room is a place the first piece doesn't know.
    watch([np.ascontiguousarray(image[:, ::-1]) for image in frames[:40]])
    assert slam.state == TRACKING and slam.piece_count == 2
    assert len(slam.trajectory) < first_size
    slam.show_largest_piece()
    assert len(slam.trajectory) == first_size and slam.piece_count == 2

    slam = MonocularSlam(MonoSlamConfig(restart_after=4))
    watch(frames[:60] + blank + frames[50:60])
    assert slam.state == TRACKING and slam.piece_count == 1
    assert len(slam.trajectory) > first_size
