"""Feed the dashboard from the simulator or from a real video source."""

from __future__ import annotations

import time
from collections import deque

import numpy as np

from quadro_flies.mapping.mono_slam import INITIALIZING, LOST, MonocularSlam
from quadro_flies.mapping.sparse_view import render_top_view
from quadro_flies.sim.explore_demo import ExploreResult, ExploreView, run_explore_demo
from quadro_flies.ui.cloud import CAMERA_WORLD, ROOM_WORLD, Cloud, view_corners
from quadro_flies.ui.server import DashboardServer
from quadro_flies.video.sources import VideoSource, VideoSourceError

_MAP_PERIOD_SEC = 0.2
_MAP_3D_PERIOD_SEC = 1.0
_STATUS_PERIOD_SEC = 0.2
_SPARSE_MAP_PERIOD_SEC = 0.5
_MAP_SIZE_PX = 640
NO_LENS_NOTE = "No map, because the camera's field of view is unknown."
START_NOTE = "Move the camera slowly sideways to start the map. Turning on the spot isn't enough."
_SLAM_ACTIVITY = {
    INITIALIZING: "Move the camera slowly sideways to start the map",
    LOST: "Lost. Point the camera back at a place it has already mapped",
}


class _Every:
    """True at most once per period."""

    def __init__(self, period_sec: float) -> None:
        self._period = period_sec
        self._next = 0.0

    def __call__(self) -> bool:
        now = time.monotonic()
        if now < self._next:
            return False
        self._next = now + self._period
        return True


class _FrameRate:
    """Average rate over the most recent frames."""

    def __init__(self) -> None:
        self._times: deque[float] = deque(maxlen=30)

    def tick(self) -> None:
        self._times.append(time.monotonic())

    def __str__(self) -> str:
        if len(self._times) < 2:
            return "-"
        span = self._times[-1] - self._times[0]
        return f"{(len(self._times) - 1) / max(span, 1e-6):.0f} fps"


def _metrics(**values: str) -> list[list[str]]:
    return [[name.replace("_", " "), value] for name, value in values.items()]


def run_simulation(
    server: DashboardServer,
    layout: str = "multilevel",
    duration_sec: float = 600.0,
) -> ExploreResult:
    """Fly the autonomous explorer in the simulator and publish its video and map."""
    map_due = _Every(_MAP_PERIOD_SEC)
    map_3d_due = _Every(_MAP_3D_PERIOD_SEC)
    status_due = _Every(_STATUS_PERIOD_SEC)
    rate = _FrameRate()
    last: ExploreView | None = None

    def publish_maps(view: ExploreView, force: bool = False) -> None:
        if force or map_due():
            server.publish_image("map", view.render_map(_MAP_SIZE_PX))
        if view.voxels is not None and (force or map_3d_due()):
            points, colors = view.voxels()
            forward = np.array([np.cos(view.drone_yaw), np.sin(view.drone_yaw), 0.0])
            right, down = np.array([forward[1], -forward[0], 0.0]), np.array([0.0, 0.0, -1.0])
            server.publish_cloud(
                Cloud(
                    points=points,
                    colors=colors,
                    path=np.array(view.trail).reshape(-1, 3),
                    camera=view_corners(0.35) @ np.stack([right, down, forward]) + view.drone_pos,
                    world=ROOM_WORLD,
                    point_size=view.voxel_size_m,
                )
            )

    def publish_status(view: ExploreView) -> None:
        x, y, z = (float(v) for v in view.drone_pos)
        error = "-" if view.pose_error_m is None else f"{view.pose_error_m * 100:.0f} cm"
        server.update_status(
            state="live",
            activity=view.state_label.replace("_", " ").capitalize(),
            metrics=_metrics(
                Mapped=f"{view.coverage_ratio * 100:.0f}%",
                Position=f"{x:.1f}, {y:.1f} m",
                Altitude=f"{z:.1f} m",
                Position_error=error,
                Loop_closures=str(view.loop_closures),
                Collisions=str(view.collisions),
                Frame_rate=str(rate),
            ),
        )

    def on_view(view: ExploreView) -> bool:
        nonlocal last
        last = view
        rate.tick()
        server.publish_image("video", view.pov_rgb)
        publish_maps(view)
        if status_due():
            publish_status(view)
        return True

    server.update_status(source=f"Simulator ({layout})", state="starting", map_note="")
    result = run_explore_demo(
        gui=False,
        layout=layout,
        duration_sec=duration_sec,
        on_view=on_view,
    )
    if last is not None:
        publish_maps(last, force=True)
        publish_status(last)
    server.update_status(
        state="finished",
        activity="Exploration complete" if result.completed else "Stopped before completion",
    )
    return result


def run_video(
    server: DashboardServer,
    source: VideoSource,
    name: str,
    slam: MonocularSlam | None = None,
) -> int:
    """Publish a video source until it ends, and return the number of frames shown.

    With ``slam``, also build and publish a map from the video. Its scale is arbitrary.
    """
    map_due = _Every(_SPARSE_MAP_PERIOD_SEC)
    status_due = _Every(_STATUS_PERIOD_SEC)
    rate = _FrameRate()
    frames = 0
    dropped = 0
    last_index = -1
    start = time.monotonic()
    server.update_status(
        source=name, state="starting", map_note=NO_LENS_NOTE if slam is None else START_NOTE
    )

    def publish_map() -> None:
        points, colors, path = slam.points, slam.colors, slam.trajectory
        if len(points) and len(path):
            pose = slam.path_poses[-1]
            server.publish_image("map", render_top_view(points, colors, path, pose, _MAP_SIZE_PX))
            low, high = np.percentile(points, [3, 97], axis=0)  # ignore stray far points
            size = 0.07 * float(np.linalg.norm(high - low))
            camera = (view_corners(size) - pose[:3, 3]) @ pose[:3, :3]
            server.publish_cloud(Cloud(points, colors, path, camera, CAMERA_WORLD))

    def map_metrics(tracked_points: int) -> dict[str, str]:
        return dict(
            Map_points=str(slam.point_count),
            Map_pieces=str(slam.piece_count),
            Tracked_points=str(tracked_points),
            Loop_closures=str(slam.loop_closures),
            Field_of_view=f"{slam.horizontal_fov_deg:.0f}°",
        )

    metrics: dict[str, str] = {}
    while True:
        try:
            frame = source.read()
        except VideoSourceError as exc:
            server.update_status(state="waiting", activity=f"{exc}. Reconnecting.")
            continue
        if frame is None:
            break
        if frames:
            dropped += frame.index - last_index - 1
        last_index = frame.index
        frames += 1
        if not source.is_live:
            time.sleep(max(0.0, frame.timestamp_sec - (time.monotonic() - start)))
        rate.tick()
        server.publish_image("video", frame.rgb)
        activity = "Receiving video" if source.is_live else "Playing recording"
        extra: dict[str, str] = {}
        if slam is not None and frame.intrinsics is not None:
            try:
                step = slam.process(frame.rgb, frame.intrinsics, frame.index)
            except ValueError as exc:
                # The command line reports ValueError as bad input, which would hide a bug.
                raise RuntimeError("Mapping failed") from exc
            activity = _SLAM_ACTIVITY.get(step.state, "Building the map")
            if map_due():
                publish_map()
            extra = map_metrics(step.tracked_points)
        h, w = frame.rgb.shape[:2]
        metrics = dict(
            Time=f"{frame.timestamp_sec:.1f} s",
            Frame_size=f"{w} x {h}",
            Frame_rate=str(rate),
            Skipped_frames=str(dropped),
            **extra,
        )
        if status_due():
            server.update_status(state="live", activity=activity, metrics=_metrics(**metrics))
    ending = "End of video"
    if slam is not None:
        slam.show_largest_piece()
        slam.close()
        publish_map()
        if slam.piece_count > 1:
            metrics |= map_metrics(0)  # the piece on show may not be the last one
            ending = f"End of video. Showing the largest of {slam.piece_count} map pieces"
    server.update_status(state="finished", activity=ending, metrics=_metrics(**metrics))
    return frames
