"""Tests for the browser dashboard."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from quadro_flies.ui import DashboardServer, run_simulation, run_video
from quadro_flies.ui.cloud import CAMERA_WORLD, ROOM_WORLD, Cloud
from quadro_flies.video import VideoFrame, VideoSourceError


def _get(server: DashboardServer, path: str, host: str | None = None):
    request = urllib.request.Request(server.url.rstrip("/") + path)
    if host is not None:
        request.add_header("Host", host)
    with urllib.request.urlopen(request, timeout=5) as reply:
        return reply.status, reply.headers, reply.read()


def _image(server: DashboardServer, name: str) -> np.ndarray:
    _, _, body = _get(server, f"/image/{name}?after=0")
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(body, np.uint8), 1), cv2.COLOR_BGR2RGB)


@pytest.fixture
def server():
    with DashboardServer(port=0) as running:
        yield running


def test_server_delivers_page_status_and_new_images(server):
    assert b"<title>quadro-flies</title>" in _get(server, "/")[2]
    server.update_status(source="<b>cam</b>")
    assert json.loads(_get(server, "/status")[2]) == {"source": "<b>cam</b>", "images": []}

    red = np.zeros((60, 80, 3), dtype=np.uint8)
    red[..., 0] = 255
    # A request made before the image exists must be answered as soon as it does.
    timer = threading.Timer(0.1, server.publish_image, args=("video", red))
    timer.start()
    status, headers, body = _get(server, "/image/video?after=0")
    assert (status, headers["X-Version"]) == (200, "1")
    shown = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    assert shown[30, 40, 2] > 240 and shown[30, 40, 0] < 15

    assert _get(server, "/image/video?after=1")[0] == 204
    server.publish_image("video", np.zeros((1080, 2560, 3), dtype=np.uint8))
    assert _get(server, "/image/video?after=1")[1]["X-Version"] == "2"
    assert _image(server, "video").shape == (540, 1280, 3)


def test_cloud_arrives_upright_with_its_colors(server):
    up_in_room, up_for_camera = [[0.0, 0.0, 2.0]], [[0.0, -2.0, 0.0]]
    for world, up in ((ROOM_WORLD, up_in_room), (CAMERA_WORLD, up_for_camera)):
        points = np.array([*up, [1.0, 0.0, 0.0]])
        colors = np.array([[10, 20, 30], [40, 50, 60]], np.uint8)
        server.publish_cloud(Cloud(points, colors, points[:1], None, world, 0.1))
        _, headers, body = _get(server, "/image/cloud?after=0")
        assert headers["Content-Type"] == "application/octet-stream"
        head = np.frombuffer(body, "<f4", 8)
        assert head[:3].tolist() == [2, 1, 0] and head[7] == pytest.approx(0.1)
        places = np.frombuffer(body, "<f4", 9, offset=32).reshape(3, 3)
        assert np.allclose(places, [[0, 2, 0], [1, 0, 0], [0, 2, 0]])  # viewer: y is up
        assert body[32 + 36 :] == colors.tobytes()
        assert np.linalg.det(world) == pytest.approx(1.0)  # never mirrored


def test_server_rejects_foreign_hosts_and_bad_requests(server):
    assert _get(server, "/status", host="localhost:8080")[0] == 200
    for path, host, code in (
        ("/image/video?after=0", "evil.example", 403),
        ("/image/video?after=x", None, 400),
        ("/../server.py", None, 404),
    ):
        with pytest.raises(urllib.error.HTTPError) as error:
            _get(server, path, host)
        assert error.value.code == code


def test_video_source_survives_signal_loss(server):
    class FlakySource:
        is_live = True

        def __init__(self) -> None:
            self.states: list[object] = []
            self.steps = iter([0, VideoSourceError("No frames"), 5, None])

        def read(self) -> VideoFrame | None:
            self.states.append(server.status()["state"])
            step = next(self.steps)
            if isinstance(step, Exception):
                raise step
            if step is None:
                return None
            return VideoFrame(np.zeros((48, 64, 3), np.uint8), step / 10.0, step, None)

        def close(self) -> None:
            pass

    source = FlakySource()
    assert run_video(server, source, "Camera") == 2
    assert source.states[2] == "waiting"
    status = server.status()
    assert status["state"] == "finished"
    assert status["images"] == ["video"]
    assert "field of view" in status["map_note"]


def test_simulation_publishes_video_and_growing_map(server):
    early: list[np.ndarray] = []
    timer = threading.Timer(0.0, lambda: early.append(_wait_for(server, "map")))
    timer.start()
    result = run_simulation(server, layout="multilevel", duration_sec=6.0)
    timer.join()
    assert result.total_frames == 180
    status = server.status()
    assert status["images"] == ["cloud", "map", "video"]
    assert status["state"] == "finished"
    metrics = dict(status["metrics"])
    assert int(metrics["Mapped"].rstrip("%")) > 0
    final = _image(server, "map")
    assert final.shape == early[0].shape
    assert np.abs(final.astype(int) - early[0]).mean() > 1.0
    assert _image(server, "video").shape == (180, 240, 3)


def _wait_for(server: DashboardServer, name: str) -> np.ndarray:
    while (image := server.wait_image(name, 0)) is None:
        pass
    data = np.frombuffer(image[1], np.uint8)
    return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
