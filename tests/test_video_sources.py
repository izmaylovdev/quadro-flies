"""Tests for video sources, calibration, and undistortion (no camera needed)."""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np
import pytest

from quadro_flies.cli import main
from quadro_flies.mapping.visual_odometry import _zero_indexed_intrinsics
from quadro_flies.sensors import CameraConfig, DronePOVCamera
from quadro_flies.video import (
    CameraCalibration,
    FrameRectifier,
    VideoFileSource,
    VideoSource,
    VideoSourceError,
    calibrate_from_views,
    find_chessboard,
    open_video_source,
)
from quadro_flies.video.sources import _LiveSource, hide_credentials

K_TRUE = np.array([[520.0, 0.0, 325.0], [0.0, 515.0, 236.0], [0.0, 0.0, 1.0]])
SIZE = (640, 480)


class FakeCapture:
    """Delivers numbered frames, then fails like a dropped connection."""

    def __init__(self, first: int, count: int, opened: bool = True, dt: float = 0.002) -> None:
        self.values = iter(range(first, first + count))
        self.opened = opened
        self.dt = dt
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802 (OpenCV's name)
        return self.opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        time.sleep(self.dt)
        value = next(self.values, None)
        if value is None:
            return False, None
        return True, np.full((12, 16, 3), value, dtype=np.uint8)

    def release(self) -> None:
        self.released = True


def _render_board_views() -> list[np.ndarray]:
    """Render a 9x6 chessboard seen by a distortion-free camera ``K_TRUE``."""
    px = 40
    tiles = (np.indices((7, 10)).sum(axis=0) % 2 * 255).astype(np.uint8)
    board = cv2.copyMakeBorder(
        np.kron(tiles, np.ones((px, px), np.uint8)), px, px, px, px, cv2.BORDER_CONSTANT, value=255
    )
    views = []
    for i in range(12):
        rvec = np.array([0.45 * np.cos(i * 1.3), 0.45 * np.sin(i * 1.3), 0.1 * (i % 3 - 1)])
        rot, _ = cv2.Rodrigues(rvec)
        # Board texture pixels to board plane metres (centred), then to the camera.
        scale = 0.025 / px
        cx, cy = (board.shape[1] - 1) / 2.0, (board.shape[0] - 1) / 2.0
        to_m = np.array([[scale, 0.0, -cx * scale], [0.0, scale, -cy * scale], [0.0, 0.0, 1.0]])
        t = np.array([0.05 * (i % 4 - 1.5), 0.035 * (i % 3 - 1), 0.42 + 0.03 * (i % 3)])
        homography = K_TRUE @ np.column_stack([rot[:, 0], rot[:, 1], t]) @ to_m
        img = cv2.warpPerspective(
            board, homography, SIZE, flags=cv2.INTER_AREA, borderValue=255
        )
        views.append(img)
    return views


def test_video_file_returns_every_frame_with_timestamps(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 20.0, (64, 48))
    for i in range(15):
        writer.write(np.full((48, 64, 3), i * 15, dtype=np.uint8))
    writer.release()

    with VideoFileSource(path) as source:
        assert isinstance(source, VideoSource)
        assert not source.is_live
        frames = list(iter(source.read, None))

    assert [f.index for f in frames] == list(range(15))
    np.testing.assert_allclose([f.timestamp_sec for f in frames], np.arange(15) / 20.0, atol=1e-3)
    np.testing.assert_allclose([f.rgb.mean() for f in frames], np.arange(15) * 15, atol=3)
    assert frames[0].intrinsics is None


def test_live_source_skips_stale_frames():
    with _LiveSource(lambda: FakeCapture(0, 250), "fake") as source:
        assert isinstance(source, VideoSource)
        first = source.read()
        time.sleep(0.1)
        second = source.read()
        assert first.timestamp_sec == 0.0
        assert second.index > first.index + 5
        assert int(second.rgb[0, 0, 0]) == second.index
        assert second.timestamp_sec >= 0.08


def test_live_source_reconnects_after_dropout():
    captures = [FakeCapture(0, 3), FakeCapture(0, 0, opened=False), FakeCapture(100, 100)]
    queue = iter(captures)
    source = _LiveSource(lambda: next(queue), "fake", timeout_sec=3.0, retry_sec=0.01)
    try:
        value = 0
        while value < 100:
            value = int(source.read().rgb[0, 0, 0])
    finally:
        source.close()
    assert all(c.released for c in captures)


def test_live_source_timeout_open_failure_and_close():
    with pytest.raises(VideoSourceError, match="Could not open"):
        _LiveSource(lambda: FakeCapture(0, 0, opened=False), "fake")

    source = _LiveSource(lambda: FakeCapture(0, 0), "fake", timeout_sec=0.05, retry_sec=0.01)
    with pytest.raises(VideoSourceError, match="No frames"):
        source.read()
    source.close()
    assert source.read() is None

    # Closing must wake a reader that is still waiting.
    source = _LiveSource(lambda: FakeCapture(0, 0), "fake", timeout_sec=30.0, retry_sec=0.01)
    results: list[object] = []
    reader = threading.Thread(target=lambda: results.append(source.read()))
    reader.start()
    source.close()
    reader.join(timeout=2.0)
    assert results == [None]


def test_chessboard_calibration_recovers_camera():
    corners = [find_chessboard(img, 9, 6) for img in _render_board_views()]
    views = [c for c in corners if c is not None]
    assert len(views) >= 8
    calib = calibrate_from_views(views, SIZE, 9, 6)
    assert calib.rms_px < 0.3
    np.testing.assert_allclose(calib.camera_matrix, K_TRUE, atol=8.0)
    with pytest.raises(ValueError, match="at least 5"):
        calibrate_from_views(views[:4], SIZE, 9, 6)


@pytest.mark.parametrize("output_width", [640, 320])
def test_undistorted_pixels_match_reported_intrinsics(output_width):
    dist = np.array([-0.25, 0.06, 0.001, -0.001, 0.0])
    points = np.array([[x, y, 1.0] for x in (-0.35, 0.0, 0.35) for y in (-0.25, 0.25)])
    pixels, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), K_TRUE, dist)
    yy, xx = np.mgrid[0 : SIZE[1], 0 : SIZE[0]]
    rectifier = FrameRectifier(CameraCalibration(*SIZE, K_TRUE, dist), output_width=output_width)

    for point, (u, v) in zip(points, pixels.reshape(-1, 2), strict=True):
        blob = 255.0 * np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2 * 4.0**2))
        rgb, k = rectifier.apply(np.repeat(blob[..., None], 3, axis=2).round().astype(np.uint8))
        weights = rgb[..., 0].astype(np.float64)
        rows, cols = np.mgrid[0 : rgb.shape[0], 0 : rgb.shape[1]]
        found = [(cols * weights).sum() / weights.sum(), (rows * weights).sum() / weights.sum()]
        # Visual odometry converts K exactly this way before using pixel positions.
        expected = (_zero_indexed_intrinsics(k) @ point)[:2]
        np.testing.assert_allclose(found, expected, atol=0.25)


def test_fov_intrinsics_match_simulated_camera():
    sim = DronePOVCamera(CameraConfig(width=240, height=180, fov_deg=70.0))
    hfov = np.degrees(2 * np.arctan(np.tan(np.radians(35.0)) * 240 / 180))
    rectifier = FrameRectifier(hfov_deg=float(hfov), output_width=240)
    _, k = rectifier.apply(np.zeros((720, 960, 3), dtype=np.uint8))
    np.testing.assert_allclose(k, sim.intrinsics_matrix(), atol=1e-6)


def test_calibration_file_roundtrip_and_shape_check(tmp_path):
    calib = CameraCalibration(*SIZE, K_TRUE, np.array([-0.2, 0.05, 0.0, 0.0, 0.0]), rms_px=0.2)
    loaded = CameraCalibration.load(calib.save(tmp_path / "cams" / "cam.json"))
    np.testing.assert_allclose(loaded.camera_matrix, K_TRUE)
    np.testing.assert_allclose(loaded.dist_coeffs, calib.dist_coeffs)
    assert (loaded.width, loaded.height, loaded.rms_px) == (640, 480, 0.2)
    with pytest.raises(ValueError, match="different shape"):
        loaded.scaled_to(1280, 720)
    (tmp_path / "bad.json").write_text("{}")
    with pytest.raises(ValueError, match="Not a valid"):
        CameraCalibration.load(tmp_path / "bad.json")


def test_source_selection_and_credentials(monkeypatch, tmp_path):
    opened: list[tuple[str, object]] = []
    for name in ("WebcamSource", "NetworkCameraSource"):
        monkeypatch.setattr(
            f"quadro_flies.video.sources.{name}",
            lambda target, *a, _name=name, **kw: opened.append((_name, target)),
        )
    for spec in ("2", "/dev/video4", "rtsp://cam/stream", "zr10"):
        open_video_source(spec)
    assert opened == [
        ("WebcamSource", 2),
        ("WebcamSource", "/dev/video4"),
        ("NetworkCameraSource", "rtsp://cam/stream"),
        ("NetworkCameraSource", "rtsp://192.168.144.25:8554/main.264"),
    ]
    with pytest.raises(VideoSourceError, match="not found"):
        open_video_source(str(tmp_path / "missing.mp4"))
    with pytest.raises(ValueError, match="only apply to webcams"):
        open_video_source("zr10", capture_size=(1280, 720))
    assert hide_credentials("rtsp://admin:p@ss@10.0.0.2/live") == "rtsp://10.0.0.2/live"


def test_cli_calibrates_and_previews_a_recording(tmp_path, capsys):
    clip = tmp_path / "board.avi"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter.fourcc(*"MJPG"), 10.0, SIZE)
    for img in _render_board_views():
        writer.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    writer.release()
    calib = tmp_path / "cam.json"
    assert main(["calibrate-camera", str(clip), "--output", str(calib), "--headless"]) == 0
    args = ["video-preview", str(clip), "--calibration", str(calib), "--width", "320"]
    assert main([*args, "--headless"]) == 0
    out = capsys.readouterr().out
    assert "frames=12, dropped=0" in out
    assert "size=320x240, intrinsics=yes" in out
    assert main(["video-preview", str(tmp_path / "missing.mp4"), "--headless"]) == 1


def test_phone_lens_guess_is_the_same_upright_and_sideways():
    rectifier = FrameRectifier(long_side_fov_deg=65.0)
    _, sideways = rectifier.apply(np.zeros((108, 192, 3), np.uint8))
    _, upright = rectifier.apply(np.zeros((192, 108, 3), np.uint8))
    assert upright[0, 0] == pytest.approx(sideways[0, 0])
    assert sideways[0, 0] == pytest.approx(96.0 / np.tan(np.radians(32.5)))
