"""Small HTTP server that shares the latest images and status with a browser.

The pipeline publishes; browsers ask for anything newer than what they have. A slow or
missing browser therefore never holds the pipeline up.
"""

from __future__ import annotations

import ipaddress
import json
import threading
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from quadro_flies.ui.cloud import Cloud, encode_cloud

_MAX_IMAGE_WIDTH = 1280
_WAIT_SEC = 1.0
_CLOUD = "cloud"


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class DashboardServer:
    """Serves the dashboard page. ``port=0`` picks a free port."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8080) -> None:
        self._cond = threading.Condition()
        self._images: dict[str, tuple[int, bytes]] = {}
        self._status: dict[str, object] = {}
        self._closed = False
        page = files("quadro_flies.ui").joinpath("index.html").read_bytes()
        self._http = ThreadingHTTPServer((host, port), _make_handler(self, page))
        self._http.daemon_threads = True
        self.local_only = _is_loopback(host)
        shown_host = "127.0.0.1" if host in ("", "0.0.0.0") else host
        self.url = f"http://{shown_host}:{self._http.server_port}/"
        self._thread = threading.Thread(
            target=self._http.serve_forever, name="dashboard-http", daemon=True
        )
        self._thread.start()

    def publish_image(self, name: str, rgb: np.ndarray) -> None:
        """Replace the named image (``video`` or ``map``)."""
        h, w = rgb.shape[:2]
        if w > _MAX_IMAGE_WIDTH:
            size = (_MAX_IMAGE_WIDTH, max(1, round(h * _MAX_IMAGE_WIDTH / w)))
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(
            ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88]
        )
        if not ok:
            raise RuntimeError(f"Could not encode the {name} image")
        self._publish(name, data.tobytes())

    def publish_cloud(self, cloud: Cloud) -> None:
        """Replace the 3D map."""
        self._publish(_CLOUD, encode_cloud(cloud))

    def _publish(self, name: str, data: bytes) -> None:
        with self._cond:
            version = self._images[name][0] + 1 if name in self._images else 1
            self._images[name] = (version, data)
            self._cond.notify_all()

    def update_status(self, **fields: object) -> None:
        """Merge fields into the status shown on the page."""
        with self._cond:
            self._status.update(fields)

    def status(self) -> dict[str, object]:
        """Return the status fields plus the names of available images and ``cloud``."""
        with self._cond:
            return {**self._status, "images": sorted(self._images)}

    def wait_image(self, name: str, after: int) -> tuple[int, bytes] | None:
        """Return the named image or ``cloud`` once its version differs from ``after``."""
        with self._cond:
            self._cond.wait_for(
                lambda: self._closed or (name in self._images and self._images[name][0] != after),
                timeout=_WAIT_SEC,
            )
            image = self._images.get(name)
            return image if image is not None and image[0] != after else None

    def close(self) -> None:
        """Stop serving."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._http.shutdown()
        self._http.server_close()
        self._thread.join(timeout=5.0)

    def __enter__(self) -> DashboardServer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _make_handler(dashboard: DashboardServer, page: bytes) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:  # noqa: N802 (name set by http.server)
            # A website could point its own domain at this machine to read the camera.
            # Its requests would still carry that domain as the host.
            host = urlsplit(f"//{self.headers.get('Host', '')}").hostname or ""
            if dashboard.local_only and not _is_loopback(host):
                self._reply(403, b"Forbidden", "text/plain")
                return
            url = urlsplit(self.path)
            if url.path == "/":
                self._reply(200, page, "text/html; charset=utf-8")
            elif url.path == "/status":
                self._reply(200, json.dumps(dashboard.status()).encode(), "application/json")
            elif url.path.startswith("/image/"):
                try:
                    after = int(parse_qs(url.query).get("after", ["0"])[0])
                except ValueError:
                    self._reply(400, b"Bad version", "text/plain")
                    return
                name = url.path.removeprefix("/image/")
                image = dashboard.wait_image(name, after)
                if image is None:
                    self._reply(204, b"", None)
                else:
                    kind = "application/octet-stream" if name == _CLOUD else "image/jpeg"
                    self._reply(200, image[1], kind, {"X-Version": str(image[0])})
            else:
                self._reply(404, b"Not found", "text/plain")

        def _reply(
            self,
            code: int,
            body: bytes,
            content_type: str | None,
            extra: Mapping[str, str] | None = None,
        ) -> None:
            try:
                self.send_response(code)
                if content_type is not None:
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                for key, value in (extra or {}).items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(body)
            except ConnectionError:
                self.close_connection = True  # the browser tab went away

        def log_message(self, *args: object) -> None:
            pass

    return Handler
