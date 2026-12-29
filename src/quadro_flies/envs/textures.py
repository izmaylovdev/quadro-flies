"""Procedural high-contrast textures for classical computer vision and SLAM.

Classical vision algorithms (Optical Flow, feature matching, COLMAP) track
brightness gradients and corners between consecutive frames. Flat solid-color
walls give those algorithms nothing to lock onto, so we generate crisp,
deterministic patterns at runtime instead of committing binary PNG assets.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class RoomTexturePaths:
    """Filesystem paths to generated room texture PNGs."""

    wall: Path
    obstacle: Path
    floor: Path


def generate_wall_texture(size: int = 256) -> np.ndarray:
    """Generate a high-contrast geometric wall texture with colored markers.

    Returns an ``(size, size, 3)`` ``uint8`` RGB array rich in corners and edges
    at multiple spatial scales so Farneback optical flow produces clean vectors.
    """
    img = np.full((size, size, 3), (222, 226, 232), dtype=np.uint8)
    tile = max(8, size // 8)
    line = max(1, size // 64)

    yy, xx = np.indices((size, size))
    ty = yy // tile
    tx = xx // tile

    # Alternating subtle base tones across tiles.
    checker = (tx + ty) % 2 == 0
    img[checker] = (196, 206, 218)

    # Distinct colored corner markers inside tiles for strong local features.
    palette = np.array(
        [
            [45, 95, 165],
            [52, 138, 120],
            [185, 95, 55],
            [115, 78, 155],
        ],
        dtype=np.uint8,
    )
    local_y = yy % tile
    local_x = xx % tile
    margin = max(2, tile // 4)
    in_marker = (
        (local_y >= margin)
        & (local_y < tile - margin)
        & (local_x >= margin)
        & (local_x < tile - margin)
    )
    color_idx = (tx * 3 + ty * 5) % len(palette)
    # Apply markers on a sparse deterministic grid so contrast stays crisp.
    marker_tiles = ((tx + 2 * ty) % 3) != 0
    mask = in_marker & marker_tiles
    img[mask] = palette[color_idx[mask]]

    # Small inner bright dot in each marker for multi-scale corners.
    inner_margin = max(margin + 2, int(tile * 0.4))
    in_dot = (
        (local_y >= inner_margin)
        & (local_y < tile - inner_margin)
        & (local_x >= inner_margin)
        & (local_x < tile - inner_margin)
        & marker_tiles
    )
    img[in_dot] = (242, 244, 247)

    # Dark mortar grid lines between tiles.
    grid = (local_x < line) | (local_y < line)
    img[grid] = (58, 66, 78)

    return img


def generate_obstacle_texture(size: int = 256) -> np.ndarray:
    """Generate a warm-toned diagonal stripe + checker texture for obstacles."""
    img = np.full((size, size, 3), (205, 88, 52), dtype=np.uint8)
    yy, xx = np.indices((size, size))

    stripe_period = max(8, size // 8)
    stripe = ((xx + yy) // (stripe_period // 2)) % 2 == 0
    img[stripe] = (240, 200, 120)

    # Cross-check band every 4th cell to prevent the aperture problem
    # (stripes alone can be ambiguous along the stripe direction).
    cell = max(8, size // 8)
    cross_band = (((xx // cell) + (yy // cell)) % 2 == 0) & (
        ((yy % cell) < cell // 3) | ((xx % cell) < cell // 3)
    )
    img[cross_band] = (92, 42, 32)

    return img


def generate_floor_texture(size: int = 256) -> np.ndarray:
    """Generate a high-contrast gray/blue tile floor texture."""
    img = np.full((size, size, 3), (182, 190, 200), dtype=np.uint8)
    tile = max(8, size // 8)
    line = max(1, size // 64)

    yy, xx = np.indices((size, size))
    checker = ((xx // tile) + (yy // tile)) % 2 == 0
    img[checker] = (132, 146, 166)

    grid = ((xx % tile) < line) | ((yy % tile) < line)
    img[grid] = (48, 56, 68)

    return img


def write_room_textures(directory: Path, size: int = 256) -> RoomTexturePaths:
    """Write procedural wall, obstacle, and floor PNG textures to ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = RoomTexturePaths(
        wall=directory / "wall.png",
        obstacle=directory / "obstacle.png",
        floor=directory / "floor.png",
    )
    Image.fromarray(generate_wall_texture(size=size)).save(paths.wall)
    Image.fromarray(generate_obstacle_texture(size=size)).save(paths.obstacle)
    Image.fromarray(generate_floor_texture(size=size)).save(paths.floor)
    return paths
