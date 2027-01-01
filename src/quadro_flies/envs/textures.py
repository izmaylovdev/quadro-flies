"""Procedural high-contrast textures for classical computer vision and SLAM.

Classical vision algorithms (Optical Flow, feature matching, COLMAP) track
brightness gradients and corners between consecutive frames. Flat solid-color
walls give those algorithms nothing to lock onto, so we generate crisp,
deterministic patterns at runtime instead of committing binary PNG assets.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class RoomTexturePaths:
    """Filesystem paths to generated room texture PNGs."""

    wall: Path
    obstacle: Path
    floor: Path
    walls: tuple[Path, ...] = ()
    obstacles: tuple[Path, ...] = ()


def _smooth_noise(
    rng: np.random.Generator,
    size: int,
    grid_res: int,
    amplitude: float,
) -> np.ndarray:
    """Generate deterministic smooth 2D value noise in ``[-amplitude, +amplitude]``."""
    coarse = rng.uniform(-amplitude, amplitude, size=(grid_res, grid_res)).astype(np.float32)
    return cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC)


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


def generate_unique_wall_texture(size: int = 512, seed: int = 0) -> np.ndarray:
    """Generate a non-repeating, SIFT-friendly geometric wall texture.

    Global feature matching (COLMAP SIFT + Lowe's ratio test) fails when
    opposite walls share identical repeating tiles because descriptors collide
    (perceptual aliasing). Each ``seed`` produces a distinct base tint, smooth
    multi-scale surface grain, and asymmetric geometric "posters" across the
    whole wall while keeping crisp edges for classical optical flow.
    """
    rng = np.random.default_rng(1000 + int(seed) * 97)
    wall_tints = (
        (214, 222, 232),  # cool slate (+X wall)
        (228, 218, 206),  # warm sand  (-X wall)
        (212, 228, 220),  # sage mist  (+Y wall)
        (226, 214, 226),  # soft plum  (-Y wall)
    )
    palettes = (
        ((38, 86, 168), (22, 132, 128), (206, 98, 52), (48, 56, 72)),
        ((176, 68, 48), (198, 146, 38), (58, 108, 142), (62, 48, 42)),
        ((36, 126, 92), (48, 92, 152), (168, 82, 112), (44, 62, 54)),
        ((118, 64, 152), (188, 86, 66), (42, 122, 142), (56, 46, 66)),
    )
    base = np.array(wall_tints[seed % len(wall_tints)], dtype=np.float32)
    palette = palettes[seed % len(palettes)]

    img = np.broadcast_to(base, (size, size, 3)).copy()

    # Smooth multi-scale luminance grain gives every patch unique SIFT gradients.
    grain = (
        _smooth_noise(rng, size, 8, 16.0)
        + _smooth_noise(rng, size, 24, 11.0)
        + _smooth_noise(rng, size, 64, 7.0)
        + rng.normal(0.0, 4.0, size=(size, size)).astype(np.float32)
    )
    img += grain[..., None]
    out = np.clip(img, 0, 255).astype(np.uint8)

    # Subtle architectural panel lines at wall-specific offsets (non-repeating).
    line_col = tuple(int(max(0, c - 85)) for c in wall_tints[seed % len(wall_tints)])
    v_splits = np.linspace(size * 0.14, size * 0.86, 5) + rng.uniform(-size * 0.03, size * 0.03, 5)
    h_splits = np.linspace(size * 0.18, size * 0.82, 3) + rng.uniform(-size * 0.04, size * 0.04, 3)
    for vx in v_splits:
        cv2.line(out, (int(vx), 0), (int(vx), size - 1), line_col, 2)
    for hy in h_splits:
        cv2.line(out, (0, int(hy)), (size - 1, int(hy)), line_col, 2)

    # Non-repeating asymmetric geometric posters across a jittered 4x3 grid.
    margin = max(12, size // 28)
    cell_w = size // 4
    cell_h = size // 3
    for gy in range(3):
        for gx in range(4):
            cx = int((gx + 0.5) * cell_w + rng.uniform(-cell_w * 0.14, cell_w * 0.14))
            cy = int((gy + 0.5) * cell_h + rng.uniform(-cell_h * 0.14, cell_h * 0.14))
            half_w = int(rng.uniform(cell_w * 0.22, cell_w * 0.36))
            half_h = int(rng.uniform(cell_h * 0.22, cell_h * 0.36))
            x0 = max(margin, cx - half_w)
            y0 = max(margin, cy - half_h)
            x1 = min(size - margin, cx + half_w)
            y1 = min(size - margin, cy + half_h)
            col = palette[(gx * 3 + gy * 5 + seed) % len(palette)]
            accent = (242, 244, 248) if (gx + gy + seed) % 2 == 0 else (34, 38, 46)
            kind = int(rng.integers(0, 6))

            if kind == 0:
                # Framed rectangle with offset inner block.
                cv2.rectangle(out, (x0, y0), (x1, y1), col, -1)
                cv2.rectangle(out, (x0, y0), (x1, y1), (32, 36, 42), 2)
                ix0 = x0 + int((x1 - x0) * rng.uniform(0.16, 0.32))
                iy0 = y0 + int((y1 - y0) * rng.uniform(0.16, 0.34))
                ix1 = x1 - int((x1 - x0) * rng.uniform(0.28, 0.44))
                iy1 = y1 - int((y1 - y0) * rng.uniform(0.22, 0.38))
                if ix1 > ix0 + 4 and iy1 > iy0 + 4:
                    cv2.rectangle(out, (ix0, iy0), (ix1, iy1), accent, -1)
            elif kind == 1:
                # Asymmetric triangle poster.
                pts = np.array(
                    [
                        [x0, y1],
                        [x1, int(y0 + (y1 - y0) * rng.uniform(0.0, 0.45))],
                        [int(x0 + (x1 - x0) * rng.uniform(0.15, 0.55)), y0],
                    ],
                    dtype=np.int32,
                )
                cv2.fillConvexPoly(out, pts, col)
                cv2.polylines(out, [pts], True, (30, 34, 40), 2)
                cv2.circle(out, (cx, cy), max(4, min(half_w, half_h) // 3), accent, -1)
            elif kind == 2:
                # Concentric asymmetric bullseye + diagonal tick.
                r = max(8, min(x1 - x0, y1 - y0) // 2)
                cv2.circle(out, (cx, cy), r, col, -1)
                cv2.circle(out, (cx, cy), r, (28, 32, 38), 2)
                ox = int(rng.uniform(-r * 0.2, r * 0.2))
                oy = int(rng.uniform(-r * 0.2, r * 0.2))
                cv2.circle(out, (cx + ox, cy + oy), max(4, r // 2), accent, -1)
                cv2.line(out, (x0, y0), (cx, cy), (28, 32, 38), 3)
            elif kind == 3:
                # L-bracket with corner dot.
                thick = max(6, min(x1 - x0, y1 - y0) // 3)
                cv2.rectangle(out, (x0, y0), (x0 + thick, y1), col, -1)
                cv2.rectangle(out, (x0, y1 - thick), (x1, y1), col, -1)
                cv2.circle(out, (x1 - thick // 2, y0 + thick // 2), max(5, thick // 2), accent, -1)
                cv2.circle(out, (x1 - thick // 2, y0 + thick // 2), max(5, thick // 2), col, 2)
            elif kind == 4:
                # Diagonal stripe diamond.
                pts = np.array(
                    [[cx, y0], [x1, cy], [cx, y1], [x0, cy]],
                    dtype=np.int32,
                )
                cv2.fillConvexPoly(out, pts, col)
                cv2.polylines(out, [pts], True, (28, 32, 38), 2)
                cv2.line(out, (x0, cy), (x1, cy), accent, 3)
                cv2.circle(
                    out,
                    (cx, int((y0 + cy) * 0.5)),
                    max(4, min(half_w, half_h) // 4),
                    accent,
                    -1,
                )
            else:
                # Twin offset bars with contrasting square marker.
                bar_h = max(6, (y1 - y0) // 3)
                cv2.rectangle(out, (x0, y0), (x1 - bar_h, y0 + bar_h), col, -1)
                cv2.rectangle(out, (x0 + bar_h, y1 - bar_h), (x1, y1), col, -1)
                half_b = bar_h // 2
                cv2.rectangle(
                    out,
                    (cx - half_b, cy - half_b),
                    (cx + half_b, cy + half_b),
                    accent,
                    -1,
                )

    # Sparse high-contrast micro-corners for reliable keypoints at close range.
    for _ in range(48):
        px = int(rng.integers(8, size - 8))
        py = int(rng.integers(8, size - 8))
        sz = int(rng.integers(3, 8))
        c = palette[int(rng.integers(0, len(palette)))]
        cv2.rectangle(out, (px, py), (px + sz, py + sz), c, -1)

    return out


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


def generate_unique_obstacle_texture(size: int = 256, seed: int = 0) -> np.ndarray:
    """Generate a distinct, non-repeating warm-toned texture per obstacle."""
    rng = np.random.default_rng(2000 + int(seed) * 131)
    bases = (
        ((206, 88, 52), (242, 202, 118), (88, 38, 28)),
        ((186, 118, 42), (244, 224, 148), (72, 48, 26)),
        ((178, 68, 72), (236, 188, 162), (76, 30, 38)),
        ((164, 96, 56), (228, 206, 142), (58, 42, 32)),
    )
    c_base, c_hi, c_dark = bases[seed % len(bases)]
    img = np.full((size, size, 3), c_base, dtype=np.float32)

    yy, xx = np.indices((size, size))
    stripe_period = max(10, size // 7)
    if seed % 2 == 0:
        stripe = ((xx + yy) // (stripe_period // 2)) % 2 == 0
    else:
        stripe = ((xx - yy) // (stripe_period // 2)) % 2 == 0
    img[stripe] = c_hi

    img += (
        _smooth_noise(rng, size, 12, 12.0)
        + rng.normal(0.0, 4.0, size=(size, size)).astype(np.float32)
    )[..., None]
    out = np.clip(img, 0, 255).astype(np.uint8)

    # Asymmetric dark bands and unique corner markers to prevent aliasing.
    for _ in range(14):
        x0 = int(rng.integers(6, size - 24))
        y0 = int(rng.integers(6, size - 24))
        w = int(rng.integers(10, max(12, size // 5)))
        h = int(rng.integers(10, max(12, size // 5)))
        col = c_dark if rng.random() < 0.65 else (246, 246, 248)
        x1 = min(size - 2, x0 + w)
        y1 = min(size - 2, y0 + h)
        cv2.rectangle(out, (x0, y0), (x1, y1), col, -1)
        cv2.rectangle(out, (x0, y0), (x1, y1), (28, 22, 20), 2)

    return out


def generate_floor_texture(size: int = 256, seed: int = 0) -> np.ndarray:
    """Generate a high-contrast gray/blue tile floor texture with subtle tile variation."""
    rng = np.random.default_rng(3000 + int(seed) * 53)
    img = np.full((size, size, 3), (182, 190, 200), dtype=np.float32)
    tile = max(8, size // 8)
    line = max(1, size // 64)

    yy, xx = np.indices((size, size))
    ty = yy // tile
    tx = xx // tile
    checker = (tx + ty) % 2 == 0
    img[checker] = (132, 146, 166)

    # Subtle per-tile tonal variation and fine grain help SIFT disambiguate floor tiles.
    n_tiles = max(1, size // tile + 1)
    tile_jitter = rng.uniform(-16.0, 16.0, size=(n_tiles, n_tiles)).astype(np.float32)
    img += tile_jitter[ty, tx][..., None]
    img += _smooth_noise(rng, size, 24, 6.0)[..., None]

    out = np.clip(img, 0, 255).astype(np.uint8)
    grid = ((xx % tile) < line) | ((yy % tile) < line)
    out[grid] = (48, 56, 68)

    # Sparse non-repeating corner glyphs on a subset of tiles.
    glyph_cols = ((44, 78, 128), (58, 118, 108), (138, 86, 64))
    for gy in range(size // tile):
        for gx in range(size // tile):
            if rng.random() < 0.45:
                cx = gx * tile + int(rng.uniform(tile * 0.25, tile * 0.75))
                cy = gy * tile + int(rng.uniform(tile * 0.25, tile * 0.75))
                r = max(2, tile // 10)
                col = glyph_cols[int(rng.integers(0, len(glyph_cols)))]
                cv2.circle(out, (cx, cy), r, col, -1)

    return out


def generate_aruco_board_texture(
    marker_id: int,
    size: int = 256,
    dictionary_id: int = cv2.aruco.DICT_4X4_50,
    flip_horizontal: bool = False,
) -> np.ndarray:
    """Generate a high-contrast RGB ArUco signboard texture with quiet zone."""
    out_size = max(64, int(size))
    margin = max(12, out_size // 6)
    inner_size = max(32, out_size - 2 * margin)
    aruco_dict = cv2.aruco.getPredefinedDictionary(int(dictionary_id))
    marker_gray = cv2.aruco.generateImageMarker(aruco_dict, int(marker_id), inner_size)
    canvas = np.full((out_size, out_size), 255, dtype=np.uint8)
    canvas[margin : margin + inner_size, margin : margin + inner_size] = marker_gray
    if flip_horizontal:
        canvas = cv2.flip(canvas, 1)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)
    # Thin dark border around the outer white signboard edge.
    cv2.rectangle(rgb, (0, 0), (out_size - 1, out_size - 1), (36, 42, 52), 4)
    return rgb


def write_room_textures(
    directory: Path,
    size: int = 512,
    num_obstacles: int = 4,
) -> RoomTexturePaths:
    """Write procedural unique wall, obstacle, and floor PNG textures to ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    wall_paths: list[Path] = []
    for idx in range(4):
        wp = directory / f"wall_{idx}.png"
        Image.fromarray(generate_unique_wall_texture(size=size, seed=idx)).save(wp)
        wall_paths.append(wp)

    obs_count = max(1, int(num_obstacles))
    obs_size = max(128, size // 2)
    obs_paths: list[Path] = []
    for idx in range(obs_count):
        op = directory / f"obstacle_{idx}.png"
        Image.fromarray(generate_unique_obstacle_texture(size=obs_size, seed=idx)).save(op)
        obs_paths.append(op)

    floor_path = directory / "floor.png"
    Image.fromarray(generate_floor_texture(size=size, seed=0)).save(floor_path)

    return RoomTexturePaths(
        wall=wall_paths[0],
        obstacle=obs_paths[0],
        floor=floor_path,
        walls=tuple(wall_paths),
        obstacles=tuple(obs_paths),
    )
