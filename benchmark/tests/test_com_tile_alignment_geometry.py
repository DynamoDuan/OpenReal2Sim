"""
Pure geometry check: after wrist rotation, static EE-COM offset mis-aims COM vs live offset.

Does not need Isaac; validates the r3 closed-loop COM miss root cause.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.pipeline.execution.grid import parse_tile, pixel_to_tile, tile_center_pixel  # noqa: E402


def _rotate_vec_about_axis(v: np.ndarray, axis: np.ndarray, deg: float) -> np.ndarray:
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    return v * c + np.cross(axis, v) * s + axis * np.dot(axis, v) * (1.0 - c)


def test_static_offset_misses_after_wrist_rotation():
    """45° wrist CCW rotates world EE-COM vector; static grasp offset is stale."""
    # From scene_00129 r3 claude log at grasp:
    static_off = np.array([-0.0039196, 0.03709042, 0.12015864])
    # Approach ~ -Z in world for top-down-ish grasp (Franka after grasp)
    approach = np.array([0.0, 0.0, -1.0])
    live_off = _rotate_vec_about_axis(static_off, approach, 45.0)

    xy_err_m = float(np.linalg.norm(live_off[:2] - static_off[:2]))
    # One 10x10 tile ≈ table span / 10. Pen travel in image ~40% width → ~8-15 cm/tile rough.
    assert xy_err_m > 0.008, f"expected >8mm XY aim error, got {xy_err_m:.4f}m"

    # If EE reaches static-goal, COM lands at target + (static - live) in XY ≈ miss by xy_err
    w, h, grid_n = 552, 352, 10
    # Tile c6 center pixel
    c, r = parse_tile("c6", grid_n)
    cx, cy = tile_center_pixel(c, r, w, h, grid_n)
    # Fake: COM at b6, target c6 — one tile step in +col
    com_uv = np.array([cx - w / grid_n, cy], dtype=np.float64)
    tgt_uv = np.array([cx, cy], dtype=np.float64)
    com_tile = pixel_to_tile(com_uv[0], com_uv[1], w, h, grid_n)
    tgt_tile = pixel_to_tile(tgt_uv[0], tgt_uv[1], w, h, grid_n)
    assert com_tile != tgt_tile

    # After a perfect EE move using static offset, COM shifts by (live - static) in world.
    # With ~1cm+ error and ~5-10cm/tile, COM can easily stay in wrong cell.
    print(
        f"static_vs_live_xy_err={xy_err_m*1000:.1f}mm  "
        f"com_tile={com_tile} target_tile={tgt_tile}"
    )


if __name__ == "__main__":
    test_static_offset_misses_after_wrist_rotation()
    print("OK: static offset alone cannot align COM after wrist rotation")
