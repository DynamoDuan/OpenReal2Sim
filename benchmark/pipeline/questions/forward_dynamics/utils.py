"""
Pure utility functions for forward dynamics questions with no Isaac / GPU dependencies.

Imported by both ``forward_dynamics_question`` and unit tests.
"""

from __future__ import annotations

import cv2
import numpy as np


def rgb_is_informative(rgb: np.ndarray) -> bool:
    """Reject near-uniform / empty camera buffers (grid-only RTX tile detection)."""
    if rgb is None or rgb.size == 0:
        return False
    g = np.asarray(rgb, dtype=np.float64).mean(axis=-1) if rgb.ndim == 3 else np.asarray(rgb, dtype=np.float64)
    if g.size < 16:
        return False
    if float(np.std(g)) < 1.5 or float(g.max() - g.min()) < 2.0:
        return False
    h, w = g.shape[0], g.shape[1]
    c = g[h // 5 : 4 * h // 5, w // 5 : 4 * w // 5]
    lap = cv2.Laplacian(c.astype(np.float32), cv2.CV_32F)
    return float(lap.var()) >= 5.0


def letterbox_resize_rgb(
    rgb: np.ndarray,
    out_w: int,
    out_h: int,
    *,
    fill: tuple[int, int, int] = (28, 28, 32),
) -> np.ndarray:
    """Fit ``rgb`` inside ``out_w``x``out_h`` preserving aspect ratio (no stretch)."""
    img = np.asarray(rgb, dtype=np.uint8)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.shape[-1] == 4:
        img = img[:, :, :3]
    h, w = int(img.shape[0]), int(img.shape[1])
    ow, oh = max(1, int(out_w)), max(1, int(out_h))
    scale = min(ow / float(w), oh / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.full((oh, ow, 3), fill, dtype=np.uint8)
    y0, x0 = (oh - nh) // 2, (ow - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = resized
    return out


def composite_top_height(rgb: np.ndarray, bottom_w: int, *, min_h: int = 160) -> int:
    """Top-strip height so camera RGB letterboxes to ``bottom_w`` without side pillarboxing."""
    cam_h, cam_w = np.asarray(rgb).shape[:2]
    if cam_w <= 0:
        return min_h
    return max(int(round(bottom_w * cam_h / float(cam_w))), min_h)
