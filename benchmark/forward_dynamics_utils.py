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
