"""Shared utility: stamp a Q/A summary strip onto a panel image."""
from __future__ import annotations

import cv2
import numpy as np


def stamp_qa(
    img: np.ndarray,
    question_short: str,
    gt: str,
    pred: str,
    *,
    ok: bool | None = None,
    extra: str = "",
) -> np.ndarray:
    """Return a copy of img (RGB) with a dark strip at the bottom showing Q/A info."""
    img = img.copy()
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.42, 1

    lines = []
    q_text = question_short if len(question_short) <= 90 else question_short[:87] + "..."
    lines.append(("Q: " + q_text, (220, 220, 220)))

    if ok is True:
        ans_color = (0, 255, 128)
        verdict = "correct"
    elif ok is False:
        ans_color = (80, 180, 255)
        verdict = "wrong"
    else:
        ans_color = (200, 200, 200)
        verdict = ""

    ans_text = f"GT: {gt}   PRED: {pred}"
    if verdict:
        ans_text += f"   [{verdict}]"
    lines.append((ans_text, ans_color))

    if extra:
        lines.append((extra, (160, 160, 160)))

    strip_h = 14 + 16 * len(lines)
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - strip_h), (w, h), (0, 0, 0), -1)
    img = cv2.addWeighted(overlay, 0.6, img, 0.4, 0)

    y = h - strip_h + 13
    for text, color in lines:
        cv2.putText(img, text, (5, y), font, scale, color, thick, cv2.LINE_AA)
        y += 16

    return img
