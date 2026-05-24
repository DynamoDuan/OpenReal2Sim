"""Shared utility: stamp a Q/A summary strip onto a panel image."""
from __future__ import annotations

import textwrap

import cv2
import numpy as np


def stamp_prompt(img: np.ndarray, prompt: str, *, width: int = 92) -> np.ndarray:
    """Return a copy of img (RGB) with a dark strip at the bottom showing the prompt."""
    img = img.copy()
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.42, 1

    lines: list[str] = []
    for paragraph in (prompt or "").splitlines():
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        lines.extend(textwrap.wrap(paragraph, width=width) or [paragraph])

    if not lines:
        return img

    strip_h = 14 + 16 * len(lines)
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - strip_h), (w, h), (0, 0, 0), -1)
    img = cv2.addWeighted(overlay, 0.6, img, 0.4, 0)

    y = h - strip_h + 13
    for line in lines:
        cv2.putText(img, line, (5, y), font, scale, (220, 220, 220), thick, cv2.LINE_AA)
        y += 16

    return img


def stamp_qa_below(
    img: np.ndarray,
    question_short: str,
    gt: str,
    pred: str,
    *,
    ok: bool | None = None,
    extra: str = "",
    prompt_full: str = "",
    wrap_width: int = 100,
) -> np.ndarray:
    """Append Q/A summary below img (RGB in/out) without covering existing content."""
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.42, 1

    lines: list[tuple[str, tuple[int, int, int]]] = []
    if prompt_full:
        for paragraph in (prompt_full or "").splitlines():
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            wrapped = textwrap.wrap(paragraph, width=wrap_width) or [paragraph]
            for i, line in enumerate(wrapped):
                prefix = "PROMPT: " if i == 0 else "        "
                lines.append((prefix + line, (220, 220, 220)))
    else:
        q_text = question_short if len(question_short) <= 90 else question_short[:87] + "..."
        lines.append(("Q: " + q_text, (220, 220, 220)))

    if ok is True:
        ans_color = (0, 255, 128)
        verdict = "correct"
    elif ok is False:
        ans_color = (255, 180, 80)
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
    out = np.zeros((h + strip_h, w, 3), dtype=np.uint8)
    out[:h] = img

    strip_bgr = cv2.cvtColor(out[h:h + strip_h], cv2.COLOR_RGB2BGR)
    cv2.rectangle(strip_bgr, (0, 0), (w, strip_h), (0, 0, 0), -1)
    y = 13
    for text, color_rgb in lines:
        color_bgr = (int(color_rgb[2]), int(color_rgb[1]), int(color_rgb[0]))
        cv2.putText(
            strip_bgr, text, (5, y), font, scale, color_bgr, thick, cv2.LINE_AA,
        )
        y += 16
    out[h:h + strip_h] = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2RGB)
    return out


def stamp_qa(
    img: np.ndarray,
    question_short: str,
    gt: str,
    pred: str,
    *,
    ok: bool | None = None,
    extra: str = "",
    prompt_full: str = "",
    wrap_width: int = 100,
) -> np.ndarray:
    """Return a copy of img (RGB) with a dark strip at the bottom showing Q/A info."""
    img = img.copy()
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.42, 1

    lines: list[tuple[str, tuple[int, int, int]]] = []
    if prompt_full:
        for paragraph in (prompt_full or "").splitlines():
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            wrapped = textwrap.wrap(paragraph, width=wrap_width) or [paragraph]
            for i, line in enumerate(wrapped):
                prefix = "PROMPT: " if i == 0 else "        "
                lines.append((prefix + line, (220, 220, 220)))
    else:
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
