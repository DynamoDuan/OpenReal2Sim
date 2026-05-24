"""Q5 forward-dynamics debug panels (ref vs GT motion panel overlay)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from benchmark.pipeline.questions.forward_dynamics.utils import letterbox_resize_rgb


def build_forward_dynamics_debug_panel(
    ref_rgb: np.ndarray,
    query_rgb: np.ndarray,
    gt_panel_rgb: np.ndarray,
    *,
    correct_label: str,
    correct_motion: str,
    gt_overlay_rgb: Optional[np.ndarray] = None,
    blend_alpha: float = 0.5,
) -> np.ndarray:
    """3-panel debug: [REF+arrow | GT panel | 50/50 ref+GT overlay].

    All panels use letterbox resize at native camera aspect ratio (no squash).
    ``gt_overlay_rgb`` should be the raw camera render; ``gt_panel_rgb`` may include
    the colored MCQ border for the middle panel.
    """
    ref = np.asarray(ref_rgb, dtype=np.uint8)
    query = np.asarray(query_rgb, dtype=np.uint8)
    gt = np.asarray(gt_panel_rgb, dtype=np.uint8)
    gt_ov = np.asarray(gt_overlay_rgb if gt_overlay_rgb is not None else gt_panel_rgb, dtype=np.uint8)
    if ref.ndim == 2:
        ref = np.stack([ref, ref, ref], axis=-1)
    if query.ndim == 2:
        query = np.stack([query, query, query], axis=-1)
    if gt.ndim == 2:
        gt = np.stack([gt, gt, gt], axis=-1)
    if gt_ov.ndim == 2:
        gt_ov = np.stack([gt_ov, gt_ov, gt_ov], axis=-1)

    cam_h, cam_w = ref.shape[:2]
    thumb_w = max(cam_w, 480)
    thumb_h = max(int(round(thumb_w * cam_h / float(cam_w))), 1)

    p1 = letterbox_resize_rgb(query, thumb_w, thumb_h)
    p2 = letterbox_resize_rgb(gt, thumb_w, thumb_h)
    ref_lb = letterbox_resize_rgb(ref, thumb_w, thumb_h)
    gt_lb = letterbox_resize_rgb(gt_ov, thumb_w, thumb_h)
    p3 = cv2.addWeighted(ref_lb, blend_alpha, gt_lb, 1.0 - blend_alpha, 0.0)

    panel = np.hstack([p1, p2, p3])
    bgr = cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)
    labels = [
        "REF+arrow (native aspect)",
        f"GT {correct_label} ({correct_motion})",
        f"overlay ref+GT ({int(blend_alpha * 100)}%)",
    ]
    for i, label in enumerate(labels):
        cv2.putText(
            bgr,
            label,
            (i * thumb_w + 6, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_forward_dynamics_debug(
    pipeline: Any,
    *,
    seq: int,
    ref_rgb: np.ndarray,
    query_rgb: np.ndarray,
    gt_panel_rgb: np.ndarray,
    correct_label: str,
    correct_motion: str,
    gt_overlay_rgb: Optional[np.ndarray] = None,
    pred: Optional[str] = None,
    ok: Optional[bool] = None,
) -> None:
    """Write ``forward_dynamics_debug_{seq:04d}.png`` when debug flag is on."""
    if not getattr(pipeline, "forward_dynamics_debug", False):
        return
    try:
        dbg = build_forward_dynamics_debug_panel(
            ref_rgb,
            query_rgb,
            gt_panel_rgb,
            correct_label=correct_label,
            correct_motion=correct_motion,
            gt_overlay_rgb=gt_overlay_rgb,
        )
        out = pipeline.output_dir / f"forward_dynamics_debug_{seq:04d}.png"
        bgr = cv2.cvtColor(dbg, cv2.COLOR_RGB2BGR)
        extra = ""
        if pred is not None:
            extra = f"PRED={pred}"
            if ok is True:
                extra += " [ok]"
            elif ok is False:
                extra += " [miss]"
        if extra:
            cv2.putText(
                bgr,
                extra,
                (8, bgr.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )
        cv2.imwrite(str(out), bgr)
        print(f"    [INFO] Q5 debug saved: {Path(out).name}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Q5 debug save failed: {e}", flush=True)
