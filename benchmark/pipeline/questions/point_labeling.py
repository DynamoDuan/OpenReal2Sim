"""
Point labeling question: which labeled points lie on the manipulated object mask.

Multi-label VLM question used as a floating pass during ``run_benchmark``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Sequence

import cv2
import numpy as np


def farthest_point_sample(
    points_xy: np.ndarray,
    k: int,
    rng: np.random.Generator,
    init_points: Optional[np.ndarray] = None,
) -> np.ndarray:
    """FPS in pixel space. ``points_xy`` shape [N, 2] with columns (x, y).

    If ``init_points`` is given, the picks are kept maximally far from those
    too (used so off-object dots don't land near the on-object dots).
    """
    n = points_xy.shape[0]
    if n == 0 or k <= 0:
        return np.empty((0, 2), dtype=np.int32)
    if n <= k:
        return points_xy.astype(np.int32)

    pts = points_xy.astype(np.float64)
    if init_points is not None and len(init_points) > 0:
        init = np.asarray(init_points, dtype=np.float64)
        min_dist2 = np.min(((pts[:, None, :] - init[None, :, :]) ** 2).sum(-1), axis=1)
        selected = []
    else:
        first_idx = int(rng.integers(0, n))
        selected = [first_idx]
        min_dist2 = np.sum((pts - pts[first_idx]) ** 2, axis=1)
    while len(selected) < k:
        next_idx = int(np.argmax(min_dist2))
        selected.append(next_idx)
        d2 = np.sum((pts - pts[next_idx]) ** 2, axis=1)
        min_dist2 = np.minimum(min_dist2, d2)
    return points_xy[selected].astype(np.int32)


def sample_mask_point_candidates(
    object_mask: np.ndarray,
    num_on: int,
    num_off: int,
    rng: np.random.Generator,
) -> List[Dict[str, Any]]:
    h, w = object_mask.shape
    border_margin = max(30, int(round(min(h, w) * 0.08)))
    # Proportion-based erosion: kernel scales with object bounding box (~12% of shorter side)
    _ys_tmp, _xs_tmp = np.where(np.asarray(object_mask) > 0)
    if len(_xs_tmp) > 0:
        _bbox_min = min(int(_xs_tmp.max()) - int(_xs_tmp.min()) + 1,
                        int(_ys_tmp.max()) - int(_ys_tmp.min()) + 1)
        _k = max(3, int(round(_bbox_min * 0.12)))
        _k = _k + (1 if _k % 2 == 0 else 0)
    else:
        _k = 7
    interior_kernel = np.ones((_k, _k), dtype=np.uint8)
    # Keep off-object dots a clear gap (~20px) away from the object, not hugging
    # its edge.
    _gap = 20
    exterior_kernel = np.ones((2 * _gap + 1, 2 * _gap + 1), dtype=np.uint8)

    mask_on = object_mask.astype(np.uint8)
    mask_on_interior = cv2.erode(mask_on, interior_kernel, iterations=1)
    if int(mask_on_interior.sum()) == 0:
        mask_on_interior = mask_on

    mask_on_dilated = cv2.dilate(mask_on, exterior_kernel, iterations=1)
    mask_off_region_global = (1 - mask_on_dilated).astype(np.uint8)

    ys_obj, xs_obj = np.where(mask_on > 0)
    near_object_region = np.zeros((h, w), dtype=np.uint8)
    if len(xs_obj) > 0:
        x_min, x_max = int(xs_obj.min()), int(xs_obj.max())
        y_min, y_max = int(ys_obj.min()), int(ys_obj.max())
        expand = max(40, int(round(min(h, w) * 0.14)))
        nx0 = int(np.clip(x_min - expand, 0, w - 1))
        nx1 = int(np.clip(x_max + expand + 1, 0, w))
        ny0 = int(np.clip(y_min - expand, 0, h - 1))
        ny1 = int(np.clip(y_max + expand + 1, 0, h))
        near_object_region[ny0:ny1, nx0:nx1] = 1
    else:
        near_object_region[:, :] = 1

    valid_region = np.zeros((h, w), dtype=np.uint8)
    y0, y1 = border_margin, max(border_margin, h - border_margin)
    x0, x1 = border_margin, max(border_margin, w - border_margin)
    valid_region[y0:y1, x0:x1] = 1

    mask_on_final = (mask_on_interior & valid_region).astype(np.uint8)
    mask_off_final = (mask_off_region_global & near_object_region & valid_region).astype(np.uint8)
    if int(mask_on_final.sum()) == 0:
        mask_on_final = mask_on_interior
    if int(mask_off_final.sum()) == 0:
        mask_off_final = (mask_off_region_global & valid_region).astype(np.uint8)
    if int(mask_off_final.sum()) == 0:
        mask_off_final = mask_off_region_global

    ys_on, xs_on = np.where(mask_on_final > 0)
    ys_off, xs_off = np.where(mask_off_final > 0)

    on_pts_xy = np.stack([xs_on, ys_on], axis=1) if len(xs_on) > 0 else np.empty((0, 2), dtype=np.int32)
    off_pts_xy = np.stack([xs_off, ys_off], axis=1) if len(xs_off) > 0 else np.empty((0, 2), dtype=np.int32)

    selected_on = farthest_point_sample(on_pts_xy, max(0, num_on), rng)
    # Off-object dots are spread from each other AND from the on-object dots so
    # nothing overlaps.
    selected_off = farthest_point_sample(
        off_pts_xy, max(0, num_off), rng,
        init_points=selected_on if selected_on.shape[0] > 0 else None,
    )

    if selected_on.shape[0] == 0 and num_on > 0:
        selected_on = np.array([[w // 2, h // 2]], dtype=np.int32)
    if selected_off.shape[0] == 0 and num_off > 0:
        fx = int(np.clip(w // 2 - 80, border_margin, max(border_margin, w - border_margin - 1)))
        fy = int(np.clip(h // 2 - 80, border_margin, max(border_margin, h - border_margin - 1)))
        selected_off = np.array([[fx, fy]], dtype=np.int32)

    candidates: List[Dict[str, Any]] = []
    for x, y in selected_on:
        candidates.append({"pixel_coords": (int(x), int(y)), "on_manipulated_object": True})
    for x, y in selected_off:
        candidates.append({"pixel_coords": (int(x), int(y)), "on_manipulated_object": False})

    rng.shuffle(candidates)
    labels = [chr(ord("A") + i) for i in range(len(candidates))]
    for idx, c in enumerate(candidates):
        c["label"] = labels[idx]
    return candidates


# Distinct dot colors (RGB). Points are distinguished by color, not letters.
POINT_COLORS: List[tuple] = [
    ("red", (220, 30, 30)),
    ("green", (30, 180, 30)),
    ("blue", (40, 90, 240)),
    ("yellow", (235, 200, 30)),
    ("magenta", (220, 40, 220)),
    ("cyan", (30, 200, 210)),
]


def annotate_colored_points(rgb: np.ndarray, candidates: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Draw each candidate as a filled dot in its own color (white halo for contrast)."""
    img = rgb.copy()
    for c in candidates:
        x, y = c["pixel_coords"]
        col = c["color_rgb"]
        cv2.circle(img, (int(x), int(y)), 6, (255, 255, 255), -1)
        cv2.circle(img, (int(x), int(y)), 4, col, -1)
    return img


# Sentinel option meaning "no dot lies on the manipulated object".
NONE_OPT = ("__none__",)


def _opt_text(opt) -> str:
    return "none (no dot is on the object)" if opt == NONE_OPT else ", ".join(opt)


def _parse_choice_letter(response: str) -> Optional[str]:
    m = re.search(r"Answer:\s*([A-Da-d])", response)
    if not m:
        m = re.search(r"\b([A-Da-d])\b", response)
    return m.group(1).upper() if m else None


def _build_color_options(correct_set, all_colors: List[str], rng: np.random.Generator):
    """4 distinct options including the correct one and always a 'none' choice.

    ``correct_set`` is a tuple of color names (the on-object dots) or ``NONE_OPT``
    when no dot lies on the object.
    """
    import itertools

    pool = []
    for r in (1, 2):
        for combo in itertools.combinations(sorted(all_colors), r):
            pool.append(tuple(sorted(combo)))
    pool.append(NONE_OPT)
    # de-dup, drop the correct one, shuffle
    seen = {correct_set}
    uniq = []
    order = list(range(len(pool)))
    rng.shuffle(order)
    for i in order:
        s = pool[i]
        if s not in seen:
            seen.add(s)
            uniq.append(s)

    options = [correct_set]
    # Always offer "none" as a choice (as the answer, or as a distractor).
    if correct_set != NONE_OPT:
        options.append(NONE_OPT)
    for s in uniq:
        if len(options) >= 4:
            break
        if s != NONE_OPT and s not in options:
            options.append(s)
    return options[:4], correct_set


def run_point_labeling_question(
    pipeline: Any,
    task_config: Dict[str, Any],
    key: str,
    rng: np.random.Generator,
    n_points: int = 5,
    **_legacy: Any,
) -> bool:
    """
    Multiple-choice point labeling. ``n_points`` colored dots are drawn (at most 2 on
    the manipulated object, the rest off). Four options A-D each list 1-2 colors; the
    VLM picks the option whose colors are exactly the dots that lie on the object.
    """
    cam = pipeline.get_camera_data()
    rgb = cam.get("rgb")
    object_mask = cam.get("segmask")
    if rgb is None or object_mask is None or not isinstance(object_mask, np.ndarray):
        print("    [INFO] Q3 skipped: no rgb/segmask")
        return False

    mask2d = np.asarray(object_mask) > 0
    if mask2d.ndim == 3:
        mask2d = mask2d[..., 0]
    mask_area = int(mask2d.sum())

    n_points = max(3, min(int(n_points), len(POINT_COLORS)))
    # Number of on-object dots scales with how much of the object is visible:
    #   large mask -> 2, small -> 1, barely-visible/occluded -> 0 ("none").
    # Don't default to 0 just because the object is small.
    if mask_area < 150:
        n_on = 0
    elif mask_area < 2500:
        n_on = 1
    else:
        n_on = 2
    n_off = n_points - n_on
    try:
        candidates = sample_mask_point_candidates(object_mask, n_on, n_off, rng)
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Q3 sample failed: {e}")
        return False

    on_pts = [c for c in candidates if c["on_manipulated_object"]][:2]
    off_pts = [c for c in candidates if not c["on_manipulated_object"]]
    if not off_pts:
        print("    [INFO] Q3 skipped: no off-object points to sample")
        return False
    pts = on_pts + off_pts[: n_points - len(on_pts)]
    order = list(range(len(pts)))
    rng.shuffle(order)
    pts = [pts[i] for i in order]
    for i, c in enumerate(pts):
        c["color_name"], c["color_rgb"] = POINT_COLORS[i]

    on_colors = [c["color_name"] for c in pts if c["on_manipulated_object"]]
    correct_set = tuple(sorted(on_colors)) if on_colors else NONE_OPT
    all_colors = [c["color_name"] for c in pts]
    options, correct_set = _build_color_options(correct_set, all_colors, rng)
    opt_order = list(range(len(options)))
    rng.shuffle(opt_order)
    options = [options[i] for i in opt_order]
    labels = ["A", "B", "C", "D"]
    correct_letter = labels[options.index(correct_set)]

    annotated = annotate_colored_points(rgb, pts)
    td = task_config.get("task_desc")
    if isinstance(td, (list, tuple)):
        td = " ".join(str(x) for x in td)
    td = (td or "").strip()
    task_head = f"Task: {td}\n\n" if td else ""
    opt_lines = "\n".join(f"{labels[i]}) {_opt_text(opt)}" for i, opt in enumerate(options))
    prompt = (
        task_head
        + f"The image shows {len(pts)} colored dots: {', '.join(all_colors)}.\n"
        "Which option lists exactly the dot(s) that lie ON the manipulated object? "
        "If none of the dots are on it, choose the 'none' option.\n\n"
        f"{opt_lines}\n\n"
        "Your final answer must be on the last line in the format: Answer: <A|B|C|D>"
    )

    try:
        response = pipeline._query_vlm(annotated, prompt, use_history=False)  # noqa: SLF001
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Q3 VLM query failed: {e}")
        return False

    pred = _parse_choice_letter(response)
    ok = pred == correct_letter

    out_dir = Path(pipeline.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Per-settle index so each settle node keeps its own files (no overwrite).
    n = int(getattr(pipeline, "_settle_idx", 0))
    pipeline._settle_idx = n + 1
    try:
        from benchmark.pipeline.questions.qa_overlay import stamp_qa
        _opt_summary = ", ".join(f"{labels[i]}={_opt_text(opt)}" for i, opt in enumerate(options))
        _q_short = f"Which dot(s) on object? ({_opt_summary})"
        _gt_str = f"{correct_letter} ({_opt_text(options[labels.index(correct_letter)])})" if correct_letter in labels else correct_letter
        _pred_str = f"{pred} ({_opt_text(options[labels.index(pred)])})" if pred and pred in labels else (pred or "?")
        annotated_qa = stamp_qa(annotated, _q_short, _gt_str, _pred_str, ok=ok)
        cv2.imwrite(str(out_dir / f"point_labeling_{n:02d}.png"), cv2.cvtColor(annotated_qa, cv2.COLOR_RGB2BGR))
        # Target-object (manipulated) mask at this settle — binary + overlay.
        _mm = mask2d
        cv2.imwrite(str(out_dir / f"target_mask_{n:02d}.png"), (_mm.astype(np.uint8) * 255))
        _dbg = annotated.copy()
        _dbg[_mm] = (0.5 * _dbg[_mm] + 0.5 * np.array([255, 0, 255])).astype(_dbg.dtype)
        cv2.imwrite(str(out_dir / f"target_mask_overlay_{n:02d}.png"), cv2.cvtColor(_dbg, cv2.COLOR_RGB2BGR))
    except Exception:
        pass

    entry: Dict[str, Any] = {
        "question_type": "point_labeling",
        "floating": True,
        "ground_truth_note": "segmentation mask, not PDDL",
        "on_object_colors": on_colors,
        "options": {labels[i]: _opt_text(opt) for i, opt in enumerate(options)},
        "ground_truth_letter": correct_letter,
        "predicted_letter": pred,
        "correct": ok,
        "raw_response": response,
    }
    pipeline.question_history.append(entry)
    print(
        f"    [INFO] Q3 (floating): VLM={pred} GT={correct_letter} "
        f"(on-object={on_colors or 'none'}) -> {'ok' if ok else 'mismatch'}"
    )
    return ok