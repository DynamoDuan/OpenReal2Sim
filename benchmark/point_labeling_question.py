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


def _compute_label_origins(
    image_shape: tuple[int, int, int],
    points_xy: Sequence[tuple[int, int]],
    labels: Sequence[str],
    *,
    font_scale: float,
    thickness: int,
    pad: int = 6,
) -> List[tuple[int, int]]:
    """Place labels near their own points with balanced top/bottom spacing."""
    h, w = image_shape[:2]
    n = len(points_xy)
    if n == 0:
        return []

    order = sorted(range(n), key=lambda i: (points_xy[i][0], points_xy[i][1]))
    origins: List[tuple[int, int]] = [(0, 0)] * n
    placed_boxes: List[tuple[int, int, int, int]] = []

    for rank, idx in enumerate(order):
        x, y = points_xy[idx]
        label = labels[idx]
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

        prefer_top = (rank % 2 == 0)
        top_y = y - 14
        bot_y = y + th + 16
        x_center = x - (tw // 2)
        # Small local nudges only, to keep each label tied to its own point.
        nudges = [0, 6, -6, 10, -10]
        candidates: List[tuple[int, int, int]] = []
        primary_y = top_y if prefer_top else bot_y
        secondary_y = bot_y if prefer_top else top_y
        for dx in nudges:
            candidates.append((x_center + dx, primary_y, 0))
        for dx in nudges:
            candidates.append((x_center + dx, secondary_y, 20))

        best_origin = (
            int(np.clip(x_center, 0, max(0, w - tw - pad))),
            int(np.clip(primary_y, th + pad, max(th + pad, h - base - pad))),
        )
        best_score = float("inf")

        for tx_raw, ty_raw, lane_penalty in candidates:
            tx = int(np.clip(tx_raw, 0, max(0, w - tw - pad)))
            ty = int(np.clip(ty_raw, th + pad, max(th + pad, h - base - pad)))
            box = (tx - pad, ty - th - pad, tx + tw + pad, ty + base + pad)
            overlap = 0
            for bx0, by0, bx1, by1 in placed_boxes:
                ix0, iy0 = max(box[0], bx0), max(box[1], by0)
                ix1, iy1 = min(box[2], bx1), min(box[3], by1)
                if ix1 > ix0 and iy1 > iy0:
                    overlap += (ix1 - ix0) * (iy1 - iy0)
            shift_penalty = abs(tx - x_center)
            score = overlap * 1_000_000.0 + lane_penalty + shift_penalty
            if score < best_score:
                best_score = score
                best_origin = (tx, ty)

        tx, ty = best_origin
        placed_boxes.append((tx - pad, ty - th - pad, tx + tw + pad, ty + base + pad))
        origins[idx] = best_origin

    return origins


def farthest_point_sample(points_xy: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """FPS in pixel space. ``points_xy`` shape [N, 2] with columns (x, y)."""
    n = points_xy.shape[0]
    if n == 0:
        return np.empty((0, 2), dtype=np.int32)
    if n <= k:
        return points_xy.astype(np.int32)

    first_idx = int(rng.integers(0, n))
    selected = [first_idx]
    min_dist2 = np.sum((points_xy - points_xy[first_idx]) ** 2, axis=1)
    for _ in range(1, k):
        next_idx = int(np.argmax(min_dist2))
        selected.append(next_idx)
        d2 = np.sum((points_xy - points_xy[next_idx]) ** 2, axis=1)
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
    interior_kernel = np.ones((7, 7), dtype=np.uint8)
    exterior_kernel = np.ones((11, 11), dtype=np.uint8)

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
    selected_off = farthest_point_sample(off_pts_xy, max(0, num_off), rng)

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


def annotate_q5_points(rgb: np.ndarray, candidates: Sequence[Dict[str, Any]]) -> np.ndarray:
    img = rgb.copy()
    labels = [str(c["label"]) for c in candidates]
    points = [(int(c["pixel_coords"][0]), int(c["pixel_coords"][1])) for c in candidates]
    label_origins = _compute_label_origins(
        img.shape,
        points,
        labels,
        font_scale=0.85,
        thickness=2,
        pad=6,
    )
    for c, (tx, ty) in zip(candidates, label_origins):
        x, y = c["pixel_coords"]
        label = str(c["label"])
        color = (255, 255, 0)
        cv2.circle(img, (x, y), 10, color, 3)
        cv2.circle(img, (x, y), 3, color, -1)
        cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
    return img


def build_q5_prompt(question: str, labels: Sequence[str]) -> str:
    return (
        "You are given an RGB image with labeled pixel candidates.\n"
        "Select every label that lies on the manipulated object.\n\n"
        f"Question: {question}\n"
        f"Candidate labels: {', '.join(labels)}\n\n"
        "Output format requirements:\n"
        "- Use only labels from the candidate list\n"
        "- Use uppercase letters\n"
        "- Sort labels alphabetically\n"
        "- Comma-separated, no spaces\n"
        "- If none are valid, return NONE\n\n"
        "Return exactly one line:\n"
        "Answer: <labels or NONE>\n"
        "Example 1: Answer: A,C\n"
        "Example 2: Answer: NONE"
    )


def parse_q5_multi_labels(response: str, valid_labels: Sequence[str]) -> List[str]:
    valid_set = {lb.upper() for lb in valid_labels}
    text = response.upper()
    answer_idx = text.rfind("ANSWER")
    if answer_idx >= 0:
        text = text[answer_idx:]

    tokens = re.findall(r"\b([A-Z])\b", text)
    if not tokens:
        tokens = re.findall(r"[A-Z]", text)
    picked: List[str] = []
    for t in tokens:
        if t in valid_set and t not in picked:
            picked.append(t)
    return picked


def run_point_labeling_question(
    pipeline: Any,
    task_config: Dict[str, Any],
    key: str,
    rng: np.random.Generator,
    num_on: int = 3,
    num_off: int = 3,
) -> bool:
    """
    Ask which labeled pixels are on the manipulated object. Appends to ``question_history``.

    Uses current ``pipeline.get_camera_data()`` (same moment as the rest of the pick-place
    flow — typically the post-grasp view).
    """
    from benchmark.grasp_question import object_name_from_task_config

    cam = pipeline.get_camera_data()
    rgb = cam.get("rgb")
    object_mask = cam.get("segmask")
    if rgb is None or object_mask is None or not isinstance(object_mask, np.ndarray):
        print("    [INFO] Q5 skipped: no rgb/segmask")
        return False
    if int(np.max(object_mask)) == 0:
        print("    [INFO] Q5 skipped: empty object segmask")
        return False

    try:
        candidates = sample_mask_point_candidates(object_mask, num_on, num_off, rng)
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Q5 sample failed: {e}")
        return False

    annotated = annotate_q5_points(rgb, candidates)
    labels = [str(c["label"]) for c in candidates]
    gt_labels = [str(c["label"]) for c in candidates if bool(c["on_manipulated_object"])]
    oname = object_name_from_task_config(key, task_config)
    question = f"Which points are on the manipulated object ({oname})?"
    prompt = build_q5_prompt(question, labels)

    try:
        response = pipeline._query_vlm(annotated, prompt)  # noqa: SLF001
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Q5 VLM query failed: {e}")
        return False

    pred_labels = parse_q5_multi_labels(response, labels)
    gt_set = set(gt_labels)
    pred_set = set(pred_labels)
    exact = gt_set == pred_set
    prec = float(len(gt_set & pred_set) / max(1, len(pred_set)))
    rec = float(len(gt_set & pred_set) / max(1, len(gt_set)))

    out_dir = Path(pipeline.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        cv2.imwrite(str(out_dir / "point_labeling_annotated.png"), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
    except Exception:
        pass

    entry: Dict[str, Any] = {
        "question_type": "point_labeling",
        "floating": True,
        "ground_truth_note": "segmentation mask, not PDDL",
        "question": question,
        "labels": labels,
        "ground_truth_labels": gt_labels,
        "predicted_labels": pred_labels,
        "exact_match": exact,
        "precision": prec,
        "recall": rec,
        "raw_response": response,
        "num_on": int(num_on),
        "num_off": int(num_off),
    }
    pipeline.question_history.append(entry)
    print(
        f"    [INFO] Q5 (floating): exact_match={exact} precision={prec:.3f} recall={rec:.3f} "
        f"gt={gt_labels} pred={pred_labels}"
    )
    return True