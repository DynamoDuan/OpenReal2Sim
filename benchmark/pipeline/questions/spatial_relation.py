"""
Spatial relation floating VQA (camera frame).

Two modes depending on mask overlap:

  No overlap → 4-choice: GT (most prominent from 2D image offset) + 3 definitely-wrong options
               (wrong side of each of the 3 axes — all guaranteed incorrect)
               GT is left/right if |img_dx| >= |img_dy|, else front/back.

  Overlap    → 4-choice: GT determined by dominant 3-axis displacement.
               left/right and front/back use camera-frame vec (already orientation-aware);
               above/below uses world z when end_effector is involved, else bbox ymin diff.
               Dominant axis wins, so front-approach grasps correctly resolve to front/back.
"""

from __future__ import annotations

import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from benchmark.pipeline.questions.simple_position_vqa import SimplePositionVQA


def _annotate_spatial_image(
    rgb: np.ndarray,
    question: str,
    label_to_phrase: Dict[str, str],
    gt_letter: str,
    pred_letter: Optional[str],
    overlap: bool,
    gt_axis: str,
    bbox1=None,
    bbox2=None,
    obj1: str = "",
    obj2: str = "",
) -> np.ndarray:
    img = rgb.copy()
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # draw bboxes
    colors = {"obj1": (0, 255, 0), "obj2": (255, 165, 0)}
    for bbox, name, color in [(bbox1, obj1, colors["obj1"]), (bbox2, obj2, colors["obj2"])]:
        if bbox is not None:
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, name, (x1, max(y1 - 4, 12)), font, 0.45, color, 1, cv2.LINE_AA)

    # dark overlay strip at bottom
    strip_h = 18 + 18 * (len(label_to_phrase) + 2)
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - strip_h), (w, h), (0, 0, 0), -1)
    img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)

    y = h - strip_h + 14
    # question (truncated to fit)
    q_text = f"Q: {question}"
    if len(q_text) > 80:
        q_text = q_text[:77] + "..."
    cv2.putText(img, q_text, (6, y), font, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    y += 16
    cv2.putText(img, f"overlap={overlap}  gt_axis={gt_axis}", (6, y), font, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
    y += 16

    for lbl, phrase in sorted(label_to_phrase.items()):
        is_gt = lbl == gt_letter
        is_pred = lbl == pred_letter
        if is_gt and is_pred:
            color = (0, 255, 128)
            marker = f"{lbl}) {phrase}  << GT + PRED"
        elif is_gt:
            color = (0, 255, 0)
            marker = f"{lbl}) {phrase}  << GT"
        elif is_pred:
            color = (0, 100, 255)
            marker = f"{lbl}) {phrase}  << PRED"
        else:
            color = (180, 180, 180)
            marker = f"{lbl}) {phrase}"
        cv2.putText(img, marker, (6, y), font, 0.40, color, 1, cv2.LINE_AA)
        y += 16

    return img


def _parse_mcq_letter(response: str, n: int) -> Optional[str]:
    letters = [chr(ord("A") + i) for i in range(n)]
    m = re.search(r"Answer:\s*([A-Za-z])", response, re.IGNORECASE)
    if m and m.group(1).upper() in letters:
        return m.group(1).upper()
    for ch in letters:
        if re.search(rf"\b{ch}\b", response, re.IGNORECASE):
            return ch
    return None


_PAIR_PIXEL_TOL_PX = 20.0
_PAIR_PIXEL_TOL_NORM = 0.04


def _normalize_obj_pair(obj1: str, obj2: str) -> Tuple[str, str]:
    a, b = str(obj1), str(obj2)
    return (a, b) if a <= b else (b, a)


def _spatial_history_records(pipeline: Any) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for entry in getattr(pipeline, "question_history", []) or []:
        if entry.get("question_type") != "spatial_relation":
            continue
        mode = "screen_half" if entry.get("fallback") else "pair"
        obj1 = entry.get("obj1")
        obj2 = entry.get("obj2")
        records.append(
            {
                "mode": mode,
                "obj1": obj1,
                "obj2": obj2,
                "pair": _normalize_obj_pair(obj1, obj2) if obj1 and obj2 else None,
                "gt_phrase": str(entry.get("ground_truth_phrase") or ""),
                "question": str(entry.get("question") or "").strip().lower(),
                "img_dx": entry.get("img_dx"),
                "img_dy": entry.get("img_dy"),
            }
        )
    return records


def _pair_question_too_close(plan: Dict[str, Any], history: List[Dict[str, Any]]) -> bool:
    """True when the same object pair has nearly the same image-space offset as before."""
    q = plan["q"]
    pair = _normalize_obj_pair(q.obj1, q.obj2)
    dx, dy = plan.get("img_dx"), plan.get("img_dy")
    img_size = float(max(plan.get("img_size") or 1.0, 1.0))

    for rec in history:
        if rec.get("mode") != "pair" or rec.get("pair") != pair:
            continue
        rdx, rdy = rec.get("img_dx"), rec.get("img_dy")
        if dx is None or dy is None or rdx is None or rdy is None:
            continue
        if abs(float(dx) - float(rdx)) < _PAIR_PIXEL_TOL_PX and abs(float(dy) - float(rdy)) < _PAIR_PIXEL_TOL_PX:
            return True
        if (
            abs(float(dx) - float(rdx)) / img_size < _PAIR_PIXEL_TOL_NORM
            and abs(float(dy) - float(rdy)) / img_size < _PAIR_PIXEL_TOL_NORM
        ):
            return True
    return False


def _screen_half_too_close(obj: str, gt_phrase: str, history: List[Dict[str, Any]]) -> bool:
    for rec in history:
        if rec.get("mode") != "screen_half":
            continue
        if rec.get("obj1") == obj and rec.get("gt_phrase") == gt_phrase:
            return True
    return False


def _pair_gt_plan(
    vqa: SimplePositionVQA,
    q: Any,
    vec: Any,
) -> Optional[Dict[str, Any]]:
    """Compute GT axis/phrase for an object pair; None when bbox info unavailable."""
    overlap, img_dx, img_dy, img_size, bbox1, bbox2 = _get_bbox_info(vqa, q.obj1, q.obj2)
    if img_size is None:
        return None

    involves_eef = q.obj1 == "end_effector" or q.obj2 == "end_effector"
    dz_source = None
    world_dz = None
    if overlap:
        if involves_eef:
            try:
                z1 = float(vqa._get_object_position(q.obj1)[2])  # noqa: SLF001
                z2 = float(vqa._get_object_position(q.obj2)[2])  # noqa: SLF001
                world_dz = z1 - z2
                dz_source = "world_z"
            except Exception:  # noqa: BLE001
                pass
        elif bbox1 is not None and bbox2 is not None:
            world_dz = _bbox_ymin_dz(bbox1, bbox2)
            dz_source = "bbox_ymin"

    correct_x, wrong_x, correct_y, wrong_y, correct_z, wrong_z = _axis_directions(
        vec, img_dx, img_dy, world_dz
    )

    if overlap:
        abs_lr = abs(float(vec[0]))
        abs_fb = abs(float(vec[2]))
        abs_ud = abs(world_dz) if world_dz is not None else 0.0
        gt_axis = min(
            ("x", abs_lr), ("z", abs_fb), ("y", abs_ud), key=lambda t: t[1]
        )[0]
        gt_phrase = {"x": correct_x, "y": correct_y, "z": correct_z}[gt_axis]
    else:
        abs_dx = abs(img_dx) / img_size if img_dx is not None else abs(float(vec[0]))
        abs_dy = abs(img_dy) / img_size if img_dy is not None else abs(float(vec[2]))
        if abs_dx >= abs_dy:
            gt_phrase = correct_x
            gt_axis = "x"
        else:
            gt_phrase = correct_z
            gt_axis = "z"

    return {
        "q": q,
        "vec": vec,
        "overlap": overlap,
        "img_dx": img_dx,
        "img_dy": img_dy,
        "img_size": img_size,
        "world_dz": world_dz,
        "dz_source": dz_source,
        "gt_axis": gt_axis,
        "gt_phrase": gt_phrase,
        "wrong_x": wrong_x,
        "wrong_y": wrong_y,
        "wrong_z": wrong_z,
        "bbox1": bbox1,
        "bbox2": bbox2,
    }


def _emit_spatial_pair_question(
    pipeline: Any,
    vqa: SimplePositionVQA,
    plan: Dict[str, Any],
    *,
    phase: str,
) -> bool:
    q = plan["q"]
    gt_phrase = plan["gt_phrase"]
    gt_axis = plan["gt_axis"]
    overlap = plan["overlap"]
    all_phrases = [gt_phrase, plan["wrong_x"], plan["wrong_y"], plan["wrong_z"]]
    random.shuffle(all_phrases)
    labels = [chr(ord("A") + i) for i in range(len(all_phrases))]
    label_to_phrase = dict(zip(labels, all_phrases))
    lines = [f"{lab}) {phrase}" for lab, phrase in zip(labels, all_phrases)]
    gt_letter = labels[all_phrases.index(gt_phrase)]

    try:
        rgb = np.array(pipeline.get_camera_data()["rgb"], copy=True)
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] spatial relation: no rgb ({e})")
        return False

    prompt = (
        "You are given a robot-scene RGB image.\n"
        "Use the camera viewpoint in the image: left/right are screen directions, "
        "and front means closer to the camera.\n"
        f"Question: {q.question}\n\n"
        "Choose the option that BEST describes the spatial relationship visible in the image.\n"
        + "\n".join(lines)
        + "\n\nYour final answer must be on the last line in this format:\nAnswer: <A|B|C|D>\nExample: Answer: B"
    )

    try:
        response = pipeline._query_vlm(rgb, prompt, use_history=False)  # noqa: SLF001
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] spatial relation VLM failed: {e}")
        return False

    pred = _parse_mcq_letter(response, len(labels))
    pred_phrase = label_to_phrase.get(pred) if pred else None
    ok = pred == gt_letter

    entry: Dict[str, Any] = {
        "question_type": "spatial_relation",
        "floating": True,
        "phase": phase,
        "question": q.question,
        "obj1": q.obj1,
        "obj2": q.obj2,
        "choices": label_to_phrase,
        "gt_axis": gt_axis,
        "masks_overlap": overlap,
        "img_dx": round(plan["img_dx"], 1) if plan["img_dx"] is not None else None,
        "img_dy": round(plan["img_dy"], 1) if plan["img_dy"] is not None else None,
        "world_dz": round(plan["world_dz"], 4) if plan["world_dz"] is not None else None,
        "dz_source": plan["dz_source"],
        "ground_truth_letter": gt_letter,
        "ground_truth_phrase": gt_phrase,
        "predicted_letter": pred,
        "predicted_phrase": pred_phrase,
        "correct": ok,
        "raw_response": response,
        "timestamp": time.time(),
    }
    pipeline.question_history.append(entry)
    print(
        f"    [INFO] spatial ({phase}): overlap={overlap} gt_axis={gt_axis} "
        f"img_dx={plan['img_dx']} img_dy={plan['img_dy']} world_dz={plan['world_dz']} "
        f"dz_src={plan['dz_source']} "
        f"VLM={pred}({pred_phrase}) GT={gt_letter}({gt_phrase}) "
        f"-> {'ok' if ok else 'miss'}"
    )

    try:
        bbox1_raw = plan["bbox1"]
        bbox2_raw = plan["bbox2"]
        annotated = _annotate_spatial_image(
            rgb, q.question, label_to_phrase, gt_letter, pred,
            overlap, gt_axis, bbox1_raw, bbox2_raw, q.obj1, q.obj2,
        )
        step = len([e for e in pipeline.question_history if e["question_type"] == "spatial_relation"])
        pipeline._save_image(annotated, f"spatial_relation_{phase}_{step:02d}")  # noqa: SLF001
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] spatial relation: could not save annotated image ({e})")

    return ok


def _get_bbox_info(
    vqa: SimplePositionVQA, obj1: str, obj2: str
) -> Tuple[
    bool,
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[Tuple[int, int, int, int]],
    Optional[Tuple[int, int, int, int]],
]:
    """
    Returns (overlap, img_dx, img_dy, img_size, bbox1, bbox2).
    img_dx > 0  → obj1 is to the right in image
    img_dy > 0  → obj1 is lower in image (= closer to camera for angled-down cam = in front)
    """
    mask1 = vqa._get_instance_mask(obj1)  # noqa: SLF001
    mask2 = vqa._get_instance_mask(obj2)  # noqa: SLF001
    if mask1 is None or mask2 is None:
        return False, None, None, None, None, None
    bbox1 = vqa._mask_to_bbox(mask1)  # noqa: SLF001
    bbox2 = vqa._mask_to_bbox(mask2)  # noqa: SLF001
    if bbox1 is None or bbox2 is None:
        return False, None, None, None, None, None
    inter_x1 = max(bbox1[0], bbox2[0])
    inter_y1 = max(bbox1[1], bbox2[1])
    inter_x2 = min(bbox1[2], bbox2[2])
    inter_y2 = min(bbox1[3], bbox2[3])
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
    min_area = min(area1, area2)
    containment = inter_area / min_area if min_area > 0 else 0.0
    c1x = 0.5 * (bbox1[0] + bbox1[2])
    c1y = 0.5 * (bbox1[1] + bbox1[3])
    c2x = 0.5 * (bbox2[0] + bbox2[2])
    c2y = 0.5 * (bbox2[1] + bbox2[3])
    h, w = mask1.shape
    return containment > 0.10, c1x - c2x, c1y - c2y, float(max(w, h)), bbox1, bbox2


def _bbox_ymin_dz(
    bbox1: Tuple[int, int, int, int],
    bbox2: Tuple[int, int, int, int],
) -> float:
    """Image-space above/below proxy from bbox ymin (y1): positive => obj1 above obj2."""
    return float(bbox2[1] - bbox1[1])


def _axis_directions(
    vec,
    img_dx: Optional[float],
    img_dy: Optional[float],
    world_dz: Optional[float],
) -> Tuple[str, str, str, str, str, str]:
    """
    Return (correct_x, wrong_x, correct_y, wrong_y, correct_z, wrong_z).

    x  — left/right:   image-space img_dx (positive = obj1 right of obj2)
    y  — above/below:  world-frame world_dz when provided (positive = obj1 higher = above);
                       else image-space img_dy proxy (higher in image = above)
    z  — front/back:   image-space img_dy proxy (lower in image = closer = in front);
                       else camera-frame vec[2]
    """
    # x axis
    vx = img_dx if img_dx is not None else float(vec[0])
    correct_x = "to the right of" if vx >= 0 else "to the left of"
    wrong_x   = "to the left of"  if vx >= 0 else "to the right of"

    # y axis (above/below)
    if world_dz is not None:
        above = world_dz >= 0
    elif img_dy is not None:
        above = img_dy < 0   # obj1 higher in image (smaller y) → above
    else:
        above = float(vec[1]) < 0  # camera y down → negative = above
    correct_y = "above" if above else "below"
    wrong_y   = "below" if above else "above"

    # z axis (front/back) — image vertical proxy: lower in image = closer = in front
    if img_dy is not None:
        in_front = img_dy >= 0
    else:
        in_front = float(vec[2]) >= 0
    correct_z = "in front of" if in_front else "behind"
    wrong_z   = "behind"      if in_front else "in front of"

    return correct_x, wrong_x, correct_y, wrong_y, correct_z, wrong_z


def run_spatial_relation_question(
    pipeline: Any,
    scene: Any,
    camera_name: str = "camera",
    *,
    phase: str = "settle",
) -> bool:
    """
    Overlap  → 4-choice with dominant-axis GT.
    No overlap → 4-choice: GT (most prominent 2D axis) + 3 wrong-axis distractors.

    Skips pair questions when the same object pair has nearly the same pixel offset as
    an earlier spatial question; falls back to screen-half when no fresh layout is found.
    """
    try:
        try:
            name_map = dict(pipeline.get_object_map().get("by_prim", {}) or {})
        except Exception:  # noqa: BLE001
            name_map = {}
        vqa = SimplePositionVQA(scene, camera_name=camera_name, object_name_mapping=name_map)
        history = _spatial_history_records(pipeline)
        min_pixels = 400
        plan: Optional[Dict[str, Any]] = None
        for _ in range(16):
            _q = vqa.generate_random_question()
            m1 = vqa._get_instance_mask(_q.obj1)  # noqa: SLF001
            m2 = vqa._get_instance_mask(_q.obj2)  # noqa: SLF001
            if m1 is None or m2 is None:
                continue
            if int(m1.sum()) < min_pixels or int(m2.sum()) < min_pixels:
                continue
            gt_answer = vqa.answer(_q.obj1, _q.obj2)
            candidate = _pair_gt_plan(vqa, _q, gt_answer.vector)
            if candidate is None:
                continue
            if _pair_question_too_close(candidate, history):
                continue
            plan = candidate
            break
        if plan is not None:
            return _emit_spatial_pair_question(pipeline, vqa, plan, phase=phase)
        print(f"    [INFO] spatial ({phase}): pair pixel layout repeats prior — using screen-half backup")
        return _run_screen_half_fallback(pipeline, vqa, phase, history=history)
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] spatial relation skipped: {e}")
        return False


def _run_screen_half_fallback(
    pipeline: Any,
    vqa: Any,
    phase: str,
    *,
    history: Optional[List[Dict[str, Any]]] = None,
) -> bool:
    """
    Screen-half backup when pair questions repeat or pixel layout is too close.

    Picks the most visible object whose (obj, gt_phrase) has not been used yet.
    """
    import random as _random
    import time as _time

    hist = history if history is not None else _spatial_history_records(pipeline)
    ranked: List[Tuple[int, str, Any, Tuple[int, int, int, int]]] = []
    for obj in vqa.available_objects:
        if obj == "end_effector":
            continue
        try:
            m = vqa._get_instance_mask(obj)  # noqa: SLF001
            if m is None:
                continue
            cnt = int(m.sum())
            if cnt < 10:
                continue
            bbox = vqa._mask_to_bbox(m)  # noqa: SLF001
            if bbox is None:
                continue
            ranked.append((cnt, obj, m, bbox))
        except Exception:  # noqa: BLE001
            continue
    ranked.sort(key=lambda t: t[0], reverse=True)

    if not ranked:
        print("    [INFO] spatial fallback: no object mask found, skipping")
        return False

    best_obj = best_mask = best_bbox = None
    gt_phrase = gt_letter = None
    label_to_phrase: Dict[str, str] = {}
    lines: List[str] = []
    question = ""

    for _cnt, obj, mask, bbox in ranked:
        x1, y1, x2, y2 = bbox
        cx_obj = 0.5 * (x1 + x2)
        cy_obj = 0.5 * (y1 + y2)
        h, w = mask.shape

        lr_gt = "left half" if cx_obj < w / 2 else "right half"
        lr_wrong = "right half" if cx_obj < w / 2 else "left half"
        ud_gt = "upper half" if cy_obj < h / 2 else "lower half"
        ud_wrong = "lower half" if cy_obj < h / 2 else "upper half"

        lr_frac = abs(cx_obj - w / 2) / (w / 2)
        ud_frac = abs(cy_obj - h / 2) / (h / 2)
        if lr_frac >= ud_frac:
            cand_gt = lr_gt
            distractors = [lr_wrong, ud_gt, ud_wrong]
        else:
            cand_gt = ud_gt
            distractors = [ud_wrong, lr_gt, lr_wrong]

        if _screen_half_too_close(obj, cand_gt, hist):
            continue

        all_phrases = [cand_gt] + distractors
        _random.shuffle(all_phrases)
        labels = [chr(ord("A") + i) for i in range(4)]
        label_to_phrase = dict(zip(labels, all_phrases))
        gt_phrase = cand_gt
        gt_letter = labels[all_phrases.index(cand_gt)]
        lines = [f"{lab}) {phrase}" for lab, phrase in zip(labels, all_phrases)]
        question = f"Is {obj} in the left or right half of the image?"
        best_obj, best_mask, best_bbox = obj, mask, bbox
        break

    if best_obj is None or gt_phrase is None or gt_letter is None:
        print("    [INFO] spatial fallback: all candidates too close to prior, skipping")
        return False

    prompt = (
        "You are given a robot-scene RGB image.\n"
        f"Question: {question}\n\n"
        "Choose the option that BEST describes where the object is in the image.\n"
        + "\n".join(lines)
        + "\n\nYour final answer must be on the last line in this format:\nAnswer: <A|B|C|D>\nExample: Answer: B"
    )

    try:
        rgb = np.array(pipeline.get_camera_data()["rgb"], copy=True)
        response = pipeline._query_vlm(rgb, prompt, use_history=False)  # noqa: SLF001
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] spatial fallback VLM failed: {e}")
        return False

    pred = _parse_mcq_letter(response, 4)
    ok = pred == gt_letter

    entry: Dict[str, Any] = {
        "question_type": "spatial_relation",
        "floating": True,
        "fallback": True,
        "phase": phase,
        "question": question,
        "obj1": best_obj,
        "obj2": None,
        "choices": label_to_phrase,
        "gt_axis": "screen_half",
        "masks_overlap": False,
        "ground_truth_letter": gt_letter,
        "ground_truth_phrase": gt_phrase,
        "predicted_letter": pred,
        "predicted_phrase": label_to_phrase.get(pred),
        "correct": ok,
        "raw_response": response,
        "timestamp": _time.time(),
    }
    pipeline.question_history.append(entry)
    print(
        f"    [INFO] spatial fallback ({phase}): obj={best_obj} "
        f"GT={gt_letter}({gt_phrase}) VLM={pred} -> {'ok' if ok else 'miss'}"
    )
    try:
        annotated = _annotate_spatial_image(
            rgb,
            question,
            label_to_phrase,
            gt_letter,
            pred,
            False,
            "screen_half",
            best_bbox,
            None,
            best_obj,
            "",
        )
        step = len([e for e in pipeline.question_history if e["question_type"] == "spatial_relation"])
        pipeline._save_image(annotated, f"spatial_relation_{phase}_{step:02d}")  # noqa: SLF001
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] spatial fallback: could not save annotated image ({e})")
    return ok
