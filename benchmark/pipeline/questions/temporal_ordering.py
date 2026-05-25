"""
Temporal ordering question: given shuffled frames of a pick-place action, order them chronologically.

Episode frames are collected into named slots during the run. At post-episode time we pick
canonical stages (grasp → lift → action → terminal) when available, require at least four
distinct panels, then shuffle them for the VLM.
Ground truth is the true chronological order by slot rank.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PANEL_LETTERS: List[str] = ["A", "B", "C", "D", "E"]
_MIN_PANELS = 4
_MAX_PANELS = 5

# Temporal rank for named slots (higher = later in episode)
_SLOT_RANK: Dict[str, int] = {
    "pre_grasp":      10,
    "grasping":       15,
    "post_lift":      20,
    "action_mid_1":   30,
    "action_mid_2":   60,
    "post_place":     70,
    "post_lift_final": 80,
    "terminal":       90,
}

# Canonical episode stages for Q6 (first available slot per stage).
_CANONICAL_STAGES: List[Tuple[str, List[str]]] = [
    ("grasp", ["grasping", "pre_grasp"]),
    ("lift", ["post_lift"]),
    (
        "action",
        ["action_mid_1", "action_mid_2"]
        + [f"settle_{i}" for i in range(12)],
    ),
    ("terminal", ["terminal", "post_lift_final", "post_place"]),
]


def _temporal_rank(slot: str) -> int:
    if slot in _SLOT_RANK:
        return _SLOT_RANK[slot]
    if slot.startswith("settle_"):
        try:
            return 35 + int(slot.split("_")[1])
        except (ValueError, IndexError):
            pass
    return 50


def _thumb(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(np.asarray(frame, dtype=np.float32), (64, 64))


def _pixel_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(_thumb(a) - _thumb(b))))


def _is_dup(frame: np.ndarray, chosen: List[Tuple[str, np.ndarray]], thr: float = 8.0) -> bool:
    t = _thumb(frame)
    return any(_pixel_diff(t, _thumb(f)) < thr for _, f in chosen)


def _is_dup_of_ref(frame: np.ndarray, ref_frame: np.ndarray, thr: float = 8.0) -> bool:
    return _pixel_diff(frame, ref_frame) < thr


def _dedup(
    frames: List[Tuple[str, np.ndarray]],
    ref_frame: Optional[np.ndarray] = None,
    thr: float = 8.0,
) -> List[Tuple[str, np.ndarray]]:
    """Drop frames near-duplicated with Reference and with frames already kept."""
    kept: List[Tuple[str, np.ndarray]] = []
    for s, f in frames:
        if ref_frame is not None and _is_dup_of_ref(f, ref_frame, thr):
            continue
        if not _is_dup(f, kept, thr):
            kept.append((s, f))
    return kept


def _select_frames(
    pool: List[Tuple[str, np.ndarray]],
    ref_frame: np.ndarray,
    rng: np.random.Generator,
    n: int = _MAX_PANELS,
    min_panels: int = _MIN_PANELS,
    *,
    dedup: bool = True,
) -> List[Tuple[str, np.ndarray]]:
    """
    Pick canonical grasp/lift/action/terminal stages first, then fill extras.
    When ``dedup`` is False, keep every slot (no ref / inter-frame dedup).
    """
    del rng
    by_slot = {slot: frame for slot, frame in pool}
    selected: List[Tuple[str, np.ndarray]] = []
    used: set[str] = set()

    for _stage, candidates in _CANONICAL_STAGES:
        ranked = sorted(candidates, key=_temporal_rank)
        for slot in ranked:
            if slot not in by_slot:
                continue
            frame = by_slot[slot]
            if dedup and _is_dup_of_ref(frame, ref_frame):
                continue
            selected.append((slot, frame))
            used.add(slot)
            break

    rest = sorted(
        [(s, f) for s, f in pool if s not in used],
        key=lambda x: _temporal_rank(x[0]),
    )
    for slot, frame in rest:
        if len(selected) >= n:
            break
        if dedup and _is_dup_of_ref(frame, ref_frame):
            continue
        if dedup and _is_dup(frame, selected):
            continue
        selected.append((slot, frame))
        used.add(slot)

    selected.sort(key=lambda x: _temporal_rank(x[0]))
    if len(selected) < min_panels:
        return selected
    return selected[:n]


def _panel_letter_range(n: int) -> str:
    if n <= 1:
        return PANEL_LETTERS[0]
    return f"Panel {PANEL_LETTERS[0]} through {PANEL_LETTERS[n - 1]}"


def _order_string(seq: List[str]) -> str:
    return " → ".join(seq)


def _order_string_from_initial(seq: List[str]) -> str:
    return "Initial → " + _order_string(seq)


def _random_wrong_permutations(
    correct: List[str], rng: np.random.Generator, n_wrong: int = 3
) -> List[List[str]]:
    from itertools import permutations

    letters = correct[:]  # use only the letters actually in this question
    all_p = [list(p) for p in permutations(letters)]
    correct_t = tuple(correct)
    rest = [p for p in all_p if tuple(p) != correct_t]
    if len(rest) < n_wrong:
        return rest[:n_wrong]
    idx = rng.choice(len(rest), size=n_wrong, replace=False)
    return [rest[i] for i in idx]


def _put_text_outlined(
    img: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    scale: float = 0.7,
    thickness: int = 2,
) -> None:
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness)


def build_shuffled_panels(
    frames_in_time_order: List[Tuple[str, np.ndarray]],
    ref_frame: np.ndarray,
    rng: np.random.Generator,
    panel_h: int = 200,
    panel_w: int = 200,
) -> Tuple[List[np.ndarray], List[str], np.ndarray]:
    """
    Returns:
      - vlm_images: [Initial, Panel A, Panel B, ...] as separate RGB frames
      - letters_in_time_order: chronological panel letters
      - composite: optional gallery image for saving/debug
    """
    n = len(frames_in_time_order)
    panel_letters = PANEL_LETTERS[:n]

    ref_img = np.asarray(ref_frame, dtype=np.uint8)
    if ref_img.ndim == 2:
        ref_img = np.stack([ref_img, ref_img, ref_img], axis=-1)
    ref_panel = cv2.resize(ref_img, (panel_w, panel_h))
    _put_text_outlined(ref_panel, "Initial", (6, 28))

    perm = rng.permutation(n)
    vlm_images = [ref_img.copy()]
    row = [ref_panel]
    for p in range(n):
        t_idx = int(perm[p])
        _, img_arr = frames_in_time_order[t_idx]
        img = np.asarray(img_arr, dtype=np.uint8)
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        vlm_images.append(img.copy())
        sm = cv2.resize(img, (panel_w, panel_h))
        _put_text_outlined(sm, f"Panel {panel_letters[p]}", (6, 28))
        row.append(sm)
    composite = np.hstack(row)

    letters_in_time_order: List[str] = []
    for k in range(n):
        p = int(np.where(perm == k)[0][0])
        letters_in_time_order.append(panel_letters[p])
    return vlm_images, letters_in_time_order, composite


def _parse_mcq_letter(response: str) -> Optional[str]:
    m = re.search(r"Answer:\s*([A-Da-d])", response, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\b([A-Da-d])\b", response)
    if m2 and m2.group(1).upper() in "ABCD":
        return m2.group(1).upper()
    return None


def run_temporal_ordering_question(
    pipeline: Any,
    rng: Optional[np.random.Generator] = None,
    task_description: Optional[str] = None,
) -> None:
    if not getattr(pipeline, "temporal_order_vqa_enabled", False):
        return
    rng = rng or np.random.default_rng()
    t = getattr(pipeline, "temporal_order_frames", None) or {}

    if "initial" not in t or t["initial"] is None:
        print("    [INFO] Q6 temporal order: skip (missing initial frame)")
        return

    ref_frame = t["initial"]
    pool = [(slot, frame) for slot, frame in t.items() if slot != "initial" and frame is not None]
    pool.sort(key=lambda x: _temporal_rank(x[0]))

    selected = _select_frames(
        pool, ref_frame, rng, n=_MAX_PANELS, min_panels=_MIN_PANELS, dedup=True
    )
    if len(selected) < _MIN_PANELS:
        selected = _select_frames(
            pool, ref_frame, rng, n=_MAX_PANELS, min_panels=_MIN_PANELS, dedup=False
        )
        if len(selected) >= _MIN_PANELS:
            print(
                f"    [INFO] Q6 temporal order: using {len(selected)} panels without dedup "
                f"(pool={[s for s,_ in pool]})",
                flush=True,
            )

    if len(selected) < _MIN_PANELS:
        print(
            f"    [INFO] Q6 temporal order: skip ({len(selected)} panels, need {_MIN_PANELS}; "
            f"pool={[s for s,_ in pool]})"
        )
        return

    n_panels = len(selected)
    vlm_images, letters_in_time_order, composite = build_shuffled_panels(selected, ref_frame, rng)

    correct_seq = list(letters_in_time_order)
    wrongs = _random_wrong_permutations(correct_seq, rng, n_wrong=3)
    options: List[Tuple[List[str], bool]] = [(w, False) for w in wrongs]
    options.append((list(correct_seq), True))
    rng.shuffle(options)

    opt_labels: List[str] = []
    correct_label: str = "?"
    for i, (perm_seq, is_ok) in enumerate(options):
        label = "ABCD"[i]
        if is_ok:
            correct_label = label
        opt_labels.append(
            f"{label}. " + _order_string_from_initial(list(perm_seq)) + " (earliest to latest)"
        )

    td = (task_description or "").strip()
    lead = f"**Task:** {td}\n\n" if td else ""
    action_line = (
        "A robot performs one pick-and-place to fulfill that instruction."
        if td
        else "A robot performs one pick-and-place."
    )
    panel_desc = _panel_letter_range(n_panels)
    image_map = "Image 1 is **Initial** (scene before the robot moved). "
    for i in range(n_panels):
        image_map += f"Image {i + 2} is **Panel {PANEL_LETTERS[i]}**. "
    task_blurb = (
        lead
        + action_line
        + " "
        + image_map
        + f"The {n_panels} panels ({panel_desc}) were captured at different moments during the episode, "
        "from grasp through lifting, carrying, placing, and the final state. "
        "They are shown in a **shuffled** order; determine their **chronological** order "
        f"starting from Initial ({PANEL_LETTERS[0]}–{PANEL_LETTERS[n_panels - 1]} only), earliest to latest."
    )
    prompt = (
        task_blurb
        + "\n\nWhich option (A, B, C, or D) is the **correct** chronological order?\n"
        + "\n".join(opt_labels)
        + "\n\nYour final answer must be on the last line in the format: Answer: <A|B|C|D>"
    )

    try:
        raw = pipeline._query_vlm(vlm_images, prompt, use_history=False)  # noqa: SLF001
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Q6 temporal order VLM failed: {e}")
        return
    pred = _parse_mcq_letter(raw) or "?"
    ok = pred == correct_label
    out_img = pipeline.output_dir / "temporal_ordering_panels.png"
    try:
        from benchmark.pipeline.questions.qa_overlay import stamp_qa
        gt_str = f"{correct_label} ({_order_string_from_initial(correct_seq)})"
        annotated = stamp_qa(
            composite,
            f"Chronological order from Initial ({PANEL_LETTERS[0]}-{PANEL_LETTERS[n_panels - 1]})?",
            gt_str,
            pred,
            ok=ok,
        )
        cv2.imwrite(str(out_img), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
    except Exception:
        cv2.imwrite(str(out_img), cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))

    entry: Dict[str, Any] = {
        "question_type": "temporal_ordering",
        "floating": True,
        "task_description": td or None,
        "ground_truth_note": f"chronological order of {_MIN_PANELS}+ canonical stage panels; 4-way MCQ",
        "selected_slots": [slot for slot, _ in selected],
        "correct_option": correct_label,
        "chronological_order_panels": _order_string_from_initial(correct_seq),
        "pred_option": pred,
        "vlm_matches_gt": ok,
        "raw_response": raw,
        "timestamp": time.time(),
    }
    pipeline.question_history.append(entry)
    print(
        f"    [INFO] Q6 temporal order: VLM {pred} vs GT {correct_label} -> "
        f"{'ok' if ok else 'mismatch'} (slots={[s for s, _ in selected]})"
    )
