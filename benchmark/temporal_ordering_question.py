"""
Temporal ordering question: given shuffled frames of a pick-place action, order them chronologically.

Five frames (one per phase), shuffled in a single composite. The VLM must pick which of four
orderings (A–D) lists the panels in **chronological** order (earliest → latest event).

Frames (ground-truth time order)::
  1) pre_grasp      — before grasp
  2) post_lift      — after grasp, object lifted
  3) action_mid_1   — after approach wait, stable over goal, before descend
  4) action_mid_2   — after putdown wait, object on table, before gripper opens
  5) post_place     — after final static hold at end of placement

One VLM call per successful episode; solved against the true permutation, not PDDL.

Optional ``task_description`` (same natural-language instruction as the placement step,
e.g. place left/right) is prepended so the model sees **Task:** … before the panel-order question.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PANEL_LETTERS: List[str] = ["A", "B", "C", "D", "E"]
SLOT_NAMES: List[str] = [
    "pre_grasp",
    "post_lift",
    "action_mid_1",
    "action_mid_2",
    "post_place",
]


def _draw_panel_label(img: np.ndarray, text: str, origin: Tuple[int, int]) -> None:
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    x, y = origin
    cv2.rectangle(img, (x - 4, y - th - 5), (x + tw + 4, y + base + 4), (0, 0, 0), -1)
    cv2.putText(img, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def _order_string(seq: List[str]) -> str:
    return " → ".join(seq)


def _random_wrong_permutations(
    correct: List[str], rng: np.random.Generator, n_wrong: int = 3
) -> List[List[str]]:
    """Generate `n_wrong` distinct full orderings of A..E, all != correct."""
    from itertools import permutations

    all_p = [list(p) for p in permutations(PANEL_LETTERS)]
    correct_t = tuple(correct)
    rest = [p for p in all_p if tuple(p) != correct_t]
    if len(rest) < n_wrong:
        return rest[:n_wrong]
    idx = rng.choice(len(rest), size=n_wrong, replace=False)
    return [rest[i] for i in idx]


def build_shuffled_panels(
    frames_by_slot: Dict[str, np.ndarray],
    rng: np.random.Generator,
    panel_h: int = 200,
    panel_w: int = 200,
) -> Tuple[np.ndarray, List[str], str]:
    """
    Map each time slot to a shuffled *panel index* 0..4 (left-to-right = A..E).
    Returns composite RGB, the correct chronological string (letters), and the letter of the correct option (unused).
    """
    perm = rng.permutation(5)  # perm[p] = time index (0..4) at panel p
    row = []
    for p in range(5):
        t = int(perm[p])
        key = SLOT_NAMES[t]
        img = np.asarray(frames_by_slot[key], dtype=np.uint8)
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        sm = cv2.resize(img, (panel_w, panel_h))
        lab = PANEL_LETTERS[p]
        _draw_panel_label(sm, f"Panel {lab}", (6, 28))
        row.append(sm)
    composite = np.hstack(row)

    # Chronological: for time k, which panel p has perm[p]==k?
    letters_in_time_order: List[str] = []
    for k in range(5):
        p = int(np.where(perm == k)[0][0])
        letters_in_time_order.append(PANEL_LETTERS[p])
    correct_s = _order_string(letters_in_time_order)
    return composite, letters_in_time_order, correct_s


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
    missing = [k for k in SLOT_NAMES if k not in t or t.get(k) is None]
    if missing:
        print(f"    [INFO] Q7 temporal order: skip (missing frames: {missing})")
        return

    frames = {k: t[k] for k in SLOT_NAMES}
    composite, letters_order, _ = build_shuffled_panels(frames, rng)

    correct_seq = list(letters_order)  # chronological panel letters
    wrongs = _random_wrong_permutations(correct_seq, rng, n_wrong=3)
    options: List[Tuple[List[str], bool]] = []
    for w in wrongs:
        options.append((w, False))
    options.append((list(correct_seq), True))
    rng.shuffle(options)

    opt_labels: List[str] = []
    correct_label: str = "?"
    for i, (perm, is_ok) in enumerate(options):
        label = "ABCD"[i]
        if is_ok:
            correct_label = label
        opt_labels.append(
            f"{label}. " + _order_string(list(perm)) + " (earliest to latest, first to last in time)"
        )

    td = (task_description or "").strip()
    lead = f"**Task:** {td}\n\n" if td else ""
    action_line = (
        "A robot performs one pick-and-place to fulfill that instruction."
        if td
        else "A robot performs one pick-and-place."
    )
    task_blurb = (
        lead
        + action_line
        + " The canvas shows five shuffled sub-images in one row, labeled Panel A through E "
        "from left to right. Pick the option whose sequence is the chronological order, "
        "earliest first."
    )
    prompt = (
        task_blurb
        + "\n\nWhich option (A, B, C, or D) is the **correct** chronological order?\n"
        + "\n".join(opt_labels)
        + "\n\nReturn exactly one line in this format:\n"
        "Answer: <A|B|C|D>\n"
        "Example: Answer: B"
    )
    try:
        raw = pipeline._query_vlm(composite, prompt)  # noqa: SLF001
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Q7 temporal order VLM failed: {e}")
        return
    pred = _parse_mcq_letter(raw) or "?"
    ok = pred == correct_label
    out_img = pipeline.output_dir / "temporal_ordering_panels.png"
    try:
        cv2.imwrite(str(out_img), cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))
    except Exception:
        pass

    entry: Dict[str, Any] = {
        "question_type": "temporal_ordering",
        "floating": True,
        "task_description": td or None,
        "ground_truth_note": "true time order of five stage frames; 4-way MCQ",
        "correct_option": correct_label,
        "chronological_order_panels": _order_string(correct_seq),
        "pred_option": pred,
        "vlm_matches_gt": ok,
        "raw_response": raw,
        "timestamp": time.time(),
    }
    pipeline.question_history.append(entry)
    print(
        f"    [INFO] Q7 temporal order: VLM {pred} vs GT {correct_label} -> "
        f"{'ok' if ok else 'mismatch'}"
    )
