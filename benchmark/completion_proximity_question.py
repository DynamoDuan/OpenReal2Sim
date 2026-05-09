"""
Completion proximity question: "given five views (A–E), which is closest to task completion?"

Five snapshots cover pre-grasp, post-lift, two mid-placement stages, and post-place.
They are shuffled and labeled A–E. Ground truth: the panel that shows **post_place**
(chronologically last), i.e. closest to the completed task. Single letter answer, not PDDL.

Optional ``task_description`` (same placement instruction as the main task) is prepended.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Same slots and time order as ``temporal_ordering_question.SLOT_NAMES``
SLOT_NAMES: List[str] = [
    "pre_grasp",
    "post_lift",
    "action_mid_1",
    "action_mid_2",
    "post_place",
]
SLOT_DESCRIPTIONS: List[str] = [
    "before any grasp",
    "after the object is grasped and lifted",
    "during placement, arm over/near the goal (before final place moment)",
    "after the object is down on the table but before the final settle / end of motion",
    "after the object is placed and the motion has settled",
]
PANEL_LETTERS: List[str] = ["A", "B", "C", "D", "E"]
# post_place is index 4 in SLOT_NAMES (latest in time)
TIME_INDEX_DONE = 4


def _draw_panel_label(img: np.ndarray, text: str, origin: Tuple[int, int]) -> None:
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    x, y = origin
    cv2.rectangle(img, (x - 4, y - th - 5), (x + tw + 4, y + base + 4), (0, 0, 0), -1)
    cv2.putText(img, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def _parse_a_to_e(response: str) -> Optional[str]:
    m = re.search(r"Answer:\s*([A-Ea-e])", response, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\b([A-Ea-e])\b", response)
    if m2 and m2.group(1).upper() in "ABCDE":
        return m2.group(1).upper()
    return None


def build_five_panel_composite(
    frames_by_slot: Dict[str, np.ndarray],
    rng: np.random.Generator,
    panel_h: int = 180,
    panel_w: int = 180,
) -> Tuple[np.ndarray, str]:
    """
    Random left-to-right order of the five time stages. Returns composite RGB and the
    correct letter for the panel that shows **post_place** (closest to completion).
    """
    order = list(rng.permutation(5))
    row = []
    for p in range(5):
        sidx = int(order[p])
        key = SLOT_NAMES[sidx]
        img = np.asarray(frames_by_slot[key], dtype=np.uint8)
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        sm = cv2.resize(img, (panel_w, panel_h))
        lab = PANEL_LETTERS[p]
        _draw_panel_label(sm, f"Panel {lab}", (6, 26))
        row.append(sm)
    composite = np.hstack(row)
    p_done = int(np.where(np.array(order) == TIME_INDEX_DONE)[0][0])
    correct_letter = PANEL_LETTERS[p_done]
    return composite, correct_letter


def run_completion_proximity_question(
    pipeline: Any,
    rng: Optional[np.random.Generator] = None,
    task_description: Optional[str] = None,
) -> None:
    if not getattr(pipeline, "nearest_completion_vqa_enabled", False):
        return
    rng = rng or np.random.default_rng()
    t = getattr(pipeline, "temporal_order_frames", None) or {}
    missing = [k for k in SLOT_NAMES if k not in t or t.get(k) is None]
    if missing:
        print(f"    [INFO] Q8 nearest-to-completion: skip (missing: {missing})")
        return

    frames = {k: t[k] for k in SLOT_NAMES}
    composite, gt_letter = build_five_panel_composite(frames, rng)

    td = (task_description or "").strip()
    task_head = f"**Task:** {td}\n\n" if td else ""

    desc_block = "; ".join(
        f"({i + 1}) {SLOT_DESCRIPTIONS[i]}" for i in range(5)
    )
    prompt = (
        task_head
        + "**Process (multiple choice).** You see five camera images in one row, labeled "
        "Panel A through E from left to right. They are all from one pick-and-place episode"
        + (" for the task above" if td else "")
        + ", but the time order is shuffled. The stages in real time include: "
        f"{desc_block}.\n\n"
        "**Question:** which single panel (A, B, C, D, or E) shows the state that is "
        "**closest to full task completion** (i.e. nearest the **end** of the process)?\n\n"
        "Return exactly one line in this format:\n"
        "Answer: <A|B|C|D|E>\n"
        "Example: Answer: D"
    )
    try:
        raw = pipeline._query_vlm(composite, prompt)  # noqa: SLF001
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Q8 nearest-to-completion VLM failed: {e}")
        return
    pred = _parse_a_to_e(raw) or "?"
    ok = pred == gt_letter
    out = pipeline.output_dir / "completion_proximity_panels.png"
    try:
        cv2.imwrite(str(out), cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))
    except Exception:
        pass

    entry: Dict[str, Any] = {
        "question_type": "completion_proximity",
        "floating": True,
        "task_description": td or None,
        "ground_truth_note": "panel = post_place (latest) among 5; shuffled A–E; includes mid-action",
        "correct_letter": gt_letter,
        "pred_letter": pred,
        "vlm_matches_gt": ok,
        "raw_response": raw,
        "timestamp": time.time(),
    }
    pipeline.question_history.append(entry)
    print(
        f"    [INFO] Q8 nearest-to-completion: VLM {pred} vs GT {gt_letter} -> "
        f"{'ok' if ok else 'mismatch'}"
    )
