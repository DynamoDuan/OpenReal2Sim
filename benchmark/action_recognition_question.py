"""
Action recognition question: two camera frames at a substep gap (t−Δ, t) during EE motion.

VLM classifies which action (horizontal, vertical, or static) the end-effector is performing.
Ground truth: geometric heuristic from world-frame EE displacement over that span (not PDDL).
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


ACTION_CHOICES: List[Tuple[str, str]] = [
    ("A", "Mainly horizontal motion of the end-effector in the scene (side-to-side / along the table)."),
    ("B", "Mainly vertical motion of the end-effector (up or down)."),
    ("C", "Very little net motion of the end-effector (nearly static)."),
    ("D", "Oblique motion or clear re-orientation (not dominated by pure horizontal or vertical)."),
]


def heuristic_gt_label(
    ee_before: np.ndarray,
    ee_after: np.ndarray,
    static_mm: float = 0.25,
    vertical_ratio: float = 1.15,
) -> str:
    """Map world-frame EE delta to A–D for MCQ grading."""
    d = np.asarray(ee_after, dtype=np.float64).reshape(-1)[:3] - np.asarray(ee_before, dtype=np.float64).reshape(-1)[:3]
    n = float(np.linalg.norm(d))
    if n < static_mm * 1e-3:
        return "C"
    h = float(np.hypot(d[0], d[1]))
    v = float(abs(d[2]))
    if v > vertical_ratio * max(h, 1e-9):
        return "B"
    if h > vertical_ratio * max(v, 1e-9):
        return "A"
    return "D"


def build_pair_image(
    rgb_before: np.ndarray,
    rgb_after: np.ndarray,
    h: int = 240,
    w: int = 320,
    gap_substeps: int = 1,
) -> np.ndarray:
    a = cv2.resize(rgb_before, (w, h))
    b = cv2.resize(rgb_after, (w, h))
    pair = np.hstack([a, b])
    left_lbl = f"earlier (t-{gap_substeps} substeps)" if gap_substeps > 1 else "earlier (t)"
    right_lbl = "later (t)" if gap_substeps > 1 else "next (t+1)"
    cv2.putText(pair, left_lbl, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
    cv2.putText(pair, right_lbl, (w + 8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
    return pair


def _parse_letter(response: str) -> Optional[str]:
    m = re.search(r"Answer:\s*([A-Da-d])", response, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    hits = re.findall(r"\b([A-Da-d])\b", response)
    if hits:
        return hits[-1].upper()
    return None


def run_action_recognition_question(
    pipeline: Any,
    rgb_before: np.ndarray,
    rgb_after: np.ndarray,
    ee_before: np.ndarray,
    ee_after: np.ndarray,
    move_phase: str,
    move_substep_index: int,
    pair_gap_substeps: int = 1,
) -> None:
    """Append one Q6 entry to ``pipeline.question_history`` (best-effort)."""
    g = max(1, int(pair_gap_substeps))
    gt = heuristic_gt_label(ee_before, ee_after)
    img = build_pair_image(rgb_before, rgb_after, gap_substeps=g)
    lines = [f"{lab}. {txt}" for lab, txt in ACTION_CHOICES]
    if g > 1:
        sp = (
            f"You see two camera images of the same scene at two times separated by {g} "
            "low-level motion substeps: left = earlier, right = later. "
            "They are not consecutive frames. Focus on the end-effector / gripper motion over this interval.\n\n"
        )
    else:
        sp = (
            "You see two camera images: left = earlier, right = next. "
            "Focus on the robot end-effector / gripper motion between the two frames.\n\n"
        )
    prompt = (
        sp
        + "Choose A if motion is dominantly along the table plane, B if dominantly vertical, "
        "C if nearly stationary, and D otherwise (oblique or mixed motion).\n\n"
        "Which option best describes that motion?\n"
        + "\n".join(lines)
        + "\n\nReturn exactly one line in this format:\n"
        "Answer: <A|B|C|D>\n"
        "Example: Answer: A"
    )
    try:
        raw = pipeline._query_vlm(img, prompt)  # noqa: SLF001
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Q6 two-frame VLM failed: {e}")
        return
    pred = _parse_letter(raw) or "?"
    ok = pred == gt
    entry = {
        "question_type": "action_recognition",
        "floating": True,
        "ground_truth_note": "heuristic from EE world delta between frames, not PDDL",
        "move_phase": move_phase,
        "move_substep_index": int(move_substep_index),
        "pair_gap_substeps": int(g),
        "ik_step_index": int(move_substep_index),  # legacy alias; same as move_substep
        "pred_label": pred,
        "ground_truth_label": gt,
        "vlm_matches_heuristic": ok,
        "raw_response": raw,
        "ee_delta_m": (np.asarray(ee_after) - np.asarray(ee_before)).reshape(-1)[:3].tolist(),
        "timestamp": time.time(),
    }
    pipeline.question_history.append(entry)
    print(
        f"    [INFO] Q6 two-frame ({move_phase} substep={move_substep_index} gap={g}): "
        f"VLM {pred} vs GT {gt} -> {'ok' if ok else 'mismatch'}"
    )
    out = (
        pipeline.output_dir
        / f"action_recognition_{move_phase}_s{move_substep_index:04d}_g{g:02d}.png"
    )
    try:
        cv2.imwrite(str(out), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    except Exception:
        pass
