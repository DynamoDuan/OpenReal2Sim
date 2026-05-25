"""
Floating spatial-relation VQA (camera-frame six-way direction).
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, Optional

from benchmark.pipeline.questions.simple_position_vqa import Direction, SimplePositionVQA


_CHOICES = [
    ("A", Direction.UP, "above"),
    ("B", Direction.DOWN, "below"),
    ("C", Direction.LEFT, "to the left of"),
    ("D", Direction.RIGHT, "to the right of"),
    ("E", Direction.FRONT, "in front of"),
    ("F", Direction.BACK, "behind"),
]


def _parse_choice_letter(raw: str) -> Optional[str]:
    text = (raw or "").strip().upper()
    m = re.search(r"\b([A-F])\b", text)
    return m.group(1) if m else None


def run_spatial_relation_question(pipeline: Any, scene: Any, camera_name: str = "camera") -> bool:
    """
    Emit one six-way spatial relation question, query VLM, and append to question history.
    Returns True when executed, False when skipped due to missing runtime data.
    """
    try:
        vqa = SimplePositionVQA(scene=scene, camera_name=camera_name)
    except Exception as e:  # noqa: BLE001
        print(f"    [INFO] Spatial relation skipped: init failed ({e})")
        return False

    try:
        q = vqa.generate_random_question()
    except Exception as e:  # noqa: BLE001
        print(f"    [INFO] Spatial relation skipped: cannot sample pair ({e})")
        return False

    cam = pipeline.get_camera_data()
    rgb = cam.get("rgb") if isinstance(cam, dict) else None
    if rgb is None:
        print("    [INFO] Spatial relation skipped: no RGB frame")
        return False

    choices_text = "\n".join(f"{label}. {phrase}" for label, _d, phrase in _CHOICES)
    prompt = (
        "You are given a robot-scene RGB image.\n"
        "Use the camera viewpoint in the image: left/right are screen directions, "
        "and front means closer to the camera.\n"
        f"Question: {q.question}\n\n"
        "Choose one option that best matches the relation in the image.\n"
        f"{choices_text}\n\n"
        "Your final answer must be on the last line in this format:\n"
        "Answer: <A|B|C|D|E|F>\n"
        "Example: Answer: C"
    )

    try:
        raw = pipeline._query_vlm(rgb, prompt)  # noqa: SLF001
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Spatial relation VLM failed: {e}")
        return False

    answer = vqa.answer(q.obj1, q.obj2)
    gt_dir = answer.direction
    pred_letter = _parse_choice_letter(raw) or "?"
    letter_to_dir = {label: direction for label, direction, _phrase in _CHOICES}
    pred_dir = letter_to_dir.get(pred_letter)
    ok = pred_dir == gt_dir

    entry: Dict[str, Any] = {
        "question_type": "spatial_relation",
        "floating": True,
        "ground_truth_note": "camera-frame geometry (not PDDL)",
        "question": q.question,
        "obj1": q.obj1,
        "obj2": q.obj2,
        "ground_truth_direction": gt_dir.value,
        "pred_option": pred_letter,
        "pred_direction": pred_dir.value if pred_dir is not None else None,
        "vlm_matches_gt": ok,
        "raw_response": raw,
        "timestamp": time.time(),
    }
    pipeline.question_history.append(entry)
    print(
        f"    [INFO] Spatial relation: VLM {pred_letter}/{entry['pred_direction']} "
        f"vs GT {gt_dir.value} -> {'ok' if ok else 'mismatch'}"
    )
    return True
