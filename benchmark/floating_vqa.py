"""
Optional VQA passes that can run alongside the main pick-place episode.

These never replace ``execute_placement``; they only append to
``pipeline.question_history`` with ``floating: true`` for logging.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def run_optional_simple_position_vqa(
    pipeline,
    scene,
    camera_name: str = "camera",
) -> Optional[Dict[str, Any]]:
    """
    One random simple-position question with simulator (geometry) as reference answer.

    Returns None if the module cannot run (e.g. missing objects / camera).
    """
    from benchmark.pipeline.questions import create_position_vqa

    try:
        vqa = create_position_vqa(scene, camera_name=camera_name)
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] SimplePositionVQA not started: {e}")
        return None

    if not getattr(vqa, "available_objects", None) or len(vqa.available_objects) < 2:
        print("    [INFO] SimplePositionVQA: not enough objects; skip floating question.")
        return None

    try:
        result = vqa.ask_question()
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] SimplePositionVQA ask_question failed: {e}")
        return None

    entry = {
        "question_type": "simple_position_vqa",
        "floating": True,
        "ground_truth_note": "simulator geometry (camera frame), not PDDL",
        **result,
    }
    pipeline.question_history.append(entry)
    print(
        f"    [INFO] Floating SimplePosition: {result.get('question', '')[:80]!r} "
        f"-> {result.get('answer_direction', '')} (conf={result.get('confidence', 0):.2f})"
    )
    return entry
