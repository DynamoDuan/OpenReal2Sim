"""
Task completion question (Q7, floating at settle).

Three-way MCQ on the current scene after each settle:
  A  in_progress      — robot is still holding the object
  B  complete_success — object released and task succeeded (placement or rotation)
  C  complete_failure — object released/dropped but task failed

Runs inside ``run_floating_at_settle`` whenever Q2–Q5 float at settle nodes.
"""

from __future__ import annotations

import re
import time
from typing import Any, Optional

import numpy as np

_STATUS_TO_LETTER = {
    "in_progress": "A",
    "complete_success": "B",
    "complete_failure": "C",
}
_LETTER_TO_STATUS = {v: k for k, v in _STATUS_TO_LETTER.items()}


def _is_rotation_task(task_description: str) -> bool:
    keywords = ("rotat", "clockwise", "counterclockwise", "ccw", "cw", "turn")
    return any(kw in (task_description or "").lower() for kw in keywords)


def _success_placement_hint(task_description: str) -> str:
    """Short phrase for Q7 option B — where success means the object ended up."""
    td_lower = (task_description or "").strip().lower()
    if "other side of the screen" in td_lower:
        if "left in the image" in td_lower:
            return "on the other side of the screen (to the left in the image)"
        if "right in the image" in td_lower:
            return "on the other side of the screen (to the right in the image)"
        return "on the other side of the screen"
    if "on the ground" in td_lower or "on ground" in td_lower:
        return "on the ground"
    m = re.search(r"\bto the (left|right)\b", td_lower)
    if m:
        return f"to the {m.group(1)} side"
    if re.search(r"\bright\b", td_lower):
        return "to the right side"
    if re.search(r"\bleft\b", td_lower):
        return "to the left side"
    return "on the ground"


def _rotation_pddl_ok(pipeline: Any, task_description: str) -> Optional[bool]:
    """Return rotation success if initial/final quaternions are available."""
    try:
        from benchmark.sim_env.pddl.predicates import PredicateChecker, ObjectState, _prim_quat_wxyz

        obj_initial_q = getattr(pipeline, "obj_initial_quat", None)
        obj_final_q = _prim_quat_wxyz(pipeline.object_prim)
        if obj_initial_q is None or obj_final_q is None:
            return None

        checker = PredicateChecker(use_camera_frame=True)
        try:
            cam_pos = pipeline.camera.data.pos_w[0].cpu()
            cam_q = pipeline.camera.data.quat_w_ros[0].cpu()
            checker.set_camera_extrinsics(cam_pos, cam_q)
        except Exception:
            checker.use_camera_frame = False

        init_q = obj_initial_q if obj_initial_q.dim() == 2 else obj_initial_q.unsqueeze(0)
        final_q = obj_final_q if obj_final_q.dim() == 2 else obj_final_q.unsqueeze(0)
        scene_objects = {
            "object": ObjectState(
                position=pipeline.object_prim.data.root_com_pos_w[:, :3],
                quaternion=final_q,
            )
        }
        cw_ok = bool(checker.check_rotated_clockwise("object", scene_objects, initial_quat=init_q)[0].item())
        ccw_ok = bool(
            checker.check_rotated_counterclockwise("object", scene_objects, initial_quat=init_q)[0].item()
        )

        td = (task_description or "").lower()
        ccw_kw = ("counter-clockwise", "counterclockwise", "ccw", "counter clockwise")
        cw_kw = ("clockwise", "cw")
        expect_ccw = any(kw in td for kw in ccw_kw)
        expect_cw = any(kw in td for kw in cw_kw) and not expect_ccw
        if expect_ccw:
            return ccw_ok
        if expect_cw:
            return cw_ok
        return cw_ok or ccw_ok
    except Exception:
        return None


def resolve_task_completion_gt_status(
    pipeline: Any,
    *,
    object_com_initial,
    place_direction: str,
    task_description: str = "",
    pddl_margin_initial: float = 0.05,
    pddl_margin_table: float = 0.03,
) -> str:
    """Derive GT status from physics: holding → in_progress, else PDDL verifier."""
    from benchmark.pipeline.execution.holding import verifier_holding

    if verifier_holding(pipeline, object_com_initial=np.asarray(object_com_initial, dtype=np.float64)):
        return "in_progress"

    if _is_rotation_task(task_description):
        rot_ok = _rotation_pddl_ok(pipeline, task_description)
        if rot_ok is not None:
            return "complete_success" if rot_ok else "complete_failure"

    obj0 = np.asarray(object_com_initial, dtype=np.float64).reshape(-1)[:3]
    from benchmark.pipeline.execution.closed_loop import _verifier_place_success

    ok, _ = _verifier_place_success(
        pipeline,
        obj0,
        place_direction,
        margin_initial=pddl_margin_initial,
        margin_table=pddl_margin_table,
        placement_criterion="",
        task_description=task_description,
    )
    return "complete_success" if ok else "complete_failure"


def _parse_abc(response: str) -> Optional[str]:
    m = re.search(r"Answer:\s*([A-Ca-c])", response, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\b([A-Ca-c])\b", response)
    if m2 and m2.group(1).upper() in "ABC":
        return m2.group(1).upper()
    return None


def run_task_completion_question(
    pipeline: Any,
    gt_status: str,
    task_description: str = "",
    phase: str = "settle",
    step_idx: int = 0,
) -> None:
    """
    Ask the VLM whether the task is still in progress, succeeded, or failed.

    ``gt_status`` must be one of: ``"in_progress"``, ``"complete_success"``,
    ``"complete_failure"``. Caller is responsible for computing it from the
    physics state before calling this function.
    """
    frame = np.asarray(pipeline.get_camera_data()["rgb"], dtype=np.uint8)

    td = (task_description or "").strip()
    task_head = f"**Task:** {td}\n\n" if td else ""
    placement_hint = _success_placement_hint(td)

    prompt = (
        task_head
        + "A robot is performing a pick-and-place task. The image shows the **current scene** "
        "after the latest motion has settled.\n\n"
        "**Question:** What is the current status of the task?\n\n"
        "A. In progress — the robot gripper is still closed around the object\n"
        "B. Complete and successful — the object has been released and is correctly placed "
        f"({placement_hint})\n"
        "C. Complete but failed — the object was released or dropped but is NOT correctly placed\n\n"
        "Your final answer must be on the last line in the format: Answer: <A|B|C>"
    )

    try:
        raw = pipeline._query_vlm(frame, prompt, use_history=False)
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Q7 task_completion VLM failed: {e}")
        return

    pred_letter = _parse_abc(raw) or "?"
    pred_status = _LETTER_TO_STATUS.get(pred_letter, "unknown")
    gt_letter = _STATUS_TO_LETTER.get(gt_status, "?")
    ok = pred_letter == gt_letter

    # Save annotated frame with GT and pred overlaid
    try:
        import cv2
        from pathlib import Path
        vis = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        color_gt = (0, 220, 0)    # green
        color_pred = (0, 80, 255) if not ok else (0, 220, 0)  # red if wrong, green if right
        cv2.putText(vis, f"GT:   {gt_letter} {gt_status}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_gt, 2)
        cv2.putText(vis, f"Pred: {pred_letter} {pred_status}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_pred, 2)
        cv2.putText(vis, f"step={step_idx} phase={phase}", (10, vis.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        if phase == "post_episode":
            out_img = Path(pipeline.output_dir) / "task_completion_post_episode.png"
        else:
            out_img = Path(pipeline.output_dir) / f"task_completion_step{step_idx}_{phase}.png"
        cv2.imwrite(str(out_img), vis)
    except Exception:
        pass

    pipeline.question_history.append({
        "question_type": "task_completion",
        "floating": True,
        "phase": phase,
        "step_idx": step_idx,
        "task_description": td or None,
        "gt_status": gt_status,
        "gt_letter": gt_letter,
        "pred_letter": pred_letter,
        "pred_status": pred_status,
        "vlm_matches_gt": ok,
        "raw_response": raw,
        "timestamp": time.time(),
    })
    print(
        f"    [INFO] Q7 task_completion (step={step_idx} phase={phase}): "
        f"VLM={pred_letter}({pred_status}) GT={gt_letter}({gt_status}) "
        f"-> {'ok' if ok else 'mismatch'}"
    )
