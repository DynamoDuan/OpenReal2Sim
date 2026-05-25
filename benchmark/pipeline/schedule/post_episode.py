"""
Post-episode question scheduling.

Q6 (temporal ordering) runs after placement — it needs the full episode
frame history, so it cannot float at intermediate settle nodes.

Q7 (task completion) is floating at settle nodes (see at_settle.py), not here.

Q2/Q3/Q4/Q5/Q7 are SETTLE-ONLY — they must not run here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np


def run_post_episode_questions(
    pipeline: Any,
    *,
    scene: Any,
    task_description: str,
    output_dir: Path,
    place_direction: str,
    object_com_initial,
    pddl_margin_initial: float = 0.05,
    pddl_margin_table: float = 0.03,
    episode_seed: Optional[int] = None,
) -> Optional[Path]:
    """
    Run Q6 (post-episode) plus PDDL geometric scoring.
    Returns the PDDL verdict path (or None on failure).
    """
    print("\n[POST] Q6 temporal ordering...")
    if getattr(pipeline, "temporal_order_vqa_enabled", False):
        pipeline.capture_temporal_order_frame("terminal")
    try:
        from benchmark.pipeline.questions.temporal_ordering import run_temporal_ordering_question
        _rng_q6 = np.random.default_rng(episode_seed) if episode_seed is not None else np.random.default_rng()
        run_temporal_ordering_question(pipeline, _rng_q6, task_description=task_description)
    except Exception as e:
        print(f"    [WARN] temporal ordering: {e}")

    # PDDL direction verdict (geometric scoring, not a VLM question).
    # Skip displacement check for rotation tasks — they have no directional goal.
    pddl_path = None
    _rotation_keywords = ("rotat", "clockwise", "counterclockwise", "ccw", "cw", "turn")
    _is_rotation_task = any(kw in (task_description or "").lower() for kw in _rotation_keywords)
    if _is_rotation_task:
        print("    [INFO] Rotation task detected — running rotation PDDL verdict")
        try:
            import json
            import torch
            from benchmark.sim_env.pddl.predicates import PredicateChecker, ObjectState, _prim_quat_wxyz

            obj_initial_q = getattr(pipeline, "obj_initial_quat", None)
            obj_final_q = _prim_quat_wxyz(pipeline.object_prim)

            if obj_initial_q is not None and obj_final_q is not None:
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
                yaw_0 = float(checker._yaw_about_camera_z_deg(init_q)[0].item())
                yaw_now = float(checker._yaw_about_camera_z_deg(final_q)[0].item())
                delta = ((yaw_now - yaw_0 + 180.0) % 360.0) - 180.0

                cw_ok = bool(checker.check_rotated_clockwise("object", scene_objects, initial_quat=init_q)[0].item())
                ccw_ok = bool(checker.check_rotated_counterclockwise("object", scene_objects, initial_quat=init_q)[0].item())

                _ccw_kw = ("counter-clockwise", "counterclockwise", "ccw", "counter clockwise")
                _cw_kw = ("clockwise", "cw")
                _expect_ccw = any(kw in (task_description or "").lower() for kw in _ccw_kw)
                _expect_cw = (any(kw in (task_description or "").lower() for kw in _cw_kw)
                              and not _expect_ccw)
                pddl_ok = ccw_ok if _expect_ccw else (cw_ok if _expect_cw else (cw_ok or ccw_ok))

                verdict = {
                    "task_type": "rotation",
                    "task_description": task_description,
                    "yaw_initial_deg": yaw_0,
                    "yaw_final_deg": yaw_now,
                    "yaw_delta_deg": float(delta),
                    "rotated_clockwise": cw_ok,
                    "rotated_counterclockwise": ccw_ok,
                    "expected_direction": "ccw" if _expect_ccw else ("cw" if _expect_cw else "any"),
                    "pddl_success_for_instruction": pddl_ok,
                }
                pddl_path = Path(output_dir) / "pddl_rotation_verdict.json"
                pddl_path.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
                print(f"    [INFO] Rotation: Δyaw={delta:.1f}° CW={cw_ok} CCW={ccw_ok} → success={pddl_ok}")
                print(f"    [INFO] PDDL rotation verdict -> {pddl_path}")
            else:
                print("    [WARN] Cannot compute rotation verdict: missing initial or final quaternion")
        except Exception as _rot_e:
            import traceback
            print(f"    [WARN] rotation verdict: {_rot_e}")
            traceback.print_exc()
    else:
        try:
            from benchmark.pipeline.questions.direction_verdict import (
                resolve_table_center_from_pipeline_image_center,
                resolve_table_center_world,
                write_pddl_direction_verdict,
            )
            obj_final = pipeline.get_object_pose()
            tcw = resolve_table_center_world(scene)
            if tcw is None:
                tcw = resolve_table_center_from_pipeline_image_center(pipeline)
                print("    [WARN] No scene['background'] table pose; using image-center depth fallback")
            pddl_path = write_pddl_direction_verdict(
                output_dir,
                place_direction=place_direction,
                object_com_initial=object_com_initial,
                object_com_final=obj_final,
                table_center_world=tcw,
                margin_wrt_initial=pddl_margin_initial,
                margin_wrt_table=pddl_margin_table,
                task_description=task_description,
            )
            print(f"    [INFO] PDDL direction verdict -> {pddl_path}")
        except Exception as e:
            print(f"    [WARN] Could not write pddl_direction_verdict.json: {e}")

    return pddl_path
