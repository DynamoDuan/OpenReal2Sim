"""
simple_pick_place task runner.

Phase 0  — Q1 grasp MCQ (pre-physics)
Phase 1  — grasp from task.json → placement (open-loop or closed-loop)
Phase 2  — Q6 always post-episode  (Q2–Q5/Q7 run at settle nodes during Phase 1)
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


_PHASE_TIMES: list[tuple[str, float]] = []
_PHASE_T0 = 0.0


def _phase(label: str) -> None:
    """Print elapsed wall clock since the previous phase + since process start."""
    now = time.perf_counter()
    if not _PHASE_TIMES:
        # First call sets the baseline.
        global _PHASE_T0
        _PHASE_T0 = now
        delta = 0.0
        total = 0.0
    else:
        delta = now - _PHASE_TIMES[-1][1]
        total = now - _PHASE_T0
    _PHASE_TIMES.append((label, now))
    print(f"[PHASE_TIME] +{delta:7.2f}s  total={total:7.2f}s  {label}", flush=True)

from benchmark.runner.sim_bootstrap import bootstrap_manip_stack, get_project_root
from benchmark.runner.episode_utils import (
    clear_pipeline_run_state,
    episode_seed,
    model_seed_salt,
    park_robot_capture_q1_and_initial,
    reset_sim_stack,
    vlm_tag_from_url,
)
from benchmark.pipeline.pipeline import BenchmarkPipeline
from benchmark.pipeline.questions.direction_verdict import write_episode_verdict
from benchmark.pipeline.questions.grasp import run_grasp_question
from benchmark.pipeline.schedule.post_episode import run_post_episode_questions


def run(
    key: str,
    vlm_url: str,
    placement_mode: str = "ee_com_xy_ground",
    place_direction: str = "right",
    pddl_margin_initial: float = 0.05,
    pddl_margin_table: float = 0.03,
    output_tag: str = "",
    sim_device: str = "cuda:0",
    forward_dynamics_flag: bool = False,
    forward_dynamics_debug: bool = False,
    action_recognition_flag: bool = False,
    action_recognition_frequency: int = 1,
    action_recognition_debug: bool = False,
    closed_loop_placement: bool = False,
    closed_loop_max_steps: int = 6,
    closed_loop_grid_n: int = 8,
    closed_loop_connectivity: int = 4,
    floating_at_settle: bool = False,
    task_completion_at_settle: bool = False,
    wrist_rotation: bool = False,
    wrist_rotation_deg: float = 45.0,
    seed_salt: int = 0,
    vlm_tag: str = "",
    _stack: tuple | None = None,
) -> int:
    """Run a simple pick-and-place episode. Returns 0 on success, 1 on failure."""
    project_root = get_project_root()

    print("=" * 70, flush=True)
    tag_note = f" vlm={vlm_tag}" if vlm_tag else ""
    print(f"Running SIMPLE_PICK_PLACE: {key}{tag_note} (sim_device={sim_device})", flush=True)
    print("=" * 70, flush=True)

    _phase("run() entry")
    forward_dynamics_on = bool(forward_dynamics_flag)
    _num_envs = 5 if closed_loop_placement else 1

    if _stack is not None:
        env, sim, scene, manip, sim_cfgs, _heuristic_cfg, task_config = _stack
        _phase("reuse bootstrapped stack")
    else:
        env, sim, scene, manip, sim_cfgs, _heuristic_cfg, task_config = bootstrap_manip_stack(
            key,
            num_envs=_num_envs,
            sim_device=sim_device,
            full_progress=True,
            project_root=project_root,
        )
        _phase("bootstrap_manip_stack done")

    out_name = f"{key}_{output_tag}" if (output_tag or "").strip() else key
    if (vlm_tag or "").strip():
        out_name = f"{out_name}_{vlm_tag.strip()}"
    output_dir = project_root / "benchmark" / "output" / out_name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Output directory: {output_dir}")
    _question_seed = episode_seed(key, seed_salt)
    print(f"[INFO] episode seed salt={seed_salt}  question_seed={_question_seed}")

    pipeline = BenchmarkPipeline(
        sim=sim,
        scene=scene,
        robot=manip.robot,
        object_prim=manip.object_prim,
        camera=manip.camera,
        sim_cfgs=sim_cfgs,
        vlm_url=vlm_url,
        output_dir=str(output_dir),
        manip=manip,
    )
    pipeline.question_seed = _question_seed
    pipeline.forward_dynamics_flag = bool(forward_dynamics_flag)
    pipeline.forward_dynamics_debug = bool(forward_dynamics_debug)
    pipeline.action_recognition_flag = bool(action_recognition_flag)
    pipeline.action_recognition_frequency = int(action_recognition_frequency)
    pipeline.action_recognition_debug = bool(action_recognition_debug)
    pipeline.settle_scene = scene
    pipeline.settle_task_config = task_config
    pipeline.settle_task_key = key

    use_settle_floating = bool(closed_loop_placement) or bool(floating_at_settle)
    pipeline.floating_questions_at_settle = use_settle_floating
    if use_settle_floating:
        print("    [INFO] Q2–Q5 will run at settle nodes.", flush=True)

    try:
        if task_config is None:
            print("    [ERROR] Task config not found!")
            return 1
        if "reference_trajectory" not in task_config or not task_config["reference_trajectory"]:
            print("    [ERROR] reference_trajectory missing in task config")
            return 1

        ref_traj = task_config["reference_trajectory"][0]
        robot_pose_list = ref_traj["robot_pose"]
        print(f"    ✓ Loaded robot_pose: {robot_pose_list[:3]}")

        _desc_list = task_config.get("task_desc") or []
        task_text_raw = _desc_list[0].strip() if _desc_list else f"Place the object to the {place_direction or 'right'}"

        # Derive place_dir from the task description via PDDL pattern matching.
        # Fall back to the CLI --place-direction flag if nothing matches.
        _PREDICATE_TO_DIR = {
            "RightOf": "right", "FrontRightOf": "right", "BackRightOf": "right",
            "LeftOf": "left",  "FrontLeftOf": "left",  "BackLeftOf": "left",
        }
        try:
            from benchmark.sim_env.pddl.generator import PDDLGenerator as _PDDLGen

            _parsed = _PDDLGen().parse_task_description(task_text_raw)
            place_dir = _PREDICATE_TO_DIR.get(_parsed["predicate"] if _parsed else "", "")
        except Exception:
            place_dir = ""
        if not place_dir:
            place_dir = (place_direction or "right").strip().lower()
        if place_dir not in ("left", "right"):
            place_dir = "right"

        from benchmark.runner.episode_utils import ensure_place_in_task_description
        task_text = ensure_place_in_task_description(task_text_raw, place_direction=place_dir)
        if task_text != task_text_raw:
            print(f"    [INFO] task_text enriched: '{task_text_raw}' -> '{task_text}'")
        print(f"    [INFO] task_text='{task_text}'  place_dir={place_dir}")

        robot_pose = torch.tensor(robot_pose_list, dtype=torch.float32, device=sim.device)

        if _stack is not None:
            reset_sim_stack(env, manip, robot_pose)
            clear_pipeline_run_state(pipeline)
            pipeline.output_dir = output_dir
            pipeline.output_dir.mkdir(parents=True, exist_ok=True)
            pipeline.vlm_url = vlm_url

        park_robot_capture_q1_and_initial(pipeline, manip, robot_pose=robot_pose)

        # ── Phase 0: Q1 grasp MCQ ──────────────────────────────────────────
        print("\n" + "=" * 70)
        print("PHASE 0 — Q1 grasp MCQ (pre-physics, once)")
        print("=" * 70)
        # Per-scene seed (not a fixed constant) so the candidate->color shuffle and
        # distractor placement vary across scenes, instead of GT always being "green".
        _q1_seed = _question_seed
        run_grasp_question(pipeline, task_config, key, np.random.default_rng(_q1_seed))
        _phase("Q1 done")

        # ── Phase 1: grasp + placement ─────────────────────────────────────
        print("\n" + "=" * 70)
        print("PHASE 1 — grasp (task.json replay) → placement")
        print("=" * 70)
        manip.set_robot_pose(robot_pose)

        from benchmark.pipeline.execution.grasp_replay import execute_grasp_from_task_json, require_grasp_poses
        try:
            require_grasp_poses(ref_traj)
        except ValueError as exc:
            print(f"    [ERROR] grasp-from-json: {exc}")
            return 1
        grasp_ok, obj_initial = execute_grasp_from_task_json(manip, ref_traj, pipeline=pipeline)
        _phase("execute_grasp_from_task_json done")
        print(f"    Object baseline (post-init): {obj_initial}")
        print(f"    [INFO] grasp success={grasp_ok}")

        pipeline.save_execution_video("grasp_phase")
        _phase("save_execution_video(grasp_phase)")

        pipeline.capture_temporal_order_frame("post_lift")

        # Grasp sanity check: dual fingertip↔object contact (not z-lift / EE distance).
        from benchmark.pipeline.execution.holding import (
            CONTACT_HOLD_FORCE_N,
            fingertip_object_contact_forces,
            verifier_holding,
        )

        forces = fingertip_object_contact_forces(pipeline)
        holding_ok = verifier_holding(pipeline, object_com_initial=obj_initial)
        if forces is not None:
            f_l, f_r = forces
            force_note = f"L={f_l:.3f}N R={f_r:.3f}N (need >{CONTACT_HOLD_FORCE_N:.1f}N both)"
        else:
            force_note = "contact sensors unavailable"
        print(f"    [INFO] post-grasp: {force_note}  holding={holding_ok}")
        if not grasp_ok or not holding_ok:
            print("    [ERROR] Grasp check failed (no dual-fingertip object contact)")
            return 1
        print("    ✓ Grasp verified.")

        print("\n[4] Getting function point candidates on object...")
        camera_data = pipeline.get_camera_data()
        rgb, depth, segmask = camera_data["rgb"], camera_data["depth"], camera_data["segmask"]
        Image.fromarray(rgb).save(str(output_dir / "rgb_after_grasp.png"))
        pipeline.save_segmask(segmask, name="segmask_after_grasp")

        obj_candidates = pipeline._generate_fps_keypoints(segmask, num_samples=8)
        _phase("fps_keypoints + post-grasp checks done")
        print(f"    Generated {len(obj_candidates)} function point candidates on object")
        depth_2d = depth.squeeze(-1) if depth.ndim == 3 else depth

        placement_ok = False
        q4_answer: dict = {}

        # Capture a snapshot right after the grasp lift so the first closed-loop settle
        # step has a valid "before" for action-recognition (gap-1 seed).
        post_grasp_snap = None
        if closed_loop_placement:
            try:
                from benchmark.pipeline.schedule.at_settle import capture_settle_snapshot
                post_grasp_snap = capture_settle_snapshot(pipeline)
                if post_grasp_snap is not None:
                    print("    [INFO] post-grasp AR seed snapshot captured")
            except Exception as _e:
                print(f"    [WARN] post-grasp snapshot failed: {_e}")

        if closed_loop_placement:
            from benchmark.pipeline.execution.closed_loop import ClosedLoopConfig, run_closed_loop_placement

            print("\n[5] Closed-loop: function point / COM offset...")
            use_com_mode = placement_mode.lower() in ("ee_com_xy_ground", "com")
            if use_com_mode:
                print("    [INFO] COM placement mode — recording EE-COM offset directly (no VLM)")
                pipeline.record_com_offset()
                function_idx = 0  # not used in COM mode
            else:
                fp_answer = pipeline.ask_function_point_question(task_text, obj_candidates)
                function_idx = fp_answer.get("function_keypoint_idx", 0)
                print("\n[6] Recording gripper to function point offset...")
                if function_idx < len(obj_candidates):
                    func_y, func_x = obj_candidates[function_idx]
                    func_depth = (
                        depth_2d[func_y, func_x]
                        if 0 <= func_y < depth_2d.shape[0] and 0 <= func_x < depth_2d.shape[1]
                        else 0.6
                    )
                    pipeline.record_grasp_offset(np.array([func_x, func_y], dtype=np.float32), func_depth)
                else:
                    print("    [WARNING] Invalid function keypoint index, using default")

            q4_answer = {
                "enable_2d_alignment": True,
                "placement_mode": placement_mode,
                "function_keypoint_idx": function_idx,
            }
            print(
                f"\n[7] Executing closed-loop placement "
                f"({closed_loop_grid_n}×{closed_loop_grid_n} 2D grid, "
                f"connectivity={closed_loop_connectivity})..."
            )
            from benchmark.pipeline.questions.task_completion import _is_rotation_task

            enable_wrist_rotation = bool(wrist_rotation) or _is_rotation_task(task_text)
            if enable_wrist_rotation and not wrist_rotation:
                print("    [INFO] rotation task → auto-enabling wrist_rotation")
            cl_cfg = ClosedLoopConfig(
                grid_n=int(closed_loop_grid_n),
                connectivity=int(closed_loop_connectivity),
                planar_xy_only=True,
                max_steps=int(closed_loop_max_steps),
                place_direction=place_dir,
                placement_mode=placement_mode,
                task_description=task_text,
                floating_at_settle=True,
                spatial_at_settle=True,
                point_labeling_at_settle=True,
                action_recognition_at_settle=True,
                action_recognition_debug=bool(action_recognition_debug),
                forward_dynamics_at_settle=True,
                min_steps_before_release=2,
                task_completion_at_settle=True,
                wrist_rotation=enable_wrist_rotation,
                wrist_rotation_deg=float(wrist_rotation_deg),
            )
            _phase("closed-loop entry")
            placement_ok = bool(run_closed_loop_placement(pipeline, q4_answer, task_text, obj_initial, config=cl_cfg, pre_snap=post_grasp_snap))
            _phase("closed-loop done")
        else:
            print("\n[5] Asking placement questions (two rounds)...")
            q4_answer = pipeline.ask_placement_question(
                task_description=task_text,
                num_candidates=8,
                obj_candidates=obj_candidates,
            )

            print("\n[6] Recording gripper to function point offset...")
            function_idx = q4_answer.get("function_keypoint_idx", 0)
            if function_idx < len(obj_candidates):
                func_y, func_x = obj_candidates[function_idx]
                func_depth = (
                    depth_2d[func_y, func_x]
                    if 0 <= func_y < depth_2d.shape[0] and 0 <= func_x < depth_2d.shape[1]
                    else 0.6
                )
                pipeline.record_grasp_offset(np.array([func_x, func_y], dtype=np.float32), func_depth)
            else:
                print("    [WARNING] Invalid function keypoint index, using default")

            print("\n[7] Executing placement...")
            pipeline.forward_dynamics_task_description = task_text
            q4_answer["enable_2d_alignment"] = True
            q4_answer["placement_mode"] = placement_mode
            placement_ok = bool(pipeline.execute_placement(q4_answer))

        if not placement_ok:
            print("    [ERROR] Placement execution failed")

        # ── Phase 2: Q6 post-episode (runs regardless of placement success) ──
        print("\n" + "=" * 70)
        print("PHASE 2 — post-episode Q6")
        print("=" * 70)

        _ep_seed = _question_seed
        pddl_path = run_post_episode_questions(
            pipeline,
            scene=env.scene,
            task_description=task_text,
            output_dir=output_dir,
            place_direction=place_dir,
            object_com_initial=obj_initial,
            pddl_margin_initial=pddl_margin_initial,
            pddl_margin_table=pddl_margin_table,
            episode_seed=_ep_seed,
        )
        _phase("post-episode Q6 done")

        try:
            ev = write_episode_verdict(
                output_dir,
                pddl_verdict_path=pddl_path,
                question_history=pipeline.question_history,
            )
            print(f"    [INFO] Episode verdict -> {ev}")
        except Exception as _e:
            print(f"    [WARN] Could not write episode_verdict.json: {_e}")

        pipeline.save_results(f"{key}_results.json")

        print("\n" + "=" * 70)
        print("TASK COMPLETE!" if placement_ok else "TASK DONE (placement failed)")
        print("=" * 70)
        return 0 if placement_ok else 1

    except Exception as e:
        import traceback
        print(f"\n[ERROR] {e}")
        traceback.print_exc()
        return 1


def run_multi_vlm(
    key: str,
    vlm_urls: list[str],
    *,
    vlm_tags: list[str] | None = None,
    check_vlm_health: bool = True,
    seed_salt: int = 0,
    **run_kwargs,
) -> int:
    """
    One Isaac process, one scene bootstrap, multiple VLM server URLs in sequence.

    Each VLM run: env.reset + 20 m Q1 park + fresh pipeline state. Question
    generation (Q1/Q6/AR shuffle, etc.) uses a distinct ``seed_salt`` per model:
    ``base_seed_salt + model_index`` (default base 0 → salts 0..N-1).
    Outputs land in separate ``output/{key}_{tag}_{vlm_tag}/`` dirs.
    """
    if not vlm_urls:
        print("[ERROR] run_multi_vlm: no vlm_urls provided")
        return 1

    tags = list(vlm_tags) if vlm_tags else [vlm_tag_from_url(u, i) for i, u in enumerate(vlm_urls)]
    if len(tags) != len(vlm_urls):
        print("[ERROR] run_multi_vlm: vlm_tags length must match vlm_urls")
        return 1

    if check_vlm_health:
        import requests
        for url, tag in zip(vlm_urls, tags):
            try:
                r = requests.get(f"{url.rstrip('/')}/health", timeout=5)
                r.raise_for_status()
                print(f"    [INFO] VLM {tag} health OK: {r.json()}")
            except Exception as e:
                print(f"    [ERROR] VLM {tag} at {url} health check failed: {e}")
                return 1

    project_root = get_project_root()
    closed_loop = bool(run_kwargs.get("closed_loop_placement"))
    num_envs = 5 if closed_loop else 1
    sim_device = run_kwargs.get("sim_device", "cuda:0")

    print("\n" + "=" * 70)
    print(f"MULTI-VLM benchmark: {key}  ({len(vlm_urls)} models, one sim process)")
    print("=" * 70)

    stack = bootstrap_manip_stack(
        key,
        num_envs=num_envs,
        sim_device=sim_device,
        full_progress=True,
        project_root=project_root,
    )

    codes: list[int] = []
    for i, (url, tag) in enumerate(zip(vlm_urls, tags)):
        print("\n" + "-" * 70)
        print(f"[MULTI-VLM] run {i + 1}/{len(vlm_urls)}  tag={tag}  url={url}")
        print("-" * 70)
        if i > 0:
            try:
                import requests
                requests.post(f"{url.rstrip('/')}/reset", json={}, timeout=10)
            except Exception:
                pass
        model_salt = model_seed_salt(seed_salt, i)
        print(f"    [INFO] question seed salt={model_salt} (base={seed_salt}, model_idx={i})")
        rc = run(
            key=key,
            vlm_url=url,
            vlm_tag=tag,
            seed_salt=model_salt,
            _stack=stack,
            **run_kwargs,
        )
        codes.append(rc)

    ok = sum(1 for c in codes if c == 0)
    print("\n" + "=" * 70)
    print(f"MULTI-VLM done: {ok}/{len(codes)} succeeded")
    print("=" * 70)
    return 0 if ok == len(codes) else 1
