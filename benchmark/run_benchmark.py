#!/usr/bin/env python3
"""
Benchmark Runner - Main Entry Point

Runs the VLM benchmark with various question types.

Usage:
    python run_benchmark.py --task simple_pick_place --key video_00210
    python run_benchmark.py --task simple_pick_place --key video_00210 --forward-dynamics
    python run_benchmark.py --task grasp_only --key video_00100

With ``--forward-dynamics``, inline forward-dynamics panels are generated right after
post-grasp-lift while the gripper has live physics contact with the object.
No second process is needed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add paths - MUST come before isaaclab import
project_root = Path(__file__).resolve().parents[1]
demo_dir = project_root / "openreal2sim" / "simulation" / "isaaclab" / "demo"
sys.path.insert(0, str(demo_dir))
sys.path.insert(0, str(project_root / "third_party" / "IsaacLab" / "source" / "isaaclab"))
sys.path.insert(0, str(project_root))  # For benchmark module imports

from isaaclab.app import AppLauncher
import torch
import numpy as np

# Import pipeline
from benchmark.pipeline.benchmark_pipeline import BenchmarkPipeline
from benchmark.direction_instruction_verdict import (
    resolve_table_center_from_pipeline_image_center,
    resolve_table_center_world,
    write_episode_verdict,
    write_pddl_direction_verdict,
)
from benchmark.spatial_relation_question import run_spatial_relation_question
from benchmark.grasp_question import run_grasp_question
from benchmark.point_labeling_question import run_point_labeling_question
from benchmark.temporal_ordering_question import run_temporal_ordering_question
from benchmark.completion_proximity_question import run_completion_proximity_question


def apply_runtime_compat_patches() -> None:
    """
    Apply runtime compatibility shims for container/library mismatches.

    Isaac's replicator camera stack may call ``wp.types.array(..., owner=...)``.
    On Warp 1.12.0 in our runtime, ``owner`` is not a supported keyword, which
    crashes observation initialization before the benchmark starts.
    """
    try:
        import warp as wp
    except Exception as exc:  # noqa: BLE001
        print(f"[Compat] Warp import failed, skip patches: {exc}", flush=True)
        return

    array_ctor = getattr(wp.types, "array", None)
    if array_ctor is None:
        print("[Compat] warp.types.array not found; skip owner-kw patch", flush=True)
        return

    if getattr(array_ctor, "_or2s_owner_kw_compat", False):
        return

    def array_owner_kw_compat(*args, **kwargs):
        # Warp 1.12 rejects `owner=`; dropping it preserves behavior we need here.
        if "owner" in kwargs:
            kwargs = dict(kwargs)
            kwargs.pop("owner", None)
        return array_ctor(*args, **kwargs)

    array_owner_kw_compat._or2s_owner_kw_compat = True
    wp.types.array = array_owner_kw_compat
    print("[Compat] Enabled warp.types.array owner-kw compatibility shim", flush=True)


def _load_task_config_for_key(key: str) -> dict:
    """Load task config from the most reliable path for a task key."""
    task_config_paths = [
        project_root / "tasks" / key / "task.json",
        project_root / "tasks" / key / "task_config.json",
        project_root / "outputs" / key / "task_config.json",
        project_root / "outputs" / key / "simulation" / "scene.json",
    ]
    for path in task_config_paths:
        if path.exists():
            import json
            with open(path, "r") as f:
                cfg = json.load(f)
            print(f"    ✓ Loaded task config from {path}")
            return cfg
    raise FileNotFoundError(f"Task config not found for key={key}")


def bootstrap_manip_stack_for_benchmark_key(
    project_root: Path,
    key: str,
    *,
    num_envs: int,
    sim_device: str,
    full_progress: bool = False,
    headless: bool = True,
):
    """
    Shared Isaac stack for benchmark tasks: ``load_sim_parameters`` →
    ``init_scene_from_scene_dict`` (``benchmark/sim_env`` scene registry) → ``make_env`` →
    ``env.reset()`` (Isaac Lab MDP default: ``scene.reset``, reset events, managers) →
    ``HeuristicManipulation`` → robot pose from task JSON → ``manip.reset``.

    Launcher 1 (``B=1``) and Launcher 2 / ``run_q9_snapshot_renderer.py`` (default ``B=1``) must both use
    this so Q9 replays the same USD scene + MDP as placement checkpoints.
    """
    from benchmark.sim_env.envs.running_cfg import get_heuristic_config
    from benchmark.sim_env.sim_env_factory_demo import init_scene_from_scene_dict, make_env
    from benchmark.sim_env.sim_heuristic_manip import HeuristicManipulation
    from benchmark.sim_env.sim_utils_demo.demo_sim_utils import load_sim_parameters

    scene_json_path = project_root / "outputs" / key / "simulation" / "scene.json"

    if full_progress:
        print("\n[1] Importing environment modules...", flush=True)
        print("    ✓ Imports successful", flush=True)
        print("\n[2] Loading config...", flush=True)

    heuristic_cfg = get_heuristic_config(key)

    if full_progress:
        print(f"    ✓ Config loaded for {key}", flush=True)
        print("\n[3] Creating simulator...", flush=True)
    else:
        print(
            f"[LAUNCHER 2] benchmark/sim_env: scene.json → init_scene_from_scene_dict → "
            f"make_env (num_envs={num_envs})",
            flush=True,
        )
        print(f"    {scene_json_path}", flush=True)

    sim_cfgs = load_sim_parameters(project_root, key)
    sim_cfgs["scene_cfg"] = sim_cfgs.get("scene", {})

    init_scene_from_scene_dict(
        sim_cfgs["scene_cfg"],
        cfgs=sim_cfgs,
        use_ground_plane=False,
    )
    env, _ = make_env(
        cfgs=sim_cfgs,
        num_envs=num_envs,
        device=sim_device,
        bg_simplify=False,
        decimation=int(sim_cfgs.get("decimation", 1)),
        physics_freq=int(sim_cfgs.get("physics_freq", 100)),
        skip_init_scene_from_dict=True,
    )
    # Isaac Lab: ``ManagerBasedRLEnv`` expects at least one ``reset()`` before stepping.
    # That path runs ``scene.reset``, event mode ``reset`` (e.g. default spawn), and resets
    # action/command/obs managers — skipped if we only call ``HeuristicManipulation.reset``.
    # Multi-env (Launcher 2 with ``--batched-four-env``) depends on this for consistent clones.
    env.reset()
    sim, scene = env.sim, env.scene

    # Headless AppLauncher sets ``active_viewport`` False for perf; some RTX sensor paths then
    # under-update Hydra for cloned scenes. Force viewport pipeline on when cameras matter.
    try:
        import carb

        carb.settings.get_settings().set_bool("/isaaclab/render/active_viewport", True)
    except Exception:
        pass

    if full_progress:
        print("    ✓ Simulator ready (MDP env.reset applied)", flush=True)
    elif not full_progress:
        print("    [LAUNCHER 2] env.reset() — scene + managers to episode defaults", flush=True)

    manip = HeuristicManipulation(
        sim,
        scene,
        sim_cfgs=sim_cfgs,
        args=argparse.Namespace(headless=headless),
        out_dir=Path("output"),
        img_folder=key,
        data_dir=Path("h5py") / key,
        num_trials=heuristic_cfg.num_trials,
        grasp_num=heuristic_cfg.grasp_num,
        robot=heuristic_cfg.robot,
        goal_offset=heuristic_cfg.goal_offset,
        save_interval=sim_cfgs.get("save_interval", 10),
        decimation=sim_cfgs.get("decimation", 1),
        grasps_use=heuristic_cfg.grasps_use,
        grasp_delta=heuristic_cfg.grasp_delta,
    )

    min_lift_height = 0.18
    try:
        manip.goal_offset[2] = float(max(float(manip.goal_offset[2]), min_lift_height))
        if full_progress:
            print(f"    ✓ Lift height set to: {manip.goal_offset[2]:.3f}m")
    except Exception:
        pass

    if full_progress:
        print("\n[2.4] Loading robot pose from task config...")
    try:
        task_config = _load_task_config_for_key(key)
    except FileNotFoundError:
        task_config = None

    robot_pose_list = None
    if isinstance(task_config, dict):
        ref_traj = task_config.get("reference_trajectory")
        if isinstance(ref_traj, list) and len(ref_traj) > 0 and isinstance(ref_traj[0], dict):
            robot_pose_list = ref_traj[0].get("robot_pose", None)
        elif isinstance(task_config.get("robot"), dict) and isinstance(task_config["robot"].get("robot_cfg"), dict):
            robot_pose_list = task_config["robot"]["robot_cfg"].get("robot_pose", None)
        elif isinstance(task_config.get("robot"), dict) and "initial_pose" in task_config["robot"]:
            robot_pose_list = task_config["robot"]["initial_pose"]

    if robot_pose_list is None:
        if full_progress:
            print("    [WARN] Robot pose not found in task config, using sim_cfgs default")
        robot_pose_list = sim_cfgs["robot_cfg"]["robot_pose"]

    robot_pose = torch.tensor(robot_pose_list, dtype=torch.float32, device=sim.device)
    if full_progress:
        print(f"    ✓ Robot pose set to: {robot_pose[:3].cpu().numpy()}")

    manip.set_robot_pose(robot_pose)
    manip.reset()

    return env, sim, scene, manip, sim_cfgs, heuristic_cfg, task_config


def run_simple_pick_place(
    key: str,
    vlm_url: str,
    placement_mode: str = "ee_com_xy_ground",
    place_direction: str = "right",
    pddl_margin_initial: float = 0.05,
    pddl_margin_table: float = 0.03,
    output_tag: str = "",
    sim_device: str = "cuda:0",
    forward_dynamics_flag: bool = False,
    action_recognition_flag: bool = False,
    action_recognition_frequency: int = 0,
    action_recognition_gap_substeps: int = 12,
    continue_after_placement_failure: bool = False,
    headless: bool = True,
) -> int:
    """
    Main episode:

    **Phase 0** — grasp question (MCQ, pre-physics).

    **Phase 1** — manipulation pipeline: heuristic grasp → function points → two-round
    placement question → ``execute_placement`` (always **single** Isaac env). Optional
    **forward dynamics** (``--forward-dynamics``): four-direction panels rendered inline right after
    post-grasp-lift while the gripper has live contact with the object.

    Optional **action recognition** (``--action-recognition``): ``action_recognition_flag`` and
    ``action_recognition_frequency > 0`` enable the post-``apply_actions`` hook during placement moves;
    ``action_recognition_gap_substeps`` sets how many substeps separate the earlier vs later RGB in each pair.

    **Phase 2** (after successful placement) — spatial relation, point labeling, then
    temporal ordering and completion proximity.

    Grasp question uses task ``grasp_pose`` + ``camera_info`` and three fixed-style
    distractors (off-object same direction; on-object rotated; edge + opposite direction).
    No CLI flags: these run inside the main script at fixed points.

    Final pass/fail for **left/right placement** is ``pddl_direction_verdict.json``.
    Grasp / spatial-relation use logged GT vs VLM; they are not PDDL goals.

    Args:
        key: Task key (e.g., "video_00210")
        vlm_url: VLM server URL

    Returns:
        0 on success, 1 on failure
    """
    print("="*70, flush=True)
    print(f"Running SIMPLE_PICK_PLACE task: {key} (sim_device={sim_device})", flush=True)
    print("="*70, flush=True)

    forward_dynamics_on = bool(forward_dynamics_flag)
    # 5 envs when forward dynamics is enabled: env 0 = main task, envs 1-4 = directions.
    _num_envs = 5 if forward_dynamics_on else 1
    env, sim, scene, manip, sim_cfgs, _heuristic_cfg, task_config = (
        bootstrap_manip_stack_for_benchmark_key(
            project_root,
            key,
            num_envs=_num_envs,
            sim_device=sim_device,
            full_progress=True,
            headless=headless,
        )
    )

    # Get references
    robot = manip.robot
    object_prim = manip.object_prim
    camera = manip.camera

    # Create pipeline
    # Output to benchmark directory (optional tag avoids clobbering when comparing left vs right)
    out_name = f"{key}_{output_tag}" if (output_tag or "").strip() else key
    output_dir = project_root / "benchmark" / "output" / out_name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Output directory: {output_dir}")

    pipeline = BenchmarkPipeline(
        sim=sim,
        scene=scene,
        robot=robot,
        object_prim=object_prim,
        camera=camera,
        sim_cfgs=sim_cfgs,
        vlm_url=vlm_url,
        output_dir=str(output_dir),
        manip=manip  # Pass manip for executing actions
    )
    pipeline.forward_dynamics_flag = bool(forward_dynamics_flag)
    pipeline.action_recognition_flag = bool(action_recognition_flag)
    pipeline.action_recognition_frequency = int(action_recognition_frequency)
    pipeline.action_recognition_gap_substeps = max(1, int(action_recognition_gap_substeps))

    # ============ Execute Task ============

    try:
        # Step 0: Load all poses from task config
        print("\n[2.5] Loading poses from task config...")
        if not isinstance(task_config, dict):
            print(f"    [ERROR] Task config not found!")
            return 1

        # Extract robot pose from reference_trajectory for consistent reset.
        ref_traj = task_config.get("reference_trajectory")
        robot_pose_list = None
        if isinstance(ref_traj, list) and len(ref_traj) > 0 and isinstance(ref_traj[0], dict):
            robot_pose_list = ref_traj[0].get("robot_pose")

        if robot_pose_list is None:
            # Keep running even when older task.json lacks reference_trajectory.
            robot_pose_list = sim_cfgs["robot_cfg"]["robot_pose"]
            print("    [WARN] reference_trajectory missing; using sim_cfgs robot_pose fallback")
        print(f"    ✓ Loaded robot_pose: {robot_pose_list[:3]}")

        place_dir = (place_direction or "right").strip().lower()
        if place_dir not in ("left", "right"):
            place_dir = "right"
        task_text = f"Place the object to the {place_dir}"

        # IMPORTANT: set robot pose before any replay/search.
        robot_pose = torch.tensor(robot_pose_list, dtype=torch.float32, device=sim.device)
        manip.set_robot_pose(robot_pose)
        manip.reset()

        # Step 1: execute grasp with the original heuristic_manip path.
        print("\n[3] Executing grasp with original heuristic_manip.inference()...")
        obj_initial = pipeline.get_object_pose()
        print(f"    Object initial: {obj_initial}")

        # Q7: one frame before any grasp
        pipeline.capture_temporal_order_frame("pre_grasp")

        print("\n" + "=" * 70)
        print("PHASE 0 — floating grasp MCQ (Q1, before physics)")
        print("=" * 70)
        # Grasp question: GT grasp from task + 3 distractors (does not drive the controller).
        q1_rng = np.random.default_rng(42)
        run_grasp_question(pipeline, task_config, key, q1_rng)

        def _eval_grasp_state(tag: str) -> tuple[bool, float, float]:
            ee_w = manip.robot.data.body_state_w[:, manip.robot_entity_cfg.body_ids[0], 0:7]
            obj_w = manip.object_prim.data.root_com_pos_w[:, 0:3]
            dist = torch.norm(obj_w[:, :3] - ee_w[:, :3], dim=1)
            obj_after = obj_w[0, :3].cpu().numpy()
            lift_delta = float(obj_after[2] - obj_initial[2])
            holding_ok = bool(manip.holding_is_success(position_threshold=0.20)[0].item())
            print(f"    [INFO] {tag} - EE to object distance: {dist[0].item():.4f}m")
            print(f"    [INFO] {tag} - object lift delta z: {lift_delta:.4f}m")
            print(f"    [INFO] {tag} - holding_is_success: {holding_ok}")
            # Robust grasp success: allow elongated objects where COM can be far from contact.
            # Treat as success if either heuristic holding passes OR object is clearly lifted.
            ok = bool(holding_ok or (dist[0] < 0.15).item() or (lift_delta > 0.05))
            return ok, float(dist[0].item()), lift_delta

        print("\n" + "=" * 70)
        print(
            "PHASE 1 — manipulation pipeline "
            "(heuristic grasp → placement question"
            + ("; inline forward dynamics" if forward_dynamics_on else "")
            + ")"
        )
        print("=" * 70)
        manip.set_robot_pose(robot_pose)
        manip.reset()
        success_num = int(manip.inference())
        pipeline.heuristic_manip_reported_success = success_num > 0
        print(f"    [INFO] heuristic inference success_num={success_num}")
        # Q7: one frame after grasp+lift
        pipeline.capture_temporal_order_frame("post_lift")

        if success_num <= 0:
            # Do not hard-stop here: some objects (e.g., elongated tools) can look grasped
            # while internal heuristic success check is conservative.
            print("    [WARN] heuristic_manip inference reported no success; continue to alignment stage.")

        ok_grasp, dist_grasp, lift_grasp = _eval_grasp_state("heuristic-aligned stable check")
        if not ok_grasp:
            print(
                "    [WARN] Grasp check failed (heuristic-aligned path), "
                "but continuing to function-target alignment. "
                f"dist={dist_grasp:.4f}m, lift_delta_z={lift_grasp:.4f}m"
            )
        else:
            print("    ✓ Grasp verified with heuristic-aligned path.")
        # Step 2: Get function point candidates on grasped object
        print("\n[4] Getting function point candidates on object...")
        camera_data = pipeline.get_camera_data()
        rgb, depth, segmask = camera_data["rgb"], camera_data["depth"], camera_data["segmask"]

        # Save RGB and segmask for debugging
        from PIL import Image
        Image.fromarray(rgb).save(str(output_dir / "rgb_after_grasp.png"))
        pipeline.save_segmask(segmask, name="segmask_after_grasp")

        # Generate function point candidates on object using FPS
        obj_candidates = pipeline._generate_fps_keypoints(segmask, num_samples=8)

        print(f"    Generated {len(obj_candidates)} function point candidates on object")

        # Step 3: Placement question (two-round: target tile + point selection)
        print("\n[5] Asking placement questions (two rounds)...")
        q4_answer = pipeline.ask_placement_question(
            task_description=task_text,
            num_candidates=8,
            obj_candidates=obj_candidates,  # Pass object candidates for function point selection
        )

        # Step 4: Record gripper-function offset
        print("\n[6] Recording gripper to function point offset...")
        function_idx = q4_answer.get("function_keypoint_idx", 0)

        if function_idx < len(obj_candidates):
            # Get function point in camera coordinates
            func_y, func_x = obj_candidates[function_idx]
            # Get depth at this point
            if depth.ndim == 3:
                depth_2d = depth.squeeze(-1)
            else:
                depth_2d = depth
            func_depth = depth_2d[func_y, func_x] if 0 <= func_y < depth_2d.shape[0] and 0 <= func_x < depth_2d.shape[1] else 0.6

            # Convert to [x, y] for deprojection (pixel format)
            function_point_2d = np.array([func_x, func_y], dtype=np.float32)

            # Record the offset
            pipeline.record_grasp_offset(function_point_2d, func_depth)
        else:
            print("    [WARNING] Invalid function keypoint index, using default")

        # Step 5: Execute placement
        print("\n[7] Executing placement...")
        pipeline.forward_dynamics_task_description = task_text
        # Keep placement behavior explicit: use 2D alignment for function-target matching.
        q4_answer["enable_2d_alignment"] = True
        q4_answer["placement_mode"] = placement_mode
        print(f"    [INFO] Placement mode: {placement_mode}")
        # Action recognition hook runs inside move_to_ik per-step; disable CuRobo when active.
        if bool(action_recognition_flag) and int(action_recognition_frequency or 0) > 0:
            manip.enable_motion_planning = False
            print(
                "    [INFO] Motion planning disabled for placement (action recognition requires IK substeps).",
                flush=True,
            )
        placement_ok = bool(pipeline.execute_placement(q4_answer))

        if not placement_ok:
            print("    [ERROR] Placement execution failed")
            if not continue_after_placement_failure:
                try:
                    pipeline.save_results(f"{key}_results.json")
                    print(
                        f"    [INFO] Partial benchmark results saved (placement failed) -> "
                        f"{output_dir / (key + '_results.json')}"
                    )
                except Exception as _save_e:  # noqa: BLE001
                    print(f"    [WARN] Could not save partial results: {_save_e}")
                return 1
            print(
                "    [WARN] Continuing to Phase 2 for floating VQA "
                "(--continue-after-placement-failure).",
                flush=True,
            )

        print("\n" + "=" * 70)
        print(
            "PHASE 2 — floating VQA after placement"
            + ("" if placement_ok else " (placement execution failed; episode continues)")
        )
        print("=" * 70)
        print("\n[8a] Spatial relation VQA...")
        run_spatial_relation_question(pipeline, env.scene, camera_name="camera")

        print("\n[8b] Point labeling (on-object labels)...")
        q5_rng = np.random.default_rng(43)
        run_point_labeling_question(pipeline, task_config, key, q5_rng, num_on=3, num_off=3)

        # Temporal ordering: single 4-way MCQ on 5 stage frames after full pick-place
        q7_rng = np.random.default_rng(44)
        run_temporal_ordering_question(pipeline, q7_rng, task_description=task_text)

        # Completion proximity: "which of A–E is closest to task completion"
        q8_rng = np.random.default_rng(45)
        run_completion_proximity_question(pipeline, q8_rng, task_description=task_text)

        # PDDL-style direction verdict: four independent T/F + instruction AND.
        # Frame: prefer the camera image plane (matches what the viewer sees in the rendered
        # video) by passing the scene's camera_opencv_to_world; falls back to world +x if
        # the camera matrix isn't available in task_config.
        pddl_path = None
        try:
            obj_final = pipeline.get_object_pose()
            tcw = resolve_table_center_world(env.scene)
            if tcw is None:
                tcw = resolve_table_center_from_pipeline_image_center(pipeline)
                print(
                    "    [WARN] No scene['background'] table pose; "
                    "using image-center depth fallback for table_center_world"
                )
            cam_mat = None
            try:
                cam_mat = (task_config.get("camera_info") or {}).get("camera_opencv_to_world")
            except AttributeError:
                cam_mat = None
            pddl_path = write_pddl_direction_verdict(
                output_dir,
                place_direction=place_dir,
                object_com_initial=obj_initial,
                object_com_final=obj_final,
                table_center_world=tcw,
                margin_wrt_initial=pddl_margin_initial,
                margin_wrt_table=pddl_margin_table,
                camera_opencv_to_world=cam_mat,
            )
            print(f"    [INFO] PDDL direction verdict (4 predicates) -> {pddl_path}")
        except Exception as _e:  # noqa: BLE001
            print(f"    [WARN] Could not write pddl_direction_verdict.json: {_e}")

        try:
            ev = write_episode_verdict(
                output_dir,
                pddl_verdict_path=pddl_path,
                question_history=pipeline.question_history,
            )
            print(f"    [INFO] Episode summary (main vs floating) -> {ev}")
        except Exception as _e:  # noqa: BLE001
            print(f"    [WARN] Could not write episode_verdict.json: {_e}")

        # Save results
        pipeline.execution_history.append({"placement_execution_succeeded": placement_ok})
        pipeline.save_results(f"{key}_results.json")

        print("\n" + "="*70)
        print("TASK COMPLETE!")
        print("="*70)
        return 0

    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
        return 1


def run_grasp_only(key: str, vlm_url: str) -> int:
    """
    Run grasp-only task (Q1 question only, no execution).

    Args:
        key: Task key
        vlm_url: VLM server URL

    Returns:
        0 on success, 1 on failure
    """
    print("="*70)
    print(f"Running GRASP_ONLY task: {key}")
    print("="*70)

    # TODO: Implement
    print("\n[Info] Grasp-only task not yet implemented")
    return 0


def main():
    parser = argparse.ArgumentParser("VLM Benchmark Runner")
    parser.add_argument("--task", type=str, default="simple_pick_place",
                       choices=["simple_pick_place", "grasp_only", "complex_manipulation"],
                       help="Task type to run")
    parser.add_argument("--key", type=str, default="video_00210",
                       help="Task key (e.g., video_00210)")
    parser.add_argument("--vlm-url", type=str, default="http://localhost:5000",
                       help="VLM server URL")
    parser.add_argument(
        "--placement-mode",
        type=str,
        default="ee_com_xy_ground",
        choices=["ee", "ee_com_xy_ground", "pure_render", "pure_render_overlap", "pure_render_com_xy_ground"],
        help="Placement mode: default ee_com_xy_ground (EE motion + COM xy / ground); pure_render* for debug only",
    )
    parser.add_argument(
        "--place-direction",
        type=str,
        default="right",
        choices=["left", "right"],
        help="Natural-language Q4 instruction: place to the left or right of the table region",
    )
    parser.add_argument(
        "--pddl-margin-initial",
        type=float,
        default=0.05,
        help="World-X margin (m) for object vs initial-COM: left/right of start pose",
    )
    parser.add_argument(
        "--pddl-margin-table",
        type=float,
        default=0.03,
        help="World-X margin (m) for object vs table center: left/right half of table",
    )
    parser.add_argument(
        "--output-tag",
        type=str,
        default="",
        help="If set, writes to benchmark/output/<key>_<tag>/ instead of benchmark/output/<key>/",
    )
    parser.add_argument(
        "--forward-dynamics",
        action="store_true",
        help="Run inline forward dynamics right after post-grasp-lift (no second process needed).",
    )
    parser.add_argument(
        "--action-recognition",
        action="store_true",
        help="Emit two-frame (t−gap, t) action recognition VQA during placement substeps.",
    )
    parser.add_argument(
        "--action-recognition-frequency",
        type=int,
        default=12,
        metavar="N",
        help="Sub-step interval for action recognition. Ignored if --action-recognition is not set.",
    )
    parser.add_argument(
        "--action-recognition-gap",
        type=int,
        default=12,
        metavar="G",
        help="Number of substeps between the older and newer frame in each action recognition pair.",
    )
    parser.add_argument(
        "--non-headless",
        action="store_true",
        help="Enable interactive rendering (headless is default for batch/server runs).",
    )
    AppLauncher.add_app_launcher_args(parser)
    args_cli = parser.parse_args()

    # Keep headless default for server reliability, but allow explicit GUI runs.
    args_cli.headless = not bool(getattr(args_cli, "non_headless", False))
    args_cli.enable_cameras = True

    simulation_app = None
    ret = 1

    try:
        apply_runtime_compat_patches()
        # Launch app
        app_launcher = AppLauncher(vars(args_cli))
        simulation_app = app_launcher.app

        print("\n" + "=" * 70, flush=True)
        print(
            "Benchmark runner (B=1): grasp, placement, action recognition / forward dynamics inline, post-place VQA",
            flush=True,
        )
        print(f"Render mode: {'headless' if args_cli.headless else 'non-headless'}", flush=True)
        print("=" * 70 + "\n", flush=True)

        # Run task
        if args_cli.task == "simple_pick_place":
            ret = run_simple_pick_place(
                args_cli.key,
                args_cli.vlm_url,
                args_cli.placement_mode,
                place_direction=args_cli.place_direction,
                pddl_margin_initial=args_cli.pddl_margin_initial,
                pddl_margin_table=args_cli.pddl_margin_table,
                output_tag=args_cli.output_tag,
                sim_device=getattr(args_cli, "device", "cuda:0"),
                forward_dynamics_flag=bool(getattr(args_cli, "forward_dynamics", False)),
                action_recognition_flag=bool(getattr(args_cli, "action_recognition", False)),
                action_recognition_frequency=int(getattr(args_cli, "action_recognition_frequency", 0) or 0),
                action_recognition_gap_substeps=int(getattr(args_cli, "action_recognition_gap", 12) or 12),
                continue_after_placement_failure=bool(
                    getattr(args_cli, "continue_after_placement_failure", False)
                ),
                headless=bool(getattr(args_cli, "headless", True)),
            )
        elif args_cli.task == "grasp_only":
            ret = run_grasp_only(args_cli.key, args_cli.vlm_url)
        else:
            print(f"[Error] Unknown task type: {args_cli.task}")
            ret = 1

    except Exception as e:
        print(f"\n[FATAL ERROR] {e}")
        import traceback
        traceback.print_exc()
        ret = 1

    finally:
        # Always close simulation app (Kit shutdown can hang; cap wait then hard-exit).
        if simulation_app is not None:
            print("\n[Cleanup] Closing simulation app...", flush=True)
            import os
            import threading

            _close_done = threading.Event()

            def _close_app() -> None:
                try:
                    simulation_app.close()
                except Exception:
                    pass
                finally:
                    _close_done.set()

            _t = threading.Thread(target=_close_app, daemon=True)
            _t.start()
            _close_timeout_s = float(os.environ.get("OPENREAL2SIM_APP_CLOSE_TIMEOUT_S", "240"))
            if not _close_done.wait(timeout=_close_timeout_s):
                print(
                    f"[Cleanup] simulation_app.close() exceeded {_close_timeout_s:.0f}s; forcing exit",
                    flush=True,
                )
                os._exit(ret)

    # Exit with proper code
    import sys
    sys.exit(ret)


if __name__ == "__main__":
    main()
