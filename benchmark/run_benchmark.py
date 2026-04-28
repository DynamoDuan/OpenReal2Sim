#!/usr/bin/env python3
"""
Benchmark Runner - Main Entry Point

Runs the VLM benchmark with various question types.

Usage:
    python run_benchmark.py --task simple_pick_place --key video_00210
    python run_benchmark.py --task grasp_only --key video_00100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add paths - MUST come before isaaclab import
project_root = Path("/home/peiqiduan/OpenReal2Sim")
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
from benchmark.floating_vqa import run_optional_simple_position_vqa
from benchmark.q1_task_helpers import run_floating_q1_before_grasp
from benchmark.q5_task_helpers import run_floating_q5_mask_points
from benchmark.q7_temporal_action_order import run_floating_q7_temporal_order
from benchmark.q8_nearest_to_completion import run_floating_q8_nearest_to_completion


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


def run_simple_pick_place(
    key: str,
    vlm_url: str,
    placement_mode: str = "ee",
    place_direction: str = "right",
    pddl_margin_initial: float = 0.05,
    pddl_margin_table: float = 0.03,
    output_tag: str = "",
    sim_device: str = "cuda:0",
) -> int:
    """
    Main episode: floating Q1 (grasp MCQ, GT from task) → heuristic grasp →
    floating SimplePosition → floating Q5 (mask on/off points) →
    two-round VLM pick-place (``ask_q4_waypoint``) + placement.

    Q1 uses task ``grasp_pose`` + ``camera_info`` and three fixed-style distractors (off-object
    same direction; on-object rotated; edge + opposite direction). No CLI flags: these
    run inside the main script at fixed points.

    Final pass/fail for **left/right placement** is ``pddl_direction_verdict.json``.
    Q1 / SimplePosition use logged GT vs VLM; they are not PDDL goals unless you extend the domain.

    Args:
        key: Task key (e.g., "video_00210")
        vlm_url: VLM server URL

    Returns:
        0 on success, 1 on failure
    """
    print("="*70, flush=True)
    print(f"Running SIMPLE_PICK_PLACE task: {key} (sim_device={sim_device})", flush=True)
    print("="*70, flush=True)

    # Import environment setup
    print("\n[1] Importing environment modules...", flush=True)
    from benchmark.sim_env.envs.running_cfg import get_heuristic_config
    from benchmark.sim_env.sim_env_factory_demo import make_env
    print("    ✓ Imports successful", flush=True)

    # Load config
    print("\n[2] Loading config...", flush=True)
    heuristic_cfg = get_heuristic_config(key)
    print(f"    ✓ Config loaded for {key}", flush=True)

    # Create simulator
    print("\n[3] Creating simulator...", flush=True)
    from benchmark.sim_env.sim_utils_demo.demo_sim_utils import load_sim_parameters
    sim_cfgs = load_sim_parameters(project_root, key)
    sim_cfgs["scene_cfg"] = sim_cfgs.get("scene", {})

    env, _ = make_env(cfgs=sim_cfgs, num_envs=1, device=sim_device)
    sim, scene = env.sim, env.scene

    print("    ✓ Simulator ready", flush=True)

    # Create pipeline
    from benchmark.sim_env.sim_heuristic_manip import HeuristicManipulation
    manip = HeuristicManipulation(
        sim, scene, sim_cfgs=sim_cfgs,
        args=argparse.Namespace(headless=True),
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
        grasp_delta=heuristic_cfg.grasp_delta
    )
    # Raise post-grasp lift clearance for stability.
    min_lift_height = 0.18
    try:
        manip.goal_offset[2] = float(max(float(manip.goal_offset[2]), min_lift_height))
        print(f"    ✓ Lift height set to: {manip.goal_offset[2]:.3f}m")
    except Exception:
        pass

    # Set robot pose from task config
    print("\n[2.4] Loading robot pose from task config...")
    try:
        task_config = _load_task_config_for_key(key)
    except FileNotFoundError:
        task_config = None

    robot_pose_list = None
    if task_config is not None:
        if "reference_trajectory" in task_config and len(task_config["reference_trajectory"]) > 0:
            robot_pose_list = task_config["reference_trajectory"][0].get("robot_pose", None)
        elif "robot" in task_config and "robot_cfg" in task_config["robot"]:
            robot_pose_list = task_config["robot"]["robot_cfg"].get("robot_pose", None)
        elif "robot" in task_config and "initial_pose" in task_config["robot"]:
            robot_pose_list = task_config["robot"]["initial_pose"]

    if robot_pose_list is None:
        print("    [WARN] Robot pose not found in task config, using sim_cfgs default")
        robot_pose_list = sim_cfgs["robot_cfg"]["robot_pose"]

    robot_pose = torch.tensor(robot_pose_list, dtype=torch.float32, device=sim.device)
    print(f"    ✓ Robot pose set to: {robot_pose[:3].cpu().numpy()}")

    manip.set_robot_pose(robot_pose)
    manip.reset()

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

    # ============ Execute Task ============

    try:
        # Step 0: Load all poses from task config
        print("\n[2.5] Loading poses from task config...")
        if task_config is None:
            print(f"    [ERROR] Task config not found!")
            return 1

        # Extract robot pose from reference_trajectory for consistent reset.
        if "reference_trajectory" not in task_config or len(task_config["reference_trajectory"]) == 0:
            print("    [ERROR] reference_trajectory missing in task config")
            return 1
        ref_traj = task_config["reference_trajectory"][0]
        robot_pose_list = ref_traj["robot_pose"]
        print(f"    ✓ Loaded robot_pose: {robot_pose_list[:3]}")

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

        # Floating Q1: GT grasp from task + 3 distractors (does not drive the controller).
        q1_rng = np.random.default_rng(42)
        run_floating_q1_before_grasp(pipeline, task_config, key, q1_rng)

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

        manip.set_robot_pose(robot_pose)
        manip.reset()
        success_num = int(manip.inference())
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

        print("\n[4b] Floating SimplePosition VQA...")
        run_optional_simple_position_vqa(pipeline, env.scene, camera_name="camera")

        print("\n[4c] Floating Q5 (on-object point labels)...")
        q5_rng = np.random.default_rng(43)
        run_floating_q5_mask_points(pipeline, task_config, key, q5_rng, num_on=3, num_off=3)

        # Step 3: Ask Q4 waypoint question (two-round: target tile + point selection)
        print("\n[5] Asking waypoint questions (two rounds)...")
        place_dir = (place_direction or "right").strip().lower()
        if place_dir not in ("left", "right"):
            place_dir = "right"
        task_text = f"Place the object to the {place_dir}"
        q4_answer = pipeline.ask_q4_waypoint(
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
        # Keep placement behavior explicit: use 2D alignment for function-target matching.
        q4_answer["enable_2d_alignment"] = True
        q4_answer["placement_mode"] = placement_mode
        print(f"    [INFO] Placement mode: {placement_mode}")
        placement_ok = bool(pipeline.execute_placement(q4_answer))
        if not placement_ok:
            print("    [ERROR] Placement execution failed")
            return 1

        # Q7: single temporal-order VLM question (5 stage frames, 4-way MCQ) after full pick-place
        q7_rng = np.random.default_rng(44)
        run_floating_q7_temporal_order(pipeline, q7_rng)

        # Q8: "which of A/B/C is closest to task completion" (3 frames: pre-grasp, post-lift, post-place)
        q8_rng = np.random.default_rng(45)
        run_floating_q8_nearest_to_completion(pipeline, q8_rng)

        # PDDL-style direction verdict: four independent T/F (world +X) + instruction AND.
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
            pddl_path = write_pddl_direction_verdict(
                output_dir,
                place_direction=place_dir,
                object_com_initial=obj_initial,
                object_com_final=obj_final,
                table_center_world=tcw,
                margin_wrt_initial=pddl_margin_initial,
                margin_wrt_table=pddl_margin_table,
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
        default="ee",
        choices=["ee", "ee_com_xy_ground", "pure_render", "pure_render_overlap", "pure_render_com_xy_ground"],
        help="Placement mode: ee motion or pure-render direct object placement variants",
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
    AppLauncher.add_app_launcher_args(parser)
    args_cli = parser.parse_args()

    # Set headless mode
    args_cli.headless = True
    args_cli.enable_cameras = True

    simulation_app = None
    ret = 1

    try:
        # Launch app
        app_launcher = AppLauncher(vars(args_cli))
        simulation_app = app_launcher.app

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
        # Always close simulation app
        if simulation_app is not None:
            print("\n[Cleanup] Closing simulation app...")
            try:
                simulation_app.close()
            except:
                pass

    # Exit with proper code
    import sys
    sys.exit(ret)


if __name__ == "__main__":
    main()
