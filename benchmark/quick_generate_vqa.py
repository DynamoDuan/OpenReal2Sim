#!/usr/bin/env python3
"""
Quick script: render RGB from the grasp pose and emit SimplePosition VQA samples.

Minimal workflow: load scene, move to grasp, grab image, sample QA pairs.
"""

from __future__ import annotations

import sys
from pathlib import Path
import json
import numpy as np
from PIL import Image
from datetime import datetime
import time

# Add paths
project_root = Path("/home/peiqiduan/OpenReal2Sim")
demo_dir = project_root / "openreal2sim" / "simulation" / "isaaclab" / "demo"
sys.path.insert(0, str(demo_dir))
sys.path.insert(0, str(project_root / "third_party" / "IsaacLab" / "source" / "isaaclab"))
sys.path.insert(0, str(project_root))

import torch
from isaaclab.app import AppLauncher
import argparse
from isaaclab.utils.math import subtract_frame_transforms


def _load_task_json(task_key: str) -> dict:
    task_json_path = project_root / "tasks" / task_key / "task.json"
    with open(task_json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _compose_pose_wxyz(base_pose: np.ndarray, local_pose: np.ndarray) -> np.ndarray:
    """Compose two poses (wxyz quaternions): T_world = T_base @ T_local."""
    from benchmark.sim_env.sim_utils_demo.transform_utils import pose_to_mat, mat_to_pose

    t_base = pose_to_mat(base_pose[:3], base_pose[3:7])
    t_local = pose_to_mat(local_pose[:3], local_pose[3:7])
    t_world = t_base @ t_local
    pos_w, quat_w = mat_to_pose(t_world)
    return np.concatenate([pos_w, quat_w]).astype(np.float32)


def _project_world_to_pixel(point_w: np.ndarray, task_data: dict) -> tuple[float, float]:
    """Project world point to image pixel using task camera calibration."""
    cam = task_data["camera_info"]
    cam_w = np.array(cam["camera_opencv_to_world"], dtype=np.float32)
    world_to_cam = np.linalg.inv(cam_w)
    p_h = np.array([point_w[0], point_w[1], point_w[2], 1.0], dtype=np.float32)
    p_c = world_to_cam @ p_h
    if p_c[2] <= 1e-6:
        return float("nan"), float("nan")
    u = cam["fx"] * (p_c[0] / p_c[2]) + cam["cx"]
    v = cam["fy"] * (p_c[1] / p_c[2]) + cam["cy"]
    return float(u), float(v)


def _move_to_grasp(env, scene, sim_cfgs: dict, heuristic_cfg, task_data: dict, task_key: str) -> None:
    """Set robot pose and move gripper to grasp pose from task config."""
    from benchmark.sim_env.sim_heuristic_manip import HeuristicManipulation

    ref_traj = task_data.get("reference_trajectory", [])
    if not ref_traj:
        raise ValueError("reference_trajectory is missing in task.json")
    ref0 = ref_traj[0]
    robot_pose = ref0.get("robot_pose")
    pregrasp_pose = ref0.get("pregrasp_pose")
    grasp_pose = ref0.get("grasp_pose")
    if robot_pose is None or pregrasp_pose is None or grasp_pose is None:
        raise ValueError("robot_pose/pregrasp_pose/grasp_pose is missing in task.json/reference_trajectory[0]")

    sim = env.sim
    manip = HeuristicManipulation(
        sim, scene, sim_cfgs=sim_cfgs,
        args=argparse.Namespace(headless=True),
        out_dir=Path("output"),
        img_folder=task_key,
        data_dir=Path("h5py") / task_key,
        num_trials=heuristic_cfg.num_trials,
        grasp_num=heuristic_cfg.grasp_num,
        robot=heuristic_cfg.robot,
        goal_offset=heuristic_cfg.goal_offset,
        save_interval=sim_cfgs.get("save_interval", 10),
        decimation=sim_cfgs.get("decimation", 1),
        grasps_use=heuristic_cfg.grasps_use,
        grasp_delta=heuristic_cfg.grasp_delta,
    )

    robot_pose_t = torch.tensor(robot_pose, dtype=torch.float32, device=sim.device)
    manip.set_robot_pose(robot_pose_t)
    manip.reset()

    # TaskCfg in openreal2sim uses quaternion wxyz.
    pregrasp_raw = np.array(pregrasp_pose, dtype=np.float32)
    grasp_raw = np.array(grasp_pose, dtype=np.float32)
    object_pose_w = manip.object_prim.data.root_state_w[0, :7].detach().cpu().numpy().astype(np.float32)

    # openreal2sim TaskCfg stores pregrasp/grasp as world-frame ee poses.
    pregrasp_world = pregrasp_raw
    grasp_world = grasp_raw
    print("[POSE] Interpreting pregrasp/grasp as world frame (TaskCfg convention)")

    print(f"[POSE] Object world: {object_pose_w[:3].tolist()}")
    print(f"[POSE] Pregrasp world: {pregrasp_world[:3].tolist()}")
    print(f"[POSE] Grasp world: {grasp_world[:3].tolist()}")

    # HeuristicManipulation.move_to() expects pose in robot-base frame (as used in inference).
    robot_root = manip.robot.data.root_state_w[0, :7].detach().cpu().numpy().astype(np.float32)
    root_pos = torch.from_numpy(robot_root[:3]).unsqueeze(0).to(sim.device)
    root_quat = torch.from_numpy(robot_root[3:7]).unsqueeze(0).to(sim.device)

    pregrasp_pos_w = torch.from_numpy(pregrasp_world[:3]).unsqueeze(0).to(sim.device)
    pregrasp_quat_w = torch.from_numpy(pregrasp_world[3:7]).unsqueeze(0).to(sim.device)
    grasp_pos_w = torch.from_numpy(grasp_world[:3]).unsqueeze(0).to(sim.device)
    grasp_quat_w = torch.from_numpy(grasp_world[3:7]).unsqueeze(0).to(sim.device)

    pregrasp_pos_b, pregrasp_quat_b = subtract_frame_transforms(
        root_pos, root_quat, pregrasp_pos_w, pregrasp_quat_w
    )
    grasp_pos_b, grasp_quat_b = subtract_frame_transforms(
        root_pos, root_quat, grasp_pos_w, grasp_quat_w
    )

    # Move in two stages for stable IK: pre-grasp -> grasp.
    manip.wait(gripper_open=True, steps=30)
    _, success = manip.move_to(pregrasp_pos_b, pregrasp_quat_b, gripper_open=True)
    if not bool(success[0]):
        raise RuntimeError("Failed to move robot to pre-grasp pose from task config")
    manip.wait(gripper_open=True, steps=20)

    _, success = manip.move_to(grasp_pos_b, grasp_quat_b, gripper_open=True)
    if not bool(success[0]):
        raise RuntimeError("Failed to move robot to grasp pose from task config")
    manip.wait(gripper_open=True, steps=20)

    # Debug: check whether eef is in camera view after grasp move.
    ee_pose_w = manip.robot.data.body_state_w[0, manip.robot_entity_cfg.body_ids[0], :7].detach().cpu().numpy()
    u, v = _project_world_to_pixel(ee_pose_w[:3], task_data)
    width = float(task_data["camera_info"]["width"])
    height = float(task_data["camera_info"]["height"])
    in_view = (0.0 <= u < width) and (0.0 <= v < height)
    print(f"[POSE] EE world after grasp move: {ee_pose_w[:3].tolist()}")
    print(f"[POSE] EE pixel after grasp move: ({u:.1f}, {v:.1f}), in_view={in_view}")


def _get_rgb_frame(env, scene, device: str) -> np.ndarray:
    """Capture a valid RGB frame after simulation state settles."""
    camera = scene["camera"]
    action_dim = int(env.action_space.shape[-1])
    zero_action = torch.zeros(env.num_envs, action_dim, device=device)
    for _ in range(12):
        env.step(zero_action)
        env.sim.render()
        time.sleep(0.01)

    rgb_image = camera.data.output["rgb"][0].cpu().numpy()
    if rgb_image.dtype in (np.float32, np.float64):
        rgb_image = np.clip(rgb_image, 0.0, 1.0)
        rgb_image = (rgb_image * 255).astype(np.uint8)
    if rgb_image.ndim == 2:
        rgb_image = np.stack([rgb_image] * 3, axis=-1)
    elif rgb_image.shape[-1] == 4:
        rgb_image = rgb_image[:, :, :3]
    return rgb_image


def main():
    """Capture one frame at grasp and export QA artifacts."""
    print("Quick position VQA image + question generation")
    task_key = "video_00210"

    # Imports after PYTHONPATH setup
    from benchmark.sim_env.envs.running_cfg import get_heuristic_config
    from benchmark.sim_env.sim_env_factory_demo import make_env
    from benchmark.sim_env.sim_utils_demo.demo_sim_utils import load_sim_parameters

    # Load simulation + heuristic configs
    heuristic_cfg = get_heuristic_config(task_key)
    sim_cfgs = load_sim_parameters(project_root, task_key)
    sim_cfgs["scene_cfg"] = sim_cfgs.get("scene", {})
    task_data = _load_task_json(task_key)

    # Spawn Isaac Lab env
    env, _ = make_env(cfgs=sim_cfgs, num_envs=1, device="cuda:0")
    scene = env.scene

    # Output folder for PNG / JSON dumps
    output_dir = Path(f"/home/peiqiduan/OpenReal2Sim/benchmark/output/{task_key}/position_vqa_data")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Replay grasp trajectory from task.json
    print("Moving robot to grasp pose from task.json ...")
    try:
        _move_to_grasp(env, scene, sim_cfgs, heuristic_cfg, task_data, task_key)
    except Exception as e:
        print(f"Failed to reach grasp pose: {e}")
        return 1

    # Snapshot grasp camera RGB
    print("Capturing grasp-camera RGB ...")
    try:
        camera = scene["camera"]
        rgb_image = _get_rgb_frame(env, scene, env.device)
        print(f"RGB shape: {rgb_image.shape}")

        # Persist PNG frame
        image_filename = output_dir / "scene_frame.png"
        Image.fromarray(rgb_image).save(image_filename)
        print(f"Saved frame: {image_filename}")
    except Exception as e:
        print(f"RGB capture failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # Lazy-import QA helper
    from benchmark.pipeline.questions.simple_position_vqa import SimplePositionVQA

    # Derive Isaac Lab keys -> readable labels from task.json
    print("Loading object_name_mapping from task.json ...")
    try:
        # Isaac Lab keys vs dataset ids
        object_name_mapping = {}

        # Objects array lists dataset ids starting at 1
        for obj_info in task_data.get("objects", []):
            obj_id = obj_info.get("object_id", "")
            real_name = obj_info.get("object_name", "")

            # Isaac Lab naming uses zero padding; dataset ids start at 1
            isaac_lab_key = f"object_{int(obj_id) - 1:02d}"
            object_name_mapping[isaac_lab_key] = real_name
            print(f"  mapped {isaac_lab_key} -> {real_name}")

        # Fallback defaults when mapping stays empty
        if not object_name_mapping:
            print("  ! Empty mapping — falling back to defaults")
            object_name_mapping = {
                'object_00': 'signholder',  # Default inferred from dataset metadata
            }

    except Exception as e:
        print(f"  ! Failed to parse task.json ({e}); using defaults")
        object_name_mapping = {
            'object_00': 'signholder',
        }

    print(f"  object_name_mapping = {object_name_mapping}")

    # Instantiate QA helper
    print("Initializing SimplePositionVQA ...")
    vqa = SimplePositionVQA(scene, camera_name="camera", object_name_mapping=object_name_mapping)
    print(f"Available bodies: {vqa.available_objects}")

    # Ask five random relative-position questions
    print("\nSampling questions ...")
    questions = []

    # Five stochastic QA pairs
    for i in range(5):
        try:
            question = vqa.generate_random_question()
            result = vqa.ask_question(question.question)

            print(f"\nQuestion {i+1}:")
            print(f"  Q: {result['question']}")
            print(f"  A: {result['answer_text']}")
            print(f"  direction={result['answer_direction']}, confidence={result['confidence']:.3f}")

            questions.append({
                'question_id': i + 1,
                'question': result['question'],
                'answer': result['answer_text'],
                'direction': result['answer_direction'],
                'confidence': float(result['confidence']),
                'obj1': result['obj1'],
                'obj2': result['obj2'],
                'vector': result['vector'],
            })

        except Exception as e:
            print(f"Question {i+1} failed: {e}")

    # Serialize JSON + text artifacts
    scene_entities = [str(k) for k in scene.keys()] if hasattr(scene, "keys") else []
    image_height, image_width = int(rgb_image.shape[0]), int(rgb_image.shape[1])
    questions_file = output_dir / "questions.json"
    with open(questions_file, 'w', encoding='utf-8') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'image_file': 'scene_frame.png',
            'image_path': str(image_filename),
            'total_questions': len(questions),
            'available_objects': vqa.available_objects,
            'object_mapping': object_name_mapping,
            'multiple_choice_options': vqa.get_multiple_choice_options(),
            'questions': questions,
            'scene_info': {
                'camera_width': image_width,
                'camera_height': image_height,
                'available_entities': scene_entities,
            }
        }, f, indent=2, ensure_ascii=False)

    # Human-readable dump with bilingual-friendly ASCII labels
    questions_txt = output_dir / "questions_with_answers.txt"
    with open(questions_txt, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("Position VQA questions & answers\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Image: {image_filename.name}\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Object mapping: {object_name_mapping}\n")
        f.write(f"Available bodies: {vqa.available_objects}\n")
        f.write(f"MC options: {vqa.get_multiple_choice_options()}\n")
        f.write(f"Total questions: {len(questions)}\n\n")
        f.write("=" * 70 + "\n\n")

        for i, q in enumerate(questions, 1):
            f.write(f"Q{i}:\n")
            f.write(f"  Question: {q['question']}\n")
            f.write(f"  Answer: {q['answer']}\n")
            f.write(f"  Direction: {q['direction']}\n")
            f.write(f"  Confidence: {q['confidence']:.3f}\n")
            f.write(f"  Obj1: {q['obj1']}\n")
            f.write(f"  Obj2: {q['obj2']}\n")
            f.write(f"  Vector: {q['vector']}\n")
            f.write("-" * 70 + "\n\n")

    # Multiple-choice formatted sheet
    multiple_choice_file = output_dir / "multiple_choice_questions.txt"
    with open(multiple_choice_file, 'w', encoding='utf-8') as f:
        f.write("Position VQA — multiple-choice layout\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Image: {image_filename.name}\n")
        f.write(f"Total questions: {len(questions)}\n\n")
        f.write("=" * 70 + "\n\n")

        for i, q in enumerate(questions, 1):
            f.write(f"Q{i}:\n")
            f.write(f"  Prompt: {q['question']}\n")
            f.write(f"  \n")
            f.write(f"  Options:\n")
            for j, option in enumerate(vqa.get_multiple_choice_options(), 1):
                is_correct = (option.lower() in q['answer'].lower() or
                             q['answer'].lower() in option.lower())
                marker = "✓" if is_correct else "  "
                f.write(f"    {marker} {j}. {option}\n")

            f.write(f"  \n")
            f.write(f"  Correct answer: {q['answer']}\n")
            f.write(f"  Direction label: {q['direction']}\n")
            f.write(f"  Confidence: {q['confidence']:.3f}\n")
            f.write("-" * 70 + "\n\n")

    print("\nDone.")
    print(f"Image: {image_filename}")
    print(f"Questions JSON: {questions_file}")
    print(f"Questions TXT: {questions_txt}")
    print(f"Total questions: {len(questions)}")

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", default=True)  # Isaac Sim headless
    parser.add_argument("--enable_cameras", action="store_true", default=True)
    args = parser.parse_args()

    app_launcher = AppLauncher(headless=args.headless, enable_cameras=args.enable_cameras)
    simulation_app = app_launcher.app

    try:
        exit(main())
    finally:
        simulation_app.close()