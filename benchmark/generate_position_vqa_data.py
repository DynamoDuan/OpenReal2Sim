#!/usr/bin/env python3
"""
Capture RGB from Isaac Lab and emit SimplePosition VQA dumps.

Steps:
1. Grab current-frame RGB from the configured camera.
2. Sample SimplePosition QA pairs.
3. Save PNG + JSON + TXT summaries.
"""

from __future__ import annotations

import sys
import os
from pathlib import Path
import argparse
import json
import numpy as np
from PIL import Image
from datetime import datetime

# Add paths
project_root = Path("/home/peiqiduan/OpenReal2Sim")
demo_dir = project_root / "openreal2sim" / "simulation" / "isaaclab" / "demo"
sys.path.insert(0, str(demo_dir))
sys.path.insert(0, str(project_root / "third_party" / "IsaacLab" / "source" / "isaaclab"))
sys.path.insert(0, str(project_root))

import torch
from isaaclab.app import AppLauncher

# Import VQA module
from benchmark.pipeline.questions.simple_position_vqa import SimplePositionVQA


def setup_scene():
    """Instantiate heuristic scene + manip helpers."""
    from benchmark.sim_env.envs.running_cfg import get_heuristic_config
    from benchmark.sim_env.sim_env_factory_demo import make_env
    from benchmark.sim_env.sim_utils_demo.demo_sim_utils import load_sim_parameters
    from benchmark.sim_env.sim_heuristic_manip import HeuristicManipulation

    # Load config
    heuristic_cfg = get_heuristic_config("video_00210")
    sim_cfgs = load_sim_parameters(project_root, "video_00210")
    sim_cfgs["scene_cfg"] = sim_cfgs.get("scene", {})

    # Create simulator
    env, _ = make_env(cfgs=sim_cfgs, num_envs=1, device="cuda:0")
    sim, scene = env.sim, env.scene

    # Create manipulation helper
    manip = HeuristicManipulation(
        sim, scene, sim_cfgs=sim_cfgs,
        args=argparse.Namespace(headless=True),
        out_dir=Path("output"),
        img_folder="video_00210",
        data_dir=Path("h5py") / "video_00210",
        num_trials=heuristic_cfg.num_trials,
        grasp_num=heuristic_cfg.grasp_num,
        robot=heuristic_cfg.robot,
        goal_offset=heuristic_cfg.goal_offset,
        save_interval=sim_cfgs.get("save_interval", 10),
        decimation=sim_cfgs.get("decimation", 1),
        grasps_use=heuristic_cfg.grasps_use,
        grasp_delta=heuristic_cfg.grasp_delta
    )

    # Set robot pose
    robot_pose = torch.tensor(
        sim_cfgs["robot_cfg"]["robot_pose"],
        dtype=torch.float32, device=sim.device
    )
    manip.set_robot_pose(robot_pose)
    manip.reset()

    return sim, scene, manip


def capture_image_and_generate_questions(scene, output_dir: str, num_questions: int = 10):
    """Render RGB once and emit QA artifacts."""
    print("=" * 70)
    print("Position VQA capture")
    print("=" * 70)

    # Output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Synthetic mapping for demo scenes
    object_name_mapping = {
        'object_00': 'apple',
        'object_01': 'cup',
        'object_02': 'bottle',
        'object_03': 'bowl',
    }

    print("\n[1] Instantiate SimplePositionVQA ...")
    vqa = SimplePositionVQA(scene, camera_name="camera", object_name_mapping=object_name_mapping)
    print(f"    OK — bodies tracked by VQA: {vqa.available_objects}")

    print("\n[2] Capture RGB frame ...")
    try:
        camera = scene['camera']

        if hasattr(camera.data, 'rgb'):
            rgb_image = camera.data.rgb[0].cpu().numpy()  # [H, W, C]
            print(f"    RGB tensor shape: {rgb_image.shape}")
        else:
            print("    Camera lacks RGB tensor.")
            return None

        # Save PNG snapshot
        image_filename = output_path / "position_vqa_scene.png"
        Image.fromarray((rgb_image * 255).astype(np.uint8)).save(image_filename)
        print(f"    Saved PNG: {image_filename}")

    except Exception as e:
        print(f"    RGB capture failed: {e}")
        return None

    print(f"\n[3] Sample {num_questions} QA pairs ...")

    questions_data = []

    for i in range(num_questions):
        try:
            # Random QA pair
            question = vqa.generate_random_question()
            result = vqa.ask_question(question.question)

            print(f"\n  Question {i+1}:")
            print(f"    Q: {result['question']}")
            print(f"    A: {result['answer_text']}")
            print(f"    dir={result['answer_direction']}")
            print(f"    confidence={result['confidence']:.3f}")
            print(f"    |vector|={torch.norm(torch.tensor(result['vector'])).item():.3f} m")

            # Record structured payload
            question_data = {
                'question_id': i + 1,
                'question': result['question'],
                'answer': result['answer_text'],
                'direction': result['answer_direction'],
                'confidence': float(result['confidence']),
                'distance': float(torch.norm(torch.tensor(result['vector'])).item()),
                'obj1': result['obj1'],
                'obj2': result['obj2'],
                'obj1_position': result['obj1_position'],
                'obj2_position': result['obj2_position'],
                'vector': result['vector'],
                'multiple_choice_options': vqa.get_multiple_choice_options(),
                'image_file': str(image_filename.name)
            }
            questions_data.append(question_data)

        except Exception as e:
            print(f"    Question {i+1} failed: {e}")
            import traceback
            traceback.print_exc()

    # Write JSON bundle
    questions_file = output_path / "position_vqa_questions.json"
    with open(questions_file, 'w', encoding='utf-8') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'image_file': str(image_filename.name),
            'image_path': str(image_filename),
            'total_questions': len(questions_data),
            'available_objects': vqa.available_objects,
            'object_mapping': object_name_mapping,
            'questions': questions_data
        }, f, indent=2, ensure_ascii=False)

    print(f"\n[4] JSON saved to {questions_file}")

    # Plain-text companion log
    questions_txt = output_path / "position_vqa_questions.txt"
    with open(questions_txt, 'w', encoding='utf-8') as f:
        f.write("Position VQA bundle\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"PNG: {image_filename.name}\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Bodies: {vqa.available_objects}\n")
        f.write(f"Mapping: {object_name_mapping}\n")
        f.write(f"Questions: {len(questions_data)}\n\n")
        f.write("=" * 60 + "\n\n")

        for i, q in enumerate(questions_data, 1):
            f.write(f"Q{i}:\n")
            f.write(f"  Prompt: {q['question']}\n")
            f.write(f"  Answer: {q['answer']}\n")
            f.write(f"  Direction: {q['direction']}\n")
            f.write(f"  Confidence: {q['confidence']:.3f}\n")
            f.write(f"  |vector|: {q['distance']:.3f} m\n")
            f.write(f"  Obj1: {q['obj1']}\n")
            f.write(f"  Obj2: {q['obj2']}\n")
            f.write(f"  MC options: {q['multiple_choice_options']}\n")
            f.write("-" * 60 + "\n\n")

    print(f"    Plain-text log: {questions_txt}")

    print("\n" + "=" * 70)
    print("Done.")
    print("=" * 70)
    print(f"\nPNG: {image_filename}")
    print(f"JSON: {questions_file}")
    print(f"TXT: {questions_txt}")
    print(f"Samples: {len(questions_data)}")

    return {
        'image_file': str(image_filename),
        'questions_file': str(questions_file),
        'questions_txt': str(questions_txt),
        'total_questions': len(questions_data),
        'questions_data': questions_data
    }


def main():
    """CLI entry."""
    print("=" * 70)
    print("Position VQA generator")
    print("=" * 70)

    print("\nBuilding Isaac Lab scene ...")
    sim, scene, manip = setup_scene()
    print("    Scene ready.")

    # Capture image and generate questions
    output_dir = "/home/peiqiduan/OpenReal2Sim/benchmark/output/video_00210/position_vqa_data"
    result = capture_image_and_generate_questions(scene, output_dir, num_questions=15)

    if result:
        print(f"\nGenerated {result['total_questions']} QA pairs.")
        print(f"Artifacts under: {output_dir}")
        return 0
    else:
        print("\nGeneration aborted.")
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render RGB + emit SimplePosition VQA dumps.")
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--enable_cameras", action="store_true", default=True)
    args = parser.parse_args()

    # Launch app
    app_launcher = AppLauncher(headless=args.headless, enable_cameras=args.enable_cameras)
    simulation_app = app_launcher.app

    try:
        exit(main())
    finally:
        simulation_app.close()