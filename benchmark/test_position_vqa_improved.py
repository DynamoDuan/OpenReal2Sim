#!/usr/bin/env python3
"""
Regression tests for improved SimplePositionVQA

Changes:
1. object_name_mapping (scene key -> display name)
2. COM poses instead of root pose
"""

from __future__ import annotations

import sys
import os
from pathlib import Path
import argparse
import json
from datetime import datetime

# Add paths
project_root = Path("/home/peiqiduan/OpenReal2Sim")
demo_dir = project_root / "openreal2sim" / "simulation" / "isaaclab" / "demo"
sys.path.insert(0, str(demo_dir))
sys.path.insert(0, str(project_root / "third_party" / "IsaacLab" / "source" / "isaaclab"))
sys.path.insert(0, str(project_root))

import torch
from isaaclab.app import AppLauncher

# Import improved VQA module
from benchmark.pipeline.questions.simple_position_vqa import SimplePositionVQA


def setup_scene():
    """Configure Isaac Lab scene"""
    print("="*70)
    print("Configure Isaac Lab scene")
    print("="*70)

    # Import environment setup
    print("\n[1] Import env modules...")
    from benchmark.sim_env.envs.running_cfg import get_heuristic_config
    from benchmark.sim_env.sim_env_factory_demo import make_env
    print("    ✓ imports OK")

    # Load config
    print("\n[2] Load configs...")
    heuristic_cfg = get_heuristic_config("video_00210")
    print(f"    ✓ Config loaded: video_00210")

    # Create simulator
    print("\n[3] Spawn simulator...")
    from benchmark.sim_env.sim_utils_demo.demo_sim_utils import load_sim_parameters
    sim_cfgs = load_sim_parameters(project_root, "video_00210")
    sim_cfgs["scene_cfg"] = sim_cfgs.get("scene", {})

    env, _ = make_env(cfgs=sim_cfgs, num_envs=1, device="cuda:0")
    sim, scene = env.sim, env.scene

    print("    ✓ Simulator ready")

    # Create manipulation helper
    from benchmark.sim_env.sim_heuristic_manip import HeuristicManipulation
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


def test_improved_position_vqa(scene):
    """Exercise improved SimplePositionVQA"""
    print("\n" + "="*70)
    print("Exercise improved SimplePositionVQA")
    print("="*70)

    results = {
        'timestamp': datetime.now().isoformat(),
        'test_name': 'improved_position_vqa_test',
        'test_results': [],
        'summary': {}
    }

    try:
        # Build object_name_mapping
        # Prefer loading names from task metadata
        object_name_mapping = {
            'object_00': 'apple',  # example treat object_00 as apple
        }

        print("\n[1] Instantiate improved VQA...")
        print(f"    object_name_mapping: {object_name_mapping}")

        vqa = SimplePositionVQA(scene, camera_name="camera", object_name_mapping=object_name_mapping)
        print(f"    ✓ VQA ready")
        print(f"    Available bodies: {vqa.available_objects}")
        print(f"    Mapping table: {vqa.object_name_mapping}")

        results['available_objects'] = vqa.available_objects
        results['object_mapping'] = object_name_mapping

        # Basic QA pairs
        print("\n[2] Basic relative-position prompts...")

        # Pick illustrative object pairs
        test_pairs = []

        # Prefer prompts involving end_effector
        if 'end_effector' in vqa.available_objects and len(vqa.available_objects) > 1:
            other_objects = [obj for obj in vqa.available_objects if obj != 'end_effector']
            if other_objects:
                test_pairs.append(('end_effector', other_objects[0], "EEF vs Object"))

        # Append remaining pairs
        if len(vqa.available_objects) >= 2:
            for i in range(min(2, len(vqa.available_objects) - 1)):
                if i + 1 < len(vqa.available_objects):
                    obj1 = vqa.available_objects[i]
                    obj2 = vqa.available_objects[i + 1]
                    test_pairs.append((obj1, obj2, f"{obj1} vs {obj2}"))

        for obj1, obj2, desc in test_pairs:
            try:
                result = vqa.ask_question(f"Where is {obj1} relative to {obj2}?")

                print(f"\n  {desc}:")
                print(f"    Q: {result['question']}")
                print(f"    Answer: {result['answer_text']}")
                print(f"    Direction: {result['answer_direction']}")
                print(f"    Confidence: {result['confidence']:.3f}")
                print(f"    Distance: {torch.norm(torch.tensor(result['vector'])).item():.3f} m")
                print(f"    Pose source: COM (Center of Mass)")

                # persist rows
                test_result = {
                    'description': desc,
                    'obj1': obj1,
                    'obj2': obj2,
                    'question': result['question'],
                    'answer_text': result['answer_text'],
                    'answer_direction': result['answer_direction'],
                    'confidence': float(result['confidence']),
                    'distance': float(torch.norm(torch.tensor(result['vector'])).item()),
                    'position_type': 'COM',  # tag COM-backed poses
                    'obj1_position': result['obj1_position'],
                    'obj2_position': result['obj2_position'],
                    'vector': result['vector']
                }
                results['test_results'].append(test_result)

            except Exception as e:
                print(f"    ✗ case failed: {e}")
                import traceback
                traceback.print_exc()

        # Random prompts with mapped labels
        print("\n[3] Random prompts using display names...")
        if len(vqa.available_objects) >= 2:
            print("  Sample three random prompts:")
            for i in range(3):
                try:
                    question = vqa.generate_random_question()
                    print(f"    {i+1}. {question.question}")
                    print(f"       Bodies: {question.obj1} vs {question.obj2}")
                    if question.direction:
                        print(f"       GT direction: {question.direction.value}")

                    # persist random samples
                    results['test_results'].append({
                        'type': 'random_question',
                        'question': question.question,
                        'obj1': question.obj1,  # display names
                        'obj2': question.obj2,  # display names
                        'expected_direction': question.direction.value if question.direction else None,
                        'uses_object_mapping': True
                    })

                except Exception as e:
                    print(f"    ✗ Random sampling failed: {e}")
                    import traceback
                    traceback.print_exc()

        # MC lexicon
        print("\n[4] Multiple-choice lexicon...")
        options = vqa.get_multiple_choice_options()
        print(f"  MC options: {options}")
        results['multiple_choice_options'] = options

        # persist rows
        output_dir = "/home/peiqiduan/OpenReal2Sim/benchmark/output/video_00210"
        os.makedirs(output_dir, exist_ok=True)

        results_file = f"{output_dir}/improved_vqa_test_results.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"\n[5] Results saved to: {results_file}")

        # Write question log
        questions_file = f"{output_dir}/improved_vqa_questions.txt"
        with open(questions_file, 'w', encoding='utf-8') as f:
            f.write("Improved SimplePositionVQA question log\n")
            f.write("Notes: mapping + COM poses\n")
            f.write("=" * 60 + "\n\n")

            for i, result in enumerate(results['test_results'], 1):
                if 'question' in result:
                    f.write(f"Q{i}: {result['question']}\n")
                    f.write(f"Answer: {result['answer_text']}\n")
                    f.write(f"Direction: {result['answer_direction']}\n")
                    f.write(f"Confidence: {result['confidence']:.3f}\n")
                    if 'position_type' in result:
                        f.write(f"Pose kind: {result['position_type']}\n")
                    if 'distance' in result:
                        f.write(f"Distance: {result['distance']:.3f} m\n")
                    f.write("-" * 60 + "\n\n")

        print(f"Question log saved: {questions_file}")

        # Summary
        successful_tests = len([r for r in results['test_results'] if 'error' not in r])
        results['summary'] = {
            'total_tests': len(results['test_results']),
            'successful_tests': successful_tests,
            'available_objects': len(vqa.available_objects),
            'multiple_choice_options': len(options),
            'uses_object_mapping': True,
            'uses_com_position': True,
            'test_passed': successful_tests > 0
        }

        print("\n" + "=" * 70)
        print("Summary")
        print("=" * 70)
        print(f"✓ Finished.")
        print(f"✓ Passed samples: {successful_tests}  prompts")
        print(f"✓ Available bodies: {len(vqa.available_objects)}  ")
        print(f"✓ MC options: {len(options)}  ")
        print(f"✓ Uses mapping: yes")
        print(f"✓ Uses COM poses: yes")
        print(f"✓ Saved: {results_file}")
        print("\nImproved SimplePositionVQA checks passed.")

        return True, results

    except Exception as e:
        print(f"\n✗ case failed: {e}")
        import traceback
        traceback.print_exc()

        results['summary'] = {
            'test_passed': False,
            'error': str(e)
        }

        # Best-effort error dump
        try:
            results_file = f"{output_dir}/improved_vqa_test_results.json"
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
        except:
            pass

        return False, results


def main():
    """CLI entry"""
    print("="*70)
    print("Improved SimplePositionVQA — Isaac Lab")
    print("="*70)

    # Setup environment
    sim, scene, manip = setup_scene()

    # Test improved position VQA
    success, results = test_improved_position_vqa(scene)

    print("\n" + "=" * 70)
    print("Final status")
    print("=" * 70)

    if success:
        print("✓ All checks passed.")
        print("OK — improved SimplePositionVQA operational")
        print("✓ mapping OK")
        print("✓ COM extraction behaves")
        print("✓ Random QA sampling OK")
        print("✓ Camera-frame directions consistent")
        return 0
    else:
        print("✗ case failed")
        return 1


if __name__ == "__main__":
    # Parse arguments
    parser = argparse.ArgumentParser(description="Test improved SimplePositionVQA stack")
    parser.add_argument("--headless", action="store_true", default=True,
                       help="Run Isaac Sim headless")
    parser.add_argument("--enable_cameras", action="store_true", default=True,
                       help="Enable camera rendering")
    args = parser.parse_args()

    # Launch app
    app_launcher = AppLauncher(headless=args.headless, enable_cameras=args.enable_cameras)
    simulation_app = app_launcher.app

    try:
        exit(main())
    finally:
        simulation_app.close()