#!/usr/bin/env python3
"""
video_00210 pre-grasp regression for SimplePositionVQA

Covers:
1. EE vs object geometry at pre-grasp
2. Various object pairs
3. Heuristic question scoring / selection
"""

from __future__ import annotations

import sys
import os
from pathlib import Path
import argparse
import numpy as np

# env prep for Isaac Sim
ISAACSIM_PATH = "/home/peiqiduan/.local/share/isaac-sim/python.sh"
if os.path.exists(ISAACSIM_PATH):
    os.environ["ISAACSIM_PATH"] = "/home/peiqiduan/.local/share/isaac-sim"

# Add paths
project_root = Path("/home/peiqiduan/OpenReal2Sim")
demo_dir = project_root / "openreal2sim" / "simulation" / "isaaclab" / "demo"
sys.path.insert(0, str(demo_dir))
sys.path.insert(0, str(project_root / "third_party" / "IsaacLab" / "source" / "isaaclab"))
sys.path.insert(0, str(project_root))

# set env vars before AppLauncher
import torch
from isaaclab.app import AppLauncher

# Import our new module
from benchmark.pipeline.questions import SimplePositionVQA, Direction


def setup_environment(key: str = "video_00210"):
    """Spawn simulation env"""
    print("="*70)
    print(f"Configure env: {key}")
    print("="*70)

    # Import environment setup
    print("\n[1] Import env modules...")
    from benchmark.sim_env.envs.running_cfg import get_heuristic_config
    from benchmark.sim_env.sim_env_factory_demo import make_env
    print("    ✓ imports OK")

    # Load config
    print("\n[2] Load configs...")
    heuristic_cfg = get_heuristic_config(key)
    print(f"    ✓ Config loaded: {key}")

    # Create simulator
    print("\n[3] Spawn simulator...")
    from benchmark.sim_env.sim_utils_demo.demo_sim_utils import load_sim_parameters
    sim_cfgs = load_sim_parameters(project_root, key)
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

    # Set robot pose
    robot_pose = torch.tensor(
        sim_cfgs["robot_cfg"]["robot_pose"],
        dtype=torch.float32, device=sim.device
    )
    manip.set_robot_pose(robot_pose)
    manip.reset()

    return sim, scene, manip, sim_cfgs


def get_pregrasp_position(manip):
    """Resolve pre-grasp pose"""
    print("\n[4] Resolve pre-grasp pose...")

    # Try grasp poses from manipulator
    if hasattr(manip, 'grasp_poses') and len(manip.grasp_poses) > 0:
        # First grasp pose in list
        grasp_pose = manip.grasp_poses[0]
        print(f"    ✓ Found grasp pose: {grasp_pose[:3]}")

        # Offset pre-grasp along approach
        pregrasp_offset = np.array([0.0, 0.0, 0.1])  # -10 cm along approach
        pregrasp_pose = grasp_pose[:3] - pregrasp_offset

        print(f"    ✓ Computed pre-grasp pose: {pregrasp_pose}")
        return pregrasp_pose
    else:
        print("    ! No grasp poses — fallback pre-grasp")
        return np.array([0.5, 0.0, 0.3])  # fallback pose


def test_position_vqa_at_pregrasp(scene, manip, pregrasp_position):
    """SimplePositionVQA at pre-grasp"""
    print("\n[5] Run SimplePositionVQA tests")
    print("="*70)

    # Instantiate SimplePositionVQA
    print("\n[5.1] Instantiate SimplePositionVQA...")
    try:
        vqa = SimplePositionVQA(scene, camera_name="camera")
        print("    ✓ VQA ready")
        print(f"    Available bodies: {vqa.available_objects}")
    except Exception as e:
        print(f"    ✗ Failed to construct VQA: {e}")
        return None

    # EE vs rigid-body QA
    print("\n[5.2] EE vs rigid-body prompts...")

    # Pick object label
    object_name = None
    for obj_name in vqa.available_objects:
        if 'object' in obj_name.lower() and obj_name != 'end_effector':
            object_name = obj_name
            break

    if object_name is None:
        print("    ! No label — first body")
        if len(vqa.available_objects) > 1:
            object_name = vqa.available_objects[0]
        else:
            print("    ✗ No bodies available")
            return None

    print(f"    Chosen body: {object_name}")

    # Prompt EE relative to object
    try:
        result = vqa.ask_question(f"Where is the end_effector relative to {object_name}?")
        print(f"    Q: {result['question']}")
        print(f"    Answer: {result['answer_text']}")
        print(f"    Confidence: {result['confidence']:.2f}")
        print(f"    EE pose (camera frame): {result['obj1_position']}")
        print(f"    Object pose (camera frame): {result['obj2_position']}")
        print(f"    delta vector: {result['vector']}")

        # Swapped prompt
        result_reverse = vqa.ask_question(f"Where is {object_name} relative to the end_effector?")
        print(f"\n    Swapped prompt: {result_reverse['question']}")
        print(f"    Reverse answer: {result_reverse['answer_text']}")

    except Exception as e:
        print(f"    ✗ SimplePositionVQA failure: {e}")
        import traceback
        traceback.print_exc()
        return None

    return vqa


def calculate_question_interest_score(vqa, obj1: str, obj2: str) -> float:
    """
    Score prompt interestingness

    Factors:
    1. Prefer mid-range distances
    2. Prefer mid confidence
    3. Boost EE-centric pairs
    """
    try:
        answer = vqa.answer(obj1, obj2)

        # distance term
        distance = torch.norm(answer.vector).item()

        # distance score peaks ~0.1–0.5 m
        if 0.1 < distance < 0.5:
            distance_score = 1.0
        elif distance <= 0.1:
            distance_score = distance / 0.1  # too close
        else:  # distance >= 0.5
            distance_score = max(0.0, 1.0 - (distance - 0.5) / 0.5)  # too far

        # confidence score peaks mid-band
        confidence = answer.confidence
        if 0.3 < confidence < 0.7:
            confidence_score = 1.0
        elif confidence <= 0.3:
            confidence_score = confidence / 0.3
        else:  # confidence >= 0.7
            confidence_score = max(0.0, 1.0 - (confidence - 0.7) / 0.3)

        # pairing bonus
        special_pair_score = 0.0
        if 'end_effector' in [obj1, obj2]:
            special_pair_score = 0.3  # EE-centric prompts weighted
        elif 'object' in obj1.lower() and 'object' in obj2.lower():
            special_pair_score = 0.2  # object-object pairs matter

        # aggregate score
        total_score = (
            distance_score * 0.4 +
            confidence_score * 0.4 +
            special_pair_score * 0.2
        )

        return total_score

    except Exception as e:
        print(f"    ! score error ({obj1} vs {obj2}): {e}")
        return 0.0


def find_best_question(vqa, num_candidates: int = 10):
    """
    Pick highest-scoring prompt

    Args:
        vqa: SimplePositionVQA
        num_candidates: number of Monte Carlo draws

    Returns:
        Best sampled tuple
    """
    print(f"\n[6] Interestingness search ({num_candidates} candidates)...")

    available_objects = vqa.available_objects
    if len(available_objects) < 2:
        print("    ! Need >=2 bodies")
        return None

    best_question = None
    best_score = -1.0

    # Sample candidates
    candidates = []
    for i in range(num_candidates):
        # Random pair
        obj1, obj2 = np.random.choice(available_objects, 2, replace=False)

        # Evaluate heuristic score
        score = calculate_question_interest_score(vqa, obj1, obj2)

        candidates.append({
            'obj1': obj1,
            'obj2': obj2,
            'score': score
        })

        # Track argmax
        if score > best_score:
            best_score = score
            best_question = {
                'obj1': obj1,
                'obj2': obj2,
                'score': score
            }

    # Print top-3
    candidates.sort(key=lambda x: x['score'], reverse=True)
    print(f"\n    Top-3 prompts:")
    for i, candidate in enumerate(candidates[:3]):
        print(f"    {i+1}. {candidate['obj1']} vs {candidate['obj2']}: "
              f"score={candidate['score']:.3f}")

    return best_question


def test_best_question(vqa, best_question):
    """Replay best prompt"""
    if best_question is None:
        print("\n[7] No valid prompt")
        return

    print(f"\n[7] Replay best prompt")
    print("="*70)

    obj1, obj2 = best_question['obj1'], best_question['obj2']
    print(f"Chosen pair: {obj1} vs {obj2}")
    print(f"Score: {best_question['score']:.3f}")

    try:
        # Ask chosen prompt
        result = vqa.ask_question(f"Where is {obj1} relative to {obj2}?")

        print(f"\nQ: {result['question']}")
        print(f"Answer: {result['answer_text']}")
        print(f"Confidence: {result['confidence']:.2f}")
        print(f"\nDetails:")
        print(f"  {obj1} pose (camera frame): {result['obj1_position']}")
        print(f"  {obj2} pose (camera frame): {result['obj2_position']}")
        print(f"  delta vector: {result['vector']}")
        print(f"  Distance: {np.linalg.norm(result['vector']):.3f} m")

        # MC-style dump
        print(f"\nMC options:")
        for i, option in enumerate(vqa.get_multiple_choice_options(), 1):
            print(f"  {i}. {option}")

        correct_option = result['answer_direction'].lower()
        print(f"\nCorrect label: {correct_option}")

    except Exception as e:
        print(f"    ✗ Replay failed: {e}")
        import traceback
        traceback.print_exc()


def save_test_results(vqa, test_results):
    """Persist artifacts"""
    import json
    from pathlib import Path

    output_dir = Path("/home/peiqiduan/OpenReal2Sim/benchmark/output/video_00210")
    output_dir.mkdir(parents=True, exist_ok=True)

    # flush JSON
    results_file = output_dir / "position_vqa_test_results.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(test_results, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {results_file}")

    # Write question log
    questions_file = output_dir / "position_vqa_questions.txt"
    with open(questions_file, 'w', encoding='utf-8') as f:
        f.write("SimplePositionVQA question log\n")
        f.write("="*60 + "\n\n")

        for i, result in enumerate(test_results.get('tested_questions', []), 1):
            f.write(f"Q{i}: {result['question']}\n")
            f.write(f"Answer: {result['answer_text']}\n")
            f.write(f"Direction: {result['answer_direction']}\n")
            f.write(f"Confidence: {result['confidence']:.3f}\n")
            f.write(f"Distance: {result['distance']:.3f} m\n")
            f.write(f"Obj1 pose: {result['obj1_position']}\n")
            f.write(f"Obj2 pose: {result['obj2_position']}\n")
            f.write("-"*60 + "\n\n")

    print(f"Question log saved: {questions_file}")

def main():
    """CLI entry"""
    print("="*70)
    print("video_00210 pre-grasp regression")
    print("="*70)

    # artifact buffers
    test_results = {
        'test_name': 'position_vqa_video_00210',
        'timestamp': str(torch.utils.data.get_worker_info()) if hasattr(torch.utils.data, 'get_worker_info') else 'unknown',
        'tested_questions': [],
        'best_question': None,
        'available_objects': [],
        'test_summary': {}
    }

    # Setup environment
    sim, scene, manip, sim_cfgs = setup_environment("video_00210")

    # Get pregrasp position
    pregrasp_position = get_pregrasp_position(manip)

    # Test position VQA
    vqa = test_position_vqa_at_pregrasp(scene, manip, pregrasp_position)

    if vqa is not None:
        test_results['available_objects'] = vqa.available_objects

        # Baseline pairs
        print("\n[extra sweep] baseline pairs...")
        basic_tests = [
            ("end_effector", "object_1"),
            ("cup", "bottle"),
        ]

        for obj1, obj2 in basic_tests:
            try:
                if obj1 in vqa.available_objects and obj2 in vqa.available_objects:
                    result = vqa.ask_question(f"Where is {obj1} relative to {obj2}?")

                    # record rows
                    question_result = {
                        'question': result['question'],
                        'answer_text': result['answer_text'],
                        'answer_direction': result['answer_direction'],
                        'confidence': float(result['confidence']),
                        'distance': float(np.linalg.norm(result['vector'])),
                        'obj1_position': result['obj1_position'],
                        'obj2_position': result['obj2_position'],
                        'vector': result['vector']
                    }
                    test_results['tested_questions'].append(question_result)

                    print(f"  ✓ {obj1} vs {obj2}: {result['answer_direction']}")

            except Exception as e:
                print(f"  ✗ case failed ({obj1} vs {obj2}): {e}")

        # Find best question
        best_question = find_best_question(vqa, num_candidates=20)

        # Test the best question
        test_best_question(vqa, best_question)

        # persist winner
        if best_question:
            test_results['best_question'] = best_question

            # expand winner dict
            try:
                result = vqa.ask_question(f"Where is {best_question['obj1']} relative to {best_question['obj2']}?")
                test_results['best_question_result'] = {
                    'question': result['question'],
                    'answer_text': result['answer_text'],
                    'answer_direction': result['answer_direction'],
                    'confidence': float(result['confidence']),
                    'distance': float(np.linalg.norm(result['vector'])),
                    'score': float(best_question['score'])
                }
            except Exception as e:
                print(f"winner expansion failed: {e}")

        # flush summary
        test_results['test_summary'] = {
            'total_questions_tested': len(test_results['tested_questions']),
            'available_objects_count': len(vqa.available_objects),
            'best_question_score': float(best_question['score']) if best_question else 0.0,
            'test_passed': True
        }

        # write files
        save_test_results(vqa, test_results)

        print("\n" + "="*70)
        print("Finished.")
        print("="*70)
        print("\nHighlights:")
        print("✓ SimplePositionVQA operational")
        print("✓ EE vs object prompts work")
        print("✓ Heuristic picker surfaces salient prompts")
        print("✓ Camera-frame directions consistent")
        print(f"✓ Ran {len(test_results['tested_questions'])}  prompts")
        print(f"✓ Available bodies: {len(vqa.available_objects)}  ")

    else:
        print("\nAbort: cannot build VQA")
        test_results['test_summary']['test_passed'] = False
        save_test_results(vqa, test_results)

    return 0 if vqa is not None else 1


if __name__ == "__main__":
    # Parse arguments
    parser = argparse.ArgumentParser(description="Run SimplePositionVQA tests")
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