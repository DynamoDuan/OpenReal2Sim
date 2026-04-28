#!/usr/bin/env python3
"""
Lightweight unit-style checks for SimplePositionVQA (mock scene, no Isaac Sim).
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import json
from datetime import datetime

from pipeline.questions.simple_position_vqa import SimplePositionVQA, Direction


class SimpleMockScene:
    """Minimal scene shim for exercising coordinate transforms."""

    def __init__(self):
        self.data = {
            'camera_pos': torch.tensor([[0.0, 0.0, 1.0]]),
            'camera_quat': torch.tensor([[0.707, 0.0, 0.0, 0.707]]),
            'ee_pos': torch.tensor([[0.45, 0.05, 0.32]]),
        }

        self.objects = {
            'object_1': self._create_object([0.5, 0.2, 0.3]),
            'object_2': self._create_object([0.3, -0.1, 0.4]),
            'cup': self._create_object([0.4, 0.0, 0.35]),
            'bottle': self._create_object([0.6, 0.1, 0.25]),
        }

    def _create_object(self, pos):
        class MockObj:
            def __init__(self, position):
                self.data = type('obj', (), {'pos_w': torch.tensor([position])})()
        return MockObj(pos)

    def get(self, name):
        if name == 'camera':
            return self._create_camera()
        elif name == 'robot':
            return self._create_robot()
        else:
            return self.objects.get(name)

    def items(self):
        """Iterate `(name, entity)` pairs like a mapping."""
        all_items = [('camera', self._create_camera()),
                    ('robot', self._create_robot())]
        all_items.extend(self.objects.items())
        return all_items

    def __contains__(self, key):
        return key in self.objects or key in ['camera', 'robot']

    def _create_camera(self):
        class MockCam:
            def __init__(self):
                self.data = type('obj', (), {
                    'pos_w': torch.tensor([[0.0, 0.0, 1.0]]),
                    'quat_w_ros': torch.tensor([[0.707, 0.0, 0.0, 0.707]])
                })()
        return MockCam()

    def _create_robot(self):
        class MockRobot:
            def __init__(self):
                self.data = type('obj', (), {
                    'ee_pos_w': torch.tensor([[0.45, 0.05, 0.32]])
                })()
        return MockRobot()


def main():
    """Run mock QA smoke tests and dump JSON/TXT artifacts."""
    print("=" * 60)
    print("SimplePositionVQA smoke test")
    print("=" * 60)

    results = {
        'timestamp': datetime.now().isoformat(),
        'test_name': 'simple_position_vqa_test',
        'test_results': [],
        'summary': {}
    }

    scene = SimpleMockScene()

    try:
        print("\n[1] Instantiate VQA ...")
        vqa = SimplePositionVQA(scene, camera_name="camera")
        print("    OK — SimplePositionVQA constructed")
        print(f"    Bodies available to QA: {vqa.available_objects}")

        results['available_objects'] = vqa.available_objects

        print("\n[2] Relative-position prompts ...")
        test_cases = [
            ("end_effector", "object_1", "EEF vs Object 1"),
            ("cup", "bottle", "Cup vs Bottle"),
            ("object_1", "object_2", "Object 1 vs Object 2"),
        ]

        for obj1, obj2, desc in test_cases:
            try:
                result = vqa.ask_question(f"Where is {obj1} relative to {obj2}?")

                print(f"\n  {desc}:")
                print(f"    Q: {result['question']}")
                print(f"    A: {result['answer_text']}")
                print(f"    dir: {result['answer_direction']}")
                print(f"    confidence: {result['confidence']:.3f}")

                test_result = {
                    'description': desc,
                    'obj1': obj1,
                    'obj2': obj2,
                    'question': result['question'],
                    'answer_text': result['answer_text'],
                    'answer_direction': result['answer_direction'],
                    'confidence': float(result['confidence']),
                    'obj1_position': result['obj1_position'],
                    'obj2_position': result['obj2_position'],
                    'vector': result['vector']
                }
                results['test_results'].append(test_result)

            except Exception as e:
                print(f"    FAIL: {e}")
                test_result = {
                    'description': desc,
                    'error': str(e)
                }
                results['test_results'].append(test_result)

        print("\n[3] Random question sampler (5 draws) ...")
        for i in range(5):
            try:
                question = vqa.generate_random_question()
                print(f"    {i+1}. {question.question}")
                print(f"       pair: {question.obj1} vs {question.obj2}")
                if question.direction:
                    print(f"       GT direction: {question.direction.value}")

                results['test_results'].append({
                    'type': 'random_question',
                    'question': question.question,
                    'obj1': question.obj1,
                    'obj2': question.obj2,
                    'expected_direction': question.direction.value if question.direction else None
                })

            except Exception as e:
                print(f"    Random draw failed: {e}")

        print("\n[4] Multiple-choice lexicon ...")
        options = vqa.get_multiple_choice_options()
        print(f"  Options: {options}")
        results['multiple_choice_options'] = options

        output_dir = "/home/peiqiduan/OpenReal2Sim/benchmark/output/video_00210"
        os.makedirs(output_dir, exist_ok=True)

        results_file = f"{output_dir}/simple_vqa_test_results.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"\n[5] JSON results: {results_file}")

        questions_file = f"{output_dir}/simple_vqa_questions.txt"
        with open(questions_file, 'w', encoding='utf-8') as f:
            f.write("Position VQA question log\n")
            f.write("=" * 60 + "\n\n")

            for i, result in enumerate(results['test_results'], 1):
                if 'question' in result:
                    f.write(f"Q{i}: {result['question']}\n")
                    f.write(f"Answer: {result['answer_text']}\n")
                    f.write(f"Direction: {result['answer_direction']}\n")
                    f.write(f"Confidence: {result['confidence']:.3f}\n")
                    f.write("-" * 60 + "\n\n")

        print(f"Text log: {questions_file}")

        results['summary'] = {
            'total_tests': len([r for r in results['test_results'] if 'error' not in r]),
            'successful_tests': len([r for r in results['test_results'] if 'error' not in r]),
            'available_objects': len(vqa.available_objects),
            'test_passed': True
        }

        print("\n" + "=" * 60)
        print("Summary")
        print("=" * 60)
        print(f"Finished samples: {results['summary']['successful_tests']}")
        print(f"Tracked bodies: {results['summary']['available_objects']}")
        print(f"MC options: {len(options)}")
        print("\nSimplePositionVQA mock run completed.")

        return 0

    except Exception as e:
        print(f"\nFatal error: {e}")
        import traceback
        traceback.print_exc()

        results['summary'] = {
            'test_passed': False,
            'error': str(e)
        }

        try:
            results_file = f"{output_dir}/simple_vqa_test_results.json"
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

        return 1

if __name__ == "__main__":
    exit(main())
