#!/usr/bin/env python3
"""
Focused SimplePositionVQA smoke tests (mock scene; no Isaac Sim launch required).
"""

import torch
import numpy as np
from benchmark.pipeline.questions import SimplePositionVQA, Direction


class MockScene:
    """Minimal scene shim."""

    def __init__(self):
        self.camera = MockCamera()
        self.robot = MockRobot()
        self.objects = {
            "object_1": MockObject(position=[0.5, 0.2, 0.3]),
            "object_2": MockObject(position=[0.3, -0.1, 0.4]),
            "cup": MockObject(position=[0.4, 0.0, 0.35]),
            "bottle": MockObject(position=[0.6, 0.1, 0.25]),
        }

    def keys(self):
        yield from ("camera", "robot")
        yield from self.objects.keys()

    def __getitem__(self, name):
        v = self.get(name)
        if v is None:
            raise KeyError(name)
        return v

    def get(self, name):
        if name == "camera":
            return self.camera
        if name == "robot":
            return self.robot
        return self.objects.get(name)


class MockCamera:
    def __init__(self):
        self.data = MockCameraData()


class MockCameraData:
    def __init__(self):
        self.pos_w = torch.tensor([[0.0, 0.0, 1.0]])
        self.quat_w_ros = torch.tensor([[0.707, 0.0, 0.0, 0.707]])


class MockRobot:
    def __init__(self):
        self.data = MockRobotData()


class MockRobotData:
    def __init__(self):
        self.ee_pos_w = torch.tensor([[0.45, 0.05, 0.32]])


class MockObject:
    def __init__(self, position):
        self.data = MockObjectData(position)


class MockObjectData:
    def __init__(self, position):
        self.pos_w = torch.tensor([position])


def test_basic_functionality():
    print("=" * 60)
    print("[1] Smoke checks")
    print("=" * 60)

    scene = MockScene()

    try:
        vqa = SimplePositionVQA(scene, camera_name="camera")
        print("OK — VQA constructed")
        print(f"  Bodies: {vqa.available_objects}")
    except Exception as e:
        print(f"FAIL — construct VQA: {e}")
        return False

    return True


def test_position_questions():
    print("\n" + "=" * 60)
    print("[2] Relative prompts")
    print("=" * 60)

    scene = MockScene()
    vqa = SimplePositionVQA(scene, camera_name="camera")

    pairs = [
        ("end_effector", "object_1"),
        ("cup", "bottle"),
        ("object_1", "object_2"),
    ]

    for obj1, obj2 in pairs:
        try:
            result = vqa.ask_question(f"Where is {obj1} relative to {obj2}?")
            print(f"\nQ: {result['question']}")
            print(f"A: {result['answer_text']}")
            print(f"dir={result['answer_direction']} conf={result['confidence']:.3f}")
            print(f"|v|={np.linalg.norm(result['vector']):.3f} m")
            print(f"vec=[{result['vector'][0]:.3f}, {result['vector'][1]:.3f}, {result['vector'][2]:.3f}]")
        except Exception as e:
            print(f"FAIL ({obj1} vs {obj2}): {e}")
            return False

    return True


def test_random_questions():
    print("\n" + "=" * 60)
    print("[3] Random draws")
    print("=" * 60)

    scene = MockScene()
    vqa = SimplePositionVQA(scene, camera_name="camera")

    print("\nFive random prompts:")
    for i in range(5):
        try:
            question = vqa.generate_random_question()
            print(f"{i+1}. {question.question}")
            print(f"   pair: {question.obj1} vs {question.obj2}")
            if question.direction:
                print(f"   GT: {question.direction.value}")
        except Exception as e:
            print(f"FAIL random: {e}")
            return False

    return True


def test_direction_calculation():
    print("\n" + "=" * 60)
    print("[4] Scripted axis checks")
    print("=" * 60)

    scene = MockScene()
    vqa = SimplePositionVQA(scene, camera_name="camera")

    cases = [
        ("left", [0.3, 0.2, 0.3], [0.5, 0.2, 0.3], "left"),
        ("right", [0.7, 0.2, 0.3], [0.5, 0.2, 0.3], "right"),
        ("above", [0.5, 0.4, 0.3], [0.5, 0.2, 0.3], "up"),
        ("below", [0.5, 0.0, 0.3], [0.5, 0.2, 0.3], "down"),
        ("forward", [0.5, 0.2, 0.5], [0.5, 0.2, 0.3], "front"),
        ("backward", [0.5, 0.2, 0.1], [0.5, 0.2, 0.3], "back"),
    ]

    print("\nScripted offsets:")
    passed = 0
    total = len(cases)

    for desc, pos1, pos2, expected_dir in cases:
        obj1 = MockObject(pos1)
        obj2 = MockObject(pos2)
        scene.objects["temp_obj1"] = obj1
        scene.objects["temp_obj2"] = obj2

        try:
            answer = vqa.answer("temp_obj1", "temp_obj2")
            predicted_dir = answer.direction.value
            ok = predicted_dir == expected_dir
            sym = "OK" if ok else "XX"
            print(f"{sym} {desc}: want={expected_dir} got={predicted_dir} conf={answer.confidence:.3f}")
            if ok:
                passed += 1
        except Exception as e:
            print(f"FAIL {desc}: {e}")

        del scene.objects["temp_obj1"]
        del scene.objects["temp_obj2"]

    print(f"\nAccuracy: {passed}/{total} ({100.0 * passed / total:.1f}%)")
    return passed >= total * 0.8


def test_question_scoring():
    print("\n" + "=" * 60)
    print("[5] Heuristic score smoke")
    print("=" * 60)

    scene = MockScene()
    vqa = SimplePositionVQA(scene, camera_name="camera")

    pairs = [
        ("end_effector", "object_1"),
        ("cup", "bottle"),
        ("object_1", "object_2"),
    ]

    print("\nPair scores (ad-hoc):")
    for obj1, obj2 in pairs:
        try:
            answer = vqa.answer(obj1, obj2)
            distance = torch.norm(answer.vector).item()
            if 0.1 < distance < 0.5:
                distance_score = 1.0
            else:
                distance_score = max(0.0, 1.0 - abs(distance - 0.3) / 0.3)
            confidence = answer.confidence
            if 0.3 < confidence < 0.7:
                confidence_score = 1.0
            else:
                confidence_score = max(0.0, 1.0 - abs(confidence - 0.5) / 0.5)
            special_score = 0.3 if "end_effector" in (obj1, obj2) else 0.0
            total_score = distance_score * 0.4 + confidence_score * 0.4 + special_score * 0.2

            print(f"{obj1} vs {obj2}:")
            print(f"  distance={distance:.3f} m (term={distance_score:.3f})")
            print(f"  confidence={confidence:.3f} (term={confidence_score:.3f})")
            print(f"  ee_bonus={special_score:.3f} total={total_score:.3f}")
        except Exception as e:
            print(f"FAIL score {obj1}/{obj2}: {e}")

    return True


def test_multiple_choice():
    print("\n" + "=" * 60)
    print("[6] MC options")
    print("=" * 60)

    scene = MockScene()
    vqa = SimplePositionVQA(scene, camera_name="camera")

    options = vqa.get_multiple_choice_options()
    print(f"Options: {options}")

    result = vqa.ask_question("Where is the cup relative to the bottle?")
    print(f"\nQ: {result['question']}")
    print(f"GT label: {result['answer_direction']}")

    correct_option = None
    for i, option in enumerate(options, 1):
        if (
            result["answer_direction"].lower() in option.lower()
            or option.lower() in result["answer_direction"].lower()
        ):
            correct_option = i
            break

    if correct_option:
        print(f"MC index: {correct_option}. {options[correct_option - 1]}")
    else:
        print(f"No MC match for label={result['answer_direction']}")

    return True


def main():
    print("=" * 60)
    print("Quick SimplePositionVQA self-test")
    print("=" * 60)

    tests = [
        ("basic", test_basic_functionality),
        ("relative_prompts", test_position_questions),
        ("random", test_random_questions),
        ("axes", test_direction_calculation),
        ("scoring", test_question_scoring),
        ("mc", test_multiple_choice),
    ]

    results = {}
    for name, fn in tests:
        try:
            results[name] = fn()
        except Exception as e:
            print(f"\nFAIL block {name}: {e}")
            import traceback

            traceback.print_exc()
            results[name] = False

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)

    passed = sum(1 for v in results.values() if v)
    total = len(results)

    for name, ok in results.items():
        sym = "OK" if ok else "XX"
        print(f"{sym} {name}: {'pass' if ok else 'fail'}")

    print(f"\nPassed {passed}/{total}")

    if all(results.values()):
        print("\nAll quick checks passed.")
        return 0
    print("\nSome checks failed.")
    return 1


if __name__ == "__main__":
    exit(main())
