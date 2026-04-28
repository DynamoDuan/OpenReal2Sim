#!/usr/bin/env python3
"""
Simple Position VQA — usage sketches (pseudo-code; requires a live Isaac Lab scene).

See pipeline/questions/README.md for the authoritative API.
"""

from benchmark.pipeline.questions import SimplePositionVQA, Direction


def example_answer_pair(scene):
    """Answer one relative pose query."""
    vqa = SimplePositionVQA(scene, camera_name="camera")
    ans = vqa.answer("mouse", "keyboard")
    print(f"direction={ans.direction.value} confidence={ans.confidence:.2f}")


def example_random(scene):
    """Sample and answer one random prompt."""
    vqa = SimplePositionVQA(scene, camera_name="camera")
    q = vqa.generate_random_question()
    print(q.question)


def example_loop(scene):
    """Illustrative loop — inject QA every N sim steps."""
    vqa = SimplePositionVQA(scene, camera_name="camera")
    for step in range(100):
        _ = step  # placeholder for env.step(...)
        if step % 10 == 0:
            out = vqa.ask_question()
            print(out["answer_text"], out["confidence"])


def api_cheat_sheet():
    print(
        """
Classes:
  SimplePositionVQA — main helper
  Direction — UP/DOWN/LEFT/RIGHT/FRONT/BACK
  PositionQuestion / PositionAnswer — structured IO

Methods:
  vqa.answer(obj1, obj2)
  vqa.generate_random_question()
  vqa.ask_question(question=None)
  vqa.validate_answer(question, predicted_direction)
"""
    )


if __name__ == "__main__":
    api_cheat_sheet()
