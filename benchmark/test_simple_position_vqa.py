#!/usr/bin/env python3
"""Sanity checks for SimplePositionVQA (import surface + enums)."""

import sys
from pathlib import Path

bench_root = Path(__file__).resolve().parent
sys.path.insert(0, str(bench_root))

from pipeline.questions.simple_position_vqa import (
    SimplePositionVQA,
    Direction,
    PositionQuestion,
    PositionAnswer,
)


def test_import():
    print("[1] Import")
    print("OK — symbols loaded:", Direction.__members__.keys())


def test_api_surface():
    print("\n[2] API surface")
    methods = ("answer", "generate_random_question", "ask_question", "validate_answer")
    vqa_cls = SimplePositionVQA
    for m in methods:
        assert hasattr(vqa_cls, m), f"missing {m}"
        print(f"  OK — {m}")


def test_no_pddl_import():
    print("\n[3] Dependency smoke")
    import inspect

    src = inspect.getsourcefile(SimplePositionVQA)
    text = Path(src).read_text(encoding="utf-8")
    assert "import pddl" not in text.lower()
    print("OK — no direct `import pddl` in module source")


def test_direction_enum():
    print("\n[4] Directions")
    vals = [d.value for d in Direction]
    print("  enums:", vals)
    assert len(vals) == 6


def main():
    print("SimplePositionVQA structural checks")
    ok = True
    for fn in (test_import, test_api_surface, test_no_pddl_import, test_direction_enum):
        try:
            fn()
        except Exception as e:
            print(f"FAIL — {fn.__name__}: {e}")
            ok = False
    print("\nSummary:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
