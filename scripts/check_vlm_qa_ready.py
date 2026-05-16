#!/usr/bin/env python3
"""Check which scenes are ready for VLM QA benchmark generation.

This tells you, for every `outputs/<id>` directory, whether you can run
`benchmark/run_benchmark.py` against it without crashing — and what's
missing if you can't.

A scene is RUNNABLE when:
  1. Every object in `outputs/<id>/grasps/*_grasp.npz` has either:
       a) at least 50 auto-generated candidates with top score >= 0.5, OR
       b) a human-curated grasp (score == 10.0 from gripper_pose_editor)
  2. `tasks/<id>/task.json` exists, parses, and references object USDs that
     exist on disk
  3. `outputs/<id>/simulation/scene.json` exists
  4. `reference_trajectory[0]` has a `grasp_pose` (needed by Q1 — Q1 crashes
     without it; run `scripts/inject_grasp_pose.py` to fill from grasps/*.npz)

A scene is "real-demo" (a stricter tier) when it is runnable AND its
task.json has no `_synthesized` block — i.e. it has a recorded human
trajectory, not a synthesizer-generated minimal task.

Writes three lists in $OR2S_ROOT/.. (one per tier).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

OR2S_ROOT = Path(os.environ.get(
    "OR2S_ROOT", "/data/openreal2sim/junsoo/OpenReal2Sim"
))
OUTPUTS = OR2S_ROOT / "outputs"
TASKS = OR2S_ROOT / "tasks"

MIN_AUTO_N = 50
MIN_AUTO_TOP = 0.5
HUMAN_SCORE = 10.0


def to_local(p: str) -> str:
    """Map docker /app/... paths to host paths."""
    if not p:
        return p
    if p.startswith("/app/outputs/"):
        return p.replace("/app/outputs/", f"{OUTPUTS}/", 1)
    if p.startswith("/app/tasks/"):
        return p.replace("/app/tasks/", f"{TASKS}/", 1)
    return p


def grasps_ok(sid: str) -> tuple[bool, str]:
    """All objects' grasps clear the threshold (auto or human)."""
    npzs = sorted(glob.glob(str(OUTPUTS / sid / "grasps" / "*_grasp.npz")))
    if not npzs:
        return False, "no_grasp_npz"
    for p in npzs:
        try:
            s = np.load(p)["scores"]
        except Exception as e:
            return False, f"npz_load_err:{e}"
        if len(s) == 0:
            return False, f"empty:{os.path.basename(p)}"
        human = np.isclose(s, HUMAN_SCORE)
        auto = s[~human]
        auto_ok = len(auto) >= MIN_AUTO_N and float(auto.max()) >= MIN_AUTO_TOP
        if not (auto_ok or human.sum() >= 1):
            return False, f"weak:{os.path.basename(p)}"
    return True, "ok"


def task_inputs_ok(sid: str, *, require_real_demo: bool = False) -> tuple[bool, str]:
    """task.json + scene.json + every referenced USD exists on disk."""
    tp = TASKS / sid / "task.json"
    if not tp.is_file():
        return False, "no_task_json"
    try:
        cfg = json.loads(tp.read_text())
    except Exception as e:
        return False, f"task_json_parse:{e}"

    if require_real_demo and "_synthesized" in cfg:
        return False, "synthetic_task_json"

    if not (OUTPUTS / sid / "simulation" / "scene.json").is_file():
        return False, "no_scene_json"

    bg = cfg.get("background_usd_path") or \
         cfg.get("background_cfg", {}).get("background_usd_path", "")
    if bg and not Path(to_local(bg)).is_file():
        return False, f"missing_bg_usd"

    for obj in cfg.get("objects", []):
        usd = obj.get("usd_path", "")
        if usd and not Path(to_local(usd)).is_file():
            return False, f"missing_obj_usd"
    return True, "ok"


def has_grasp_pose_for_q1(sid: str) -> bool:
    """Q1 (grasp_question.py) needs reference_trajectory[0].grasp_pose."""
    tp = TASKS / sid / "task.json"
    if not tp.is_file():
        return False
    try:
        cfg = json.loads(tp.read_text())
    except Exception:
        return False
    rt = cfg.get("reference_trajectory") or []
    return bool(rt and rt[0].get("grasp_pose"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write-lists", action="store_true",
                    help="Write per-tier id lists next to OR2S_ROOT")
    ap.add_argument("--out-dir", type=Path, default=OR2S_ROOT.parent)
    args = ap.parse_args()

    ids = sorted(d for d in os.listdir(OUTPUTS)
                 if (d.startswith("scene_") or d.startswith("video_"))
                 and (OUTPUTS / d).is_dir())

    runnable: list[str] = []        # benchmark scripts will start
    q1_runnable: list[str] = []     # also has grasp_pose -> Q1 won't crash
    real_demo: list[str] = []       # also has no _synthesized block
    failures: dict[str, list[str]] = {}

    for sid in ids:
        ok_g, why_g = grasps_ok(sid)
        ok_t_loose, why_t_loose = task_inputs_ok(sid, require_real_demo=False)
        ok_t_strict, _ = task_inputs_ok(sid, require_real_demo=True)
        if ok_g and ok_t_loose:
            runnable.append(sid)
            if has_grasp_pose_for_q1(sid):
                q1_runnable.append(sid)
            if ok_g and ok_t_strict:
                real_demo.append(sid)
        else:
            reason = next(r for r in [why_g, why_t_loose] if r != "ok")
            failures.setdefault(reason.split(":", 1)[0], []).append(sid)

    print(f"total scene_/video_ dirs:            {len(ids)}")
    print(f"  RUNNABLE  (benchmark won't crash): {len(runnable)}")
    print(f"  Q1-RUNNABLE  (also has grasp_pose):{len(q1_runnable)}")
    print(f"  REAL-DEMO  (no _synthesized block):{len(real_demo)}")
    print()
    print(f"  needs grasp_pose injection:       {len(runnable) - len(q1_runnable)}")
    print(f"     -> run scripts/inject_grasp_pose.py")
    print()
    print("failure breakdown:")
    for reason in sorted(failures, key=lambda k: -len(failures[k])):
        print(f"  {reason:30s} {len(failures[reason]):>5}")

    if args.write_lists:
        outs = {
            "vlm_qa_runnable.txt": runnable,
            "vlm_qa_q1_runnable.txt": q1_runnable,
            "vlm_qa_real_demo.txt": real_demo,
        }
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for name, lst in outs.items():
            (args.out_dir / name).write_text("\n".join(lst) + "\n")
            print(f"  wrote {len(lst):>4} ids -> {args.out_dir / name}")


if __name__ == "__main__":
    sys.exit(main() or 0)
