#!/usr/bin/env python3
"""Inject `reference_trajectory[0].grasp_pose` (and `pregrasp_pose`) into
existing task.json files from the best available grasp candidate.

Why this exists
---------------
`benchmark/grasp_question.py` (Q1 — the grasp multiple-choice question) reads
the ground-truth grasp from `reference_trajectory[0].grasp_pose` and raises
`ValueError("reference_trajectory missing in task.json")` when it's empty.

Task configs synthesized by `synthesize_task_json.py` only contain a single
default `robot_pose` row — no grasp data. That makes Q1 crash on every
synthetic task, even though the grasp data already exists on disk in
`outputs/<key>/grasps/<oid>_<name>_grasp.npz`.

This script reads that npz, picks the best grasp (preferring human-curated
score=10.0 grasps from `gripper_pose_editor.py`, otherwise GraspNet's
highest-scored candidate), and writes the pose into the task.json. The
result: Q1 runs on synthetic tasks identically to real-demo tasks, with the
caveat that "ground truth" is now the highest-scored grasp rather than a
recorded human grasp.

Usage
-----
    python3 scripts/inject_grasp_pose.py --keys-file keys.txt
    python3 scripts/inject_grasp_pose.py --keys-file keys.txt --dry-run
    python3 scripts/inject_grasp_pose.py --keys-file keys.txt --force  # overwrite

The script is idempotent: re-running on already-injected tasks is a no-op
unless --force is passed.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

OR2S_ROOT = Path(os.environ.get(
    "OR2S_ROOT", "/data/openreal2sim/junsoo/OpenReal2Sim"
))
OUTPUTS = OR2S_ROOT / "outputs"
TASKS = OR2S_ROOT / "tasks"

HUMAN_SCORE_SENTINEL = 10.0
PREGRASP_OFFSET_M = 0.05


def rotmat_to_quat_wxyz(R: np.ndarray) -> list[float]:
    """Shepperd's method — robust 3x3 rotation matrix → unit quaternion."""
    R = np.asarray(R, dtype=np.float64)
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return [float(w), float(x), float(y), float(z)]


def best_grasp_from_npz(npz_path: Path):
    """Return (grasp_pose, pregrasp_pose, score) for the best candidate, or None."""
    d = np.load(str(npz_path))
    grasps = d["grasps"]
    scores = d["scores"]
    if len(scores) == 0:
        return None
    # Prefer human-curated grasps (score == 10.0 sentinel from gripper_pose_editor).
    human_mask = np.isclose(scores, HUMAN_SCORE_SENTINEL)
    idx = int(np.argmax(human_mask)) if human_mask.any() else int(np.argmax(scores))

    T = grasps[idx]
    pos = T[:3, 3].astype(np.float64)
    R = T[:3, :3].astype(np.float64)
    quat = rotmat_to_quat_wxyz(R)

    # grasp_pose schema is [x, y, z, qw, qx, qy, qz]
    grasp_pose = [float(pos[0]), float(pos[1]), float(pos[2]), *quat]
    # pregrasp_pose = grasp_pose offset 5 cm backwards along approach axis (R col 2)
    approach = R[:, 2]
    pre = pos - PREGRASP_OFFSET_M * approach
    pregrasp_pose = [float(pre[0]), float(pre[1]), float(pre[2]), *quat]
    return grasp_pose, pregrasp_pose, float(scores[idx])


def grasp_npz_for_manip_object(sid: str, manipulated_oid: str, objects_cfg: list) -> Path | None:
    grasp_dir = OUTPUTS / sid / "grasps"
    if not grasp_dir.is_dir():
        return None
    obj_name = next(
        (o.get("object_name") for o in objects_cfg
         if str(o.get("object_id")) == str(manipulated_oid)),
        None,
    )
    if obj_name is not None:
        exact = grasp_dir / f"{manipulated_oid}_{obj_name}_grasp.npz"
        if exact.is_file():
            return exact
    matches = sorted(grasp_dir.glob(f"{manipulated_oid}_*_grasp.npz"))
    return matches[0] if matches else None


def inject_for_key(sid: str, *, dry_run: bool, force: bool) -> str:
    """Returns a status code for the row table at the end."""
    tj = TASKS / sid / "task.json"
    if not tj.is_file():
        return "no_task_json"

    cfg = json.loads(tj.read_text())
    rt = cfg.get("reference_trajectory") or []
    if not rt:
        return "no_reference_trajectory"
    first = rt[0]
    if first.get("grasp_pose") and not force:
        return "already_has_grasp_pose"

    npz = grasp_npz_for_manip_object(
        sid, cfg.get("manipulated_oid"), cfg.get("objects", [])
    )
    if npz is None:
        return "no_grasp_npz"

    try:
        grasp_pose, pregrasp_pose, score = best_grasp_from_npz(npz)
    except Exception as e:
        return f"npz_err:{e}"

    first["grasp_pose"] = grasp_pose
    first["pregrasp_pose"] = pregrasp_pose
    cfg.setdefault("_synthesized", {})["grasp_pose_injected"] = {
        "from": str(npz),
        "score": score,
    }
    if not dry_run:
        tj.write_text(json.dumps(cfg, indent=2))
    return "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keys-file", type=Path, required=True,
                    help="One scene/video key per line")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="Overwrite an existing grasp_pose")
    args = ap.parse_args()

    keys = [l.strip() for l in args.keys_file.read_text().splitlines()
            if l.strip() and not l.lstrip().startswith("#")]

    counts: dict[str, int] = {}
    examples: dict[str, list[str]] = {}
    for sid in keys:
        status = inject_for_key(sid, dry_run=args.dry_run, force=args.force)
        counts[status] = counts.get(status, 0) + 1
        examples.setdefault(status, []).append(sid)

    print(f"checked {len(keys)} keys")
    print()
    print(f"{'status':<30} {'count':>6}")
    print("-" * 38)
    for status in sorted(counts, key=lambda s: -counts[s]):
        print(f"{status:<30} {counts[status]:>6}")
        for sid in examples[status][:3]:
            print(f"  e.g. {sid}")
    if args.dry_run:
        print("\n(dry run — no files written)")


if __name__ == "__main__":
    main()
