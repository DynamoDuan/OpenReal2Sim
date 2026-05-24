#!/usr/bin/env python3
"""Re-render finger_trajectory images (layout / no ABCD labels) without WiLoR."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from benchmark.pipeline.questions.finger_trajectory import (
    TRAJ_COLOR_NAMES,
    build_composite_image,
    build_shuffled_trajectory_mcq,
)

OUT_ROOT = REPO_ROOT / "benchmark" / "output" / "finger_trajectory_ok_task"


def stable_seed(key: str, base: int = 42) -> int:
    h = int(hashlib.md5(key.encode()).hexdigest()[:8], 16)
    return base + h % 100_000


def regenerate_key(key_dir: Path, seed: int) -> str:
    tpath = key_dir / "trajectory.json"
    mp4 = key_dir / "source.mp4"
    qpath = key_dir / "question.json"
    if not all(p.is_file() for p in (tpath, mp4)):
        return "missing_files"

    with open(tpath) as f:
        traj_data = json.load(f)
    raw = traj_data.get("trajectory", [])
    if len(raw) < 3:
        return "short_trajectory"

    gt_traj = np.array(raw, dtype=np.float64)
    wh = tuple(traj_data.get("img_size", [640, 480]))
    frame_indices = traj_data.get("frame_indices", [])

    wilor_ff = key_dir / "_wilor_tmp" / "first_frame.png"
    if wilor_ff.is_file():
        first_frame = cv2.imread(str(wilor_ff))
    else:
        cap = cv2.VideoCapture(str(mp4))
        ret, first_frame = cap.read()
        cap.release()
        if not ret:
            return "no_first_frame"

    rng = np.random.default_rng(seed)
    annotated, gt_color, _ = build_shuffled_trajectory_mcq(first_frame, gt_traj, wh, rng)
    composite = build_composite_image(annotated, str(mp4), frame_indices, n_context=6)
    cv2.imwrite(str(key_dir / "finger_trajectory_annotated.png"), annotated)
    cv2.imwrite(str(key_dir / "finger_trajectory_composite.png"), cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))

    entry = {
        "task_key": key_dir.name,
        "question_type": "finger_trajectory",
        "question": "Which colored trajectory correctly traces the thumb-index midpoint?",
        "colors": list(TRAJ_COLOR_NAMES),
        "ground_truth_color": gt_color,
        "trajectory_length": len(raw),
        "img_size": list(wh),
    }
    if qpath.is_file():
        old = json.loads(qpath.read_text())
        for k in ("video_path", "scene_pkl", "elapsed_sec"):
            if k in old:
                entry[k] = old[k]
    qpath.write_text(json.dumps(entry, indent=2))
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=OUT_ROOT)
    ap.add_argument("--keys", nargs="*")
    args = ap.parse_args()

    dirs = [args.root / k for k in args.keys] if args.keys else sorted(
        p for p in args.root.iterdir() if p.is_dir() and (p / "trajectory.json").is_file()
    )
    counts: dict[str, int] = {}
    for d in dirs:
        rec = regenerate_key(d, stable_seed(d.name))
        counts[rec] = counts.get(rec, 0) + 1
    print(json.dumps({"total": len(dirs), "counts": counts}, indent=2))


if __name__ == "__main__":
    main()
