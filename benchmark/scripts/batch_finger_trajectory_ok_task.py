#!/usr/bin/env python3
"""Batch finger_trajectory MCQ assets for every ok_task key."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path


def stable_seed(key: str, base: int = 42) -> int:
    h = int(hashlib.md5(key.encode()).hexdigest()[:8], 16)
    return base + h % 100_000

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from benchmark.pipeline.questions.finger_trajectory import (
    DEFAULT_WILOR_DIR,
    TRAJ_COLOR_NAMES,
    build_composite_image,
    build_shuffled_trajectory_mcq,
    extract_trajectory_from_video,
)

DEFAULT_DATAS_ROOT = Path("/data/openreal2sim/junsoo/datas/outputs")
DEFAULT_OK_TASK_DIR = REPO_ROOT / "ok_task"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "benchmark" / "output" / "finger_trajectory_ok_task"


def scene_pkl_path(datas_root: Path, key: str) -> Path:
    return datas_root / key / "scene" / "scene.pkl"


def export_pkl_to_mp4(pkl_path: Path, mp4_path: Path, fps: float = 10.0) -> bool:
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    images = data.get("images")
    if images is None or len(images) < 3:
        return False
    h, w = int(images.shape[1]), int(images.shape[2])
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        return False
    for fr in images:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    writer.release()
    return mp4_path.is_file() and mp4_path.stat().st_size > 0


def generate_one(key, *, datas_root, output_root, conda_env, wilor_dir, num_frames, seed, skip_existing):
    out_dir = output_root / key
    done_json = out_dir / "question.json"
    if skip_existing and done_json.is_file():
        return {"key": key, "status": "skipped"}
    pkl = scene_pkl_path(datas_root, key)
    if not pkl.is_file():
        return {"key": key, "status": "no_pkl", "path": str(pkl)}
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "source.mp4"
    if not export_pkl_to_mp4(pkl, mp4_path):
        return {"key": key, "status": "pkl_export_failed"}
    rng = np.random.default_rng(seed)
    t0 = time.time()
    result = extract_trajectory_from_video(str(mp4_path), conda_env=conda_env, wilor_dir=wilor_dir, num_frames=num_frames, work_dir=str(out_dir / "_wilor_tmp"))
    elapsed = time.time() - t0
    if result is None:
        return {"key": key, "status": "extract_failed", "elapsed_sec": elapsed}
    if not result.get("hand_detected", False):
        return {"key": key, "status": "no_hand", "elapsed_sec": elapsed}
    raw_traj = result.get("trajectory", [])
    if len(raw_traj) < 3:
        return {"key": key, "status": "short_trajectory", "n_points": len(raw_traj), "elapsed_sec": elapsed}
    gt_traj = np.array(raw_traj, dtype=np.float64)
    img_size_wh = tuple(result.get("img_size", [640, 480]))
    first_frame_path = result.get("_first_frame_bgr_path", "")
    first_frame_bgr = cv2.imread(first_frame_path) if os.path.isfile(first_frame_path) else None
    if first_frame_bgr is None:
        return {"key": key, "status": "no_first_frame", "elapsed_sec": elapsed}
    annotated_bgr, gt_color, _ = build_shuffled_trajectory_mcq(
        first_frame_bgr, gt_traj, img_size_wh, rng,
    )
    composite_rgb = build_composite_image(annotated_bgr, str(mp4_path), result.get("frame_indices", []), n_context=6)
    cv2.imwrite(str(out_dir / "finger_trajectory_annotated.png"), annotated_bgr)
    cv2.imwrite(str(out_dir / "finger_trajectory_composite.png"), cv2.cvtColor(composite_rgb, cv2.COLOR_RGB2BGR))
    with open(out_dir / "trajectory.json", "w") as f:
        json.dump({"hand_detected": True, "trajectory": raw_traj, "frame_indices": result.get("frame_indices", []), "img_size": list(img_size_wh)}, f, indent=2)
    entry = {
        "task_key": key,
        "question_type": "finger_trajectory",
        "question": "Which colored trajectory correctly traces the thumb-index midpoint?",
        "colors": list(TRAJ_COLOR_NAMES),
        "ground_truth_color": gt_color,
        "trajectory_length": len(raw_traj),
        "img_size": list(img_size_wh),
        "video_path": str(mp4_path),
        "scene_pkl": str(pkl),
        "elapsed_sec": elapsed,
    }
    with open(done_json, "w") as f:
        json.dump(entry, f, indent=2)
    return {"key": key, "status": "ok", "gt_color": gt_color, "elapsed_sec": elapsed}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ok-task-dir", type=Path, default=DEFAULT_OK_TASK_DIR)
    p.add_argument("--datas-root", type=Path, default=DEFAULT_DATAS_ROOT)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--conda-env", default="wilor")
    p.add_argument("--wilor-dir", default=DEFAULT_WILOR_DIR)
    p.add_argument("--num-frames", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-existing", action="store_true", default=True)
    p.add_argument("--no-skip-existing", action="store_false", dest="skip_existing")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--max-keys", type=int, default=0)
    p.add_argument("--keys", nargs="*")
    args = p.parse_args()
    keys = args.keys or sorted(x.name for x in args.ok_task_dir.iterdir() if x.is_dir())
    if args.max_keys > 0:
        keys = keys[args.start : args.start + args.max_keys]
    else:
        keys = keys[args.start :]
    args.output_root.mkdir(parents=True, exist_ok=True)
    status_path = args.output_root / "batch_status.jsonl"
    counts = {}
    t0 = time.time()
    for i, key in enumerate(keys):
        print(f"[{i+1}/{len(keys)}] {key}", flush=True)
        rec = generate_one(key, datas_root=args.datas_root, output_root=args.output_root, conda_env=args.conda_env, wilor_dir=args.wilor_dir, num_frames=args.num_frames, seed=stable_seed(key, args.seed), skip_existing=args.skip_existing)
        counts[rec["status"]] = counts.get(rec["status"], 0) + 1
        with open(status_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  {rec}", flush=True)
    summary = {"total": len(keys), "counts": counts, "elapsed_sec": time.time() - t0}
    with open(args.output_root / "batch_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
