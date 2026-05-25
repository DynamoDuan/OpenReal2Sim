#!/usr/bin/env python3
"""
Run benchmark keys in Docker and produce a truthful summary.

This wrapper records both:
1) process return code from docker/run_benchmark.py
2) semantic success from log content (TASK COMPLETE + no fatal markers)
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import time
from pathlib import Path
from shutil import which


DEFAULT_KEYS = [
    "scene_00129",
    "scene_00134",
    "scene_00150",
    "scene_00166",
    "scene_00201",
    "scene_00204",
    "scene_00219",
    "scene_00222",
    "scene_00226",
    "scene_00228",
]

FAIL_MARKERS = [
    "Traceback",
    "[ERROR]",
    "FATAL ERROR",
    "USD file not found",
    "no suitable CUDA GPU",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("run_benchmark_batch")
    parser.add_argument("--workspace", type=Path, default=Path("/data/openreal2sim/junsoo/VLM"))
    parser.add_argument("--tasks-dir", type=Path, default=Path("/data/openreal2sim/junsoo/OpenReal2Sim/tasks"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("/data/openreal2sim/junsoo/OpenReal2Sim/outputs"))
    parser.add_argument("--keys", nargs="*", default=DEFAULT_KEYS)
    parser.add_argument("--gpu", type=int, default=7)
    parser.add_argument("--timeout-s", type=int, default=1200)
    parser.add_argument("--vlm-url", type=str, default="http://localhost:5000")
    parser.add_argument("--output-tag", type=str, required=True)
    parser.add_argument(
        "--skip-missing-scenes",
        action="store_true",
        help="Skip keys that do not have outputs/<key>/simulation/scene.json instead of failing preflight.",
    )
    return parser.parse_args()


ALWAYS_FATAL = [
    "FATAL ERROR",
    "USD file not found",
    "no suitable CUDA GPU",
    "unrecognized arguments:",
]
CONDITIONALLY_FATAL = [
    "Traceback",
    "[ERROR]",
]


def semantic_status(log_text: str, run_output_dir: Path, key: str) -> tuple[bool, str]:
    # Always-fatal markers (argparse failure, missing USD, etc.) can never produce
    # a valid run.
    for marker in ALWAYS_FATAL:
        if marker in log_text:
            return False, f"marker:{marker}"

    if "TASK COMPLETE" in log_text:
        return True, "ok"

    # Artifact-based fallback: the run finished and wrote all three verdict files,
    # even if it logged ``[ERROR] Motion planning ...`` along the way (which is a
    # legitimate per-scene benchmark failure, not a framework error). This must
    # be checked BEFORE the CONDITIONALLY_FATAL markers below.
    result_json = run_output_dir / f"{key}_results.json"
    episode_verdict = run_output_dir / "episode_verdict.json"
    pddl_verdict = run_output_dir / "pddl_direction_verdict.json"
    pddl_rot = run_output_dir / "pddl_rotation_verdict.json"
    if result_json.exists() and episode_verdict.exists() and (pddl_verdict.exists() or pddl_rot.exists()):
        return True, "artifact_complete"

    for marker in CONDITIONALLY_FATAL:
        if marker in log_text:
            return False, f"marker:{marker}"
    return False, "missing_task_complete"


def _scene_json_path(outputs_dir: Path, key: str) -> Path:
    return outputs_dir / key / "simulation" / "scene.json"


def _has_reference_trajectory(tasks_dir: Path, key: str) -> bool:
    """True iff <tasks_dir>/<key>/task.json has a non-empty reference_trajectory.

    Peiqi's ``load_task_json_sim_parameters`` raises FATAL ERROR when the field is
    null or empty.  Catching it here avoids spinning up Docker + Isaac Sim
    (~10 min per scene) only to abort during bootstrap.
    """
    import json as _json
    tj = tasks_dir / key / "task.json"
    if not tj.exists():
        return False
    try:
        d = _json.loads(tj.read_text())
    except Exception:
        return False
    rt = d.get("reference_trajectory")
    return isinstance(rt, list) and len(rt) > 0


def _check_runtime_requirements(args: argparse.Namespace) -> list[str]:
    errors: list[str] = []
    if not args.workspace.exists():
        errors.append(f"workspace missing: {args.workspace}")
    if not args.tasks_dir.exists():
        errors.append(f"tasks-dir missing: {args.tasks_dir}")
    if not args.outputs_dir.exists():
        errors.append(f"outputs-dir missing: {args.outputs_dir}")
    runner = args.workspace / "benchmark" / "run_benchmark.py"
    if not runner.exists():
        errors.append(f"runner missing: {runner}")
    if which("docker") is None:
        errors.append("docker binary not found in PATH")
    return errors


def run_one(args: argparse.Namespace, key: str, logs_dir: Path) -> tuple[int, float, bool, str]:
    log_path = logs_dir / f"{key}.log"
    import os as _os
    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        f"device={args.gpu}",
        "--network",
        "host",
        "--ipc",
        "host",
        # Run as the current user so output files are writable by the host.
        "--user",
        f"{_os.getuid()}:{_os.getgid()}",
        # HOME=/ for unknown UID → Warp/Isaac fail to mkdir /.cache. Point at /tmp.
        "-e", "HOME=/tmp",
        "-e", "WARP_CACHE_PATH=/tmp/.cache/warp",
        "-e", "XDG_CACHE_HOME=/tmp/.cache",
        # Unbuffered Python so we actually see *where* a run silently exits.
        "-e", "PYTHONUNBUFFERED=1",
        # Let sim_bootstrap.load_task_config fall back to /app/tasks/<key>/task.json
        # (default OK_TASK_ONLY=1 only looks in /app/ok_task which we don't mount).
        "-e", "OK_TASK_ONLY=0",
        "-e",
        "OMNI_KIT_ACCEPT_EULA=YES",
        "-e",
        "NVIDIA_DRIVER_CAPABILITIES=all",
        "-e",
        "VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json",
        "-e",
        "__GLX_VENDOR_LIBRARY_NAME=nvidia",
        "-v",
        "/usr/share/vulkan/icd.d:/usr/share/vulkan/icd.d:ro",
        "-v",
        "/usr/share/glvnd/egl_vendor.d:/usr/share/glvnd/egl_vendor.d:ro",
        "-v",
        "/dev/dri:/dev/dri",
        "-v",
        f"{args.workspace}:/app",
        "-v",
        f"{args.tasks_dir}:/app/tasks",
        "-v",
        f"{args.outputs_dir}:/app/outputs",
        "-w",
        "/app",
        "isaaclab:dev",
        "bash",
        "-lc",
        (
            "python benchmark/run_benchmark.py "
            f"--key {shlex.quote(key)} "
            f"--vlm-url {shlex.quote(args.vlm_url)} "
            f"--device cuda:0 "
            f"--output-tag {shlex.quote(args.output_tag)}"
        ),
    ]

    start = time.time()
    with open(log_path, "w", encoding="utf-8") as log_file:
        proc = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT, timeout=args.timeout_s, check=False)
    elapsed = time.time() - start

    txt = log_path.read_text(errors="ignore")
    run_name = f"{key}_{args.output_tag}" if (args.output_tag or "").strip() else key
    run_output_dir = args.workspace / "benchmark" / "output" / run_name
    ok, reason = semantic_status(txt, run_output_dir=run_output_dir, key=key)
    return proc.returncode, elapsed, ok, reason


def main() -> int:
    args = parse_args()
    hard_errors = _check_runtime_requirements(args)
    if hard_errors:
        print("PRECHECK_FAIL")
        for item in hard_errors:
            print(f"  - {item}")
        return 2

    logs_dir = args.workspace / "benchmark" / "output" / args.output_tag / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    summary_path = logs_dir / "run_summary.tsv"

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("key\texit_code\telapsed_s\tsemantic_ok\treason\n")

    any_fail = False
    for key in args.keys:
        print(f"=== {key} ===", flush=True)
        scene_json = _scene_json_path(args.outputs_dir, key)
        if not scene_json.exists():
            reason = f"missing_scene_json:{scene_json}"
            with open(summary_path, "a", encoding="utf-8") as f:
                f.write(f"{key}\t2\t0.0\t0\t{reason}\n")
            print(f"{key}: exit=2, semantic_ok=False, reason={reason}", flush=True)
            print("RUN_FAIL", flush=True)
            any_fail = True
            if not args.skip_missing_scenes:
                print("Hint: pass --skip-missing-scenes to continue remaining keys.", flush=True)
                return 2
            continue

        # Cheap preflight: Peiqi's load_task_json_sim_parameters raises FATAL
        # ERROR on null/empty reference_trajectory. Skip those keys here so we
        # don't waste ~10 min of Docker+Isaac warmup per scene only to crash.
        if not _has_reference_trajectory(args.tasks_dir, key):
            reason = "skip_null_reference_trajectory"
            with open(summary_path, "a", encoding="utf-8") as f:
                f.write(f"{key}\t3\t0.0\t0\t{reason}\n")
            print(f"{key}: exit=3, semantic_ok=False, reason={reason}", flush=True)
            print("RUN_FAIL", flush=True)
            any_fail = True
            continue
        try:
            exit_code, elapsed, semantic_ok, reason = run_one(args, key, logs_dir)
        except subprocess.TimeoutExpired:
            exit_code, elapsed, semantic_ok, reason = 124, float(args.timeout_s), False, "timeout"
        if (exit_code != 0) or (not semantic_ok):
            any_fail = True
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(f"{key}\t{exit_code}\t{elapsed:.1f}\t{int(semantic_ok)}\t{reason}\n")
        print(f"{key}: exit={exit_code}, semantic_ok={semantic_ok}, reason={reason}", flush=True)
        print("RUN_OK" if (exit_code == 0 and semantic_ok) else "RUN_FAIL", flush=True)

    print(f"Wrote summary: {summary_path}")
    print("BATCH_DONE")
    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
