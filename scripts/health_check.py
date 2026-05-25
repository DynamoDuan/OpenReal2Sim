#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("health_check")
    parser.add_argument("--workspace", type=Path, default=Path("/data/openreal2sim/junsoo/VLM"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("/data/openreal2sim/junsoo/OpenReal2Sim/outputs"))
    parser.add_argument("--output-tag", type=str, default="", help="Optional benchmark output tag to inspect summary logs.")
    parser.add_argument("--keys", nargs="*", default=[], help="Optional keys to validate scene.json existence.")
    return parser.parse_args()


def _check_path(path: Path, name: str, failures: list[str]) -> None:
    if not path.exists():
        failures.append(f"{name} missing: {path}")
    else:
        print(f"[OK] {name}: {path}")


def _check_cmd(cmd: str, failures: list[str]) -> None:
    if shutil.which(cmd) is None:
        failures.append(f"{cmd} not found in PATH")
    else:
        print(f"[OK] command: {cmd}")


def _check_tmux(failures: list[str]) -> None:
    if shutil.which("tmux") is None:
        failures.append("tmux not found in PATH")
        return
    proc = subprocess.run(["tmux", "ls"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        failures.append("tmux has no active sessions")
        return
    sessions = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    print(f"[OK] tmux sessions: {len(sessions)}")


def _check_keys(outputs_dir: Path, keys: list[str], failures: list[str]) -> None:
    for key in keys:
        scene = outputs_dir / key / "simulation" / "scene.json"
        if scene.exists():
            print(f"[OK] key={key}: scene.json present")
        else:
            failures.append(f"key={key}: missing {scene}")


def _check_summary(workspace: Path, output_tag: str, failures: list[str]) -> None:
    if not output_tag:
        return
    summary = workspace / "benchmark" / "output" / output_tag / "logs" / "run_summary.tsv"
    if not summary.exists():
        failures.append(f"summary missing for output tag '{output_tag}': {summary}")
        return

    total = 0
    combined_fail = 0
    with open(summary, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            total += 1
            exit_code = (row.get("exit_code") or "").strip()
            semantic_ok = (row.get("semantic_ok") or "0").strip()
            if exit_code != "0" or semantic_ok != "1":
                combined_fail += 1
    print(f"[OK] summary rows: {total}, combined failures: {combined_fail}")
    if combined_fail > 0:
        failures.append(f"summary contains failures for output tag '{output_tag}'")


def main() -> int:
    args = parse_args()
    failures: list[str] = []

    _check_path(args.workspace, "workspace", failures)
    _check_path(args.workspace / "benchmark" / "run_benchmark.py", "benchmark runner", failures)
    _check_path(args.outputs_dir, "outputs dir", failures)
    _check_cmd("python3", failures)
    _check_cmd("docker", failures)
    _check_tmux(failures)
    _check_keys(args.outputs_dir, args.keys, failures)
    _check_summary(args.workspace, args.output_tag, failures)

    if failures:
        print("HEALTH_FAIL")
        for failure in failures:
            print(f" - {failure}")
        return 1

    print("HEALTH_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
