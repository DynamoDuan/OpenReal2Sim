#!/usr/bin/env python3
"""Aggregate per-task benchmark outputs into accuracy summaries."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


QUESTION_LABELS = {
    "grasp_selection": "Q1_grasp",
    "spatial_relation": "Q2_spatial",
    "point_labeling": "Q3_point",
    "action_recognition": "Q4_action",
    "forward_dynamics": "Q5_forward_dyn",
    "temporal_ordering": "Q6_temporal",
    "task_completion": "Q7_completion",
}


def _is_correct(entry: Dict[str, Any]) -> Optional[bool]:
    qtype = entry.get("question_type")
    if qtype == "grasp_selection":
        return bool(entry.get("vlm_matches_gt"))
    if qtype == "spatial_relation":
        if "correct" in entry:
            return bool(entry["correct"])
        return None
    if qtype == "point_labeling":
        if "exact_match" in entry:
            return bool(entry["exact_match"])
        return None
    if qtype == "action_recognition":
        return bool(entry.get("vlm_matches_heuristic"))
    if qtype in ("forward_dynamics", "temporal_ordering", "task_completion"):
        if "vlm_matches_gt" in entry:
            return bool(entry["vlm_matches_gt"])
        if qtype == "task_completion" and "pred_letter" in entry:
            return entry.get("pred_letter") == entry.get("gt_letter")
        if qtype == "temporal_ordering" and "pred_option" in entry:
            return entry.get("pred_option") == entry.get("correct_option")
        return None
    return None


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _find_output_dir(output_root: Path, key: str, output_tag: str) -> Optional[Path]:
    name = f"{key}_{output_tag}" if output_tag else key
    candidate = output_root / name
    if candidate.is_dir():
        return candidate
    return None


@dataclass
class TaskSummary:
    key: str
    output_dir: str = ""
    run_exit_code: Optional[int] = None
    has_results_json: bool = False
    has_episode_verdict: bool = False
    has_pddl_verdict: bool = False
    placement_success: Optional[bool] = None
    pddl_success: Optional[bool] = None
    question_counts: Counter = field(default_factory=Counter)
    question_correct: Counter = field(default_factory=Counter)
    per_question: Dict[str, List[bool]] = field(default_factory=lambda: defaultdict(list))
    error_note: str = ""

    def accuracy_by_type(self) -> Dict[str, Optional[float]]:
        out: Dict[str, Optional[float]] = {}
        for qtype, label in QUESTION_LABELS.items():
            total = self.question_counts.get(qtype, 0)
            correct = self.question_correct.get(qtype, 0)
            out[label] = (correct / total) if total else None
        return out

    def overall_vlm_accuracy(self) -> Optional[float]:
        scored = []
        for vals in self.per_question.values():
            scored.extend(vals)
        if not scored:
            return None
        return sum(1 for v in scored if v) / len(scored)


def summarize_task(
    key: str,
    output_root: Path,
    output_tag: str,
    run_exit_code: Optional[int] = None,
) -> TaskSummary:
    summary = TaskSummary(key=key, run_exit_code=run_exit_code)
    out_dir = _find_output_dir(output_root, key, output_tag)
    if out_dir is None:
        summary.error_note = "output_dir_missing"
        return summary

    summary.output_dir = str(out_dir)
    results_path = out_dir / f"{key}_results.json"
    if results_path.exists():
        summary.has_results_json = True
        data = _load_json(results_path) or {}
        history = data.get("question_history") or []
        for entry in history:
            qtype = entry.get("question_type")
            if qtype not in QUESTION_LABELS:
                continue
            ok = _is_correct(entry)
            if ok is None:
                continue
            summary.question_counts[qtype] += 1
            summary.question_correct[qtype] += int(ok)
            summary.per_question[qtype].append(ok)

        exec_hist = data.get("execution_history") or []
        if exec_hist:
            summary.placement_success = bool(exec_hist[0].get("success"))

    if (out_dir / "episode_verdict.json").exists():
        summary.has_episode_verdict = True

    pddl_path = out_dir / "pddl_direction_verdict.json"
    if pddl_path.exists():
        summary.has_pddl_verdict = True
        pddl = _load_json(pddl_path) or {}
        if "pddl_success_for_instruction" in pddl:
            summary.pddl_success = bool(pddl["pddl_success_for_instruction"])

    if not summary.has_results_json and not summary.error_note:
        summary.error_note = "results_json_missing"
    return summary


def load_run_status(status_csv: Path) -> Dict[str, int]:
    if not status_csv.exists():
        return {}
    out: Dict[str, int] = {}
    with status_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            out[row["key"]] = int(row["exit_code"])
    return out


def load_run_timing(status_csv: Path) -> Dict[str, Any]:
    """Return timing stats from run_status.csv if duration_sec column exists."""
    if not status_csv.exists():
        return {}
    durations: List[int] = []
    with status_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("duration_sec"):
                try:
                    durations.append(int(float(row["duration_sec"])))
                except ValueError:
                    pass
    if not durations:
        return {}
    return {
        "tasks_timed": len(durations),
        "total_run_sec": sum(durations),
        "avg_task_sec": sum(durations) / len(durations),
        "min_task_sec": min(durations),
        "max_task_sec": max(durations),
    }


def collect_keys(ok_task_dir: Path, require_reference: bool = True) -> List[str]:
    keys: List[str] = []
    for child in sorted(ok_task_dir.iterdir()):
        if not child.is_dir():
            continue
        task_json = child / "task.json"
        if not task_json.exists():
            continue
        if require_reference:
            data = json.loads(task_json.read_text())
            ref = data.get("reference_trajectory") or []
            if not ref:
                continue
            r0 = ref[0]
            if not r0.get("grasp_pose") or not r0.get("pregrasp_pose"):
                continue
        keys.append(child.name)
    return keys


def aggregate(summaries: Iterable[TaskSummary]) -> Dict[str, Any]:
    summaries = list(summaries)
    q_counts: Counter = Counter()
    q_correct: Counter = Counter()
    run_ok = run_fail = partial = 0
    placement_ok = placement_total = 0
    pddl_ok = pddl_total = 0

    for s in summaries:
        if s.run_exit_code == 0 and s.has_results_json:
            run_ok += 1
        elif s.has_results_json:
            partial += 1
        else:
            run_fail += 1

        if s.placement_success is not None:
            placement_total += 1
            placement_ok += int(s.placement_success)
        if s.pddl_success is not None:
            pddl_total += 1
            pddl_ok += int(s.pddl_success)

        q_counts.update(s.question_counts)
        q_correct.update(s.question_correct)

    per_q: Dict[str, Any] = {}
    for qtype, label in QUESTION_LABELS.items():
        total = q_counts.get(qtype, 0)
        correct = q_correct.get(qtype, 0)
        per_q[label] = {
            "correct": correct,
            "total": total,
            "accuracy": (correct / total) if total else None,
        }

    all_scored = sum(q_counts.values())
    all_correct = sum(q_correct.values())

    return {
        "num_tasks": len(summaries),
        "run_success": run_ok,
        "run_partial_results": partial,
        "run_failed_no_results": run_fail,
        "placement_success_rate": (placement_ok / placement_total) if placement_total else None,
        "pddl_success_rate": (pddl_ok / pddl_total) if pddl_total else None,
        "overall_vlm_accuracy": (all_correct / all_scored) if all_scored else None,
        "overall_vlm_correct": all_correct,
        "overall_vlm_total": all_scored,
        "per_question": per_q,
    }


def write_outputs(
    summary_dir: Path,
    summaries: List[TaskSummary],
    batch_meta: Dict[str, Any],
) -> None:
    summary_dir.mkdir(parents=True, exist_ok=True)
    agg = aggregate(summaries)

    payload = {
        "batch": batch_meta,
        "aggregate": agg,
        "tasks": [],
    }

    per_task_csv = summary_dir / "per_task.csv"
    with per_task_csv.open("w", newline="") as f:
        fieldnames = [
            "key",
            "run_exit_code",
            "has_results_json",
            "placement_success",
            "pddl_success",
            "overall_vlm_accuracy",
            "error_note",
        ] + list(QUESTION_LABELS.values())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in summaries:
            acc = s.accuracy_by_type()
            row = {
                "key": s.key,
                "run_exit_code": s.run_exit_code,
                "has_results_json": s.has_results_json,
                "placement_success": s.placement_success,
                "pddl_success": s.pddl_success,
                "overall_vlm_accuracy": s.overall_vlm_accuracy(),
                "error_note": s.error_note,
            }
            row.update(acc)
            writer.writerow(row)

            payload["tasks"].append(
                {
                    "key": s.key,
                    "output_dir": s.output_dir,
                    "run_exit_code": s.run_exit_code,
                    "has_results_json": s.has_results_json,
                    "placement_success": s.placement_success,
                    "pddl_success": s.pddl_success,
                    "overall_vlm_accuracy": s.overall_vlm_accuracy(),
                    "question_counts": dict(s.question_counts),
                    "question_correct": dict(s.question_correct),
                    "accuracy_by_question": acc,
                    "error_note": s.error_note,
                }
            )

    (summary_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    lines = [
        "OpenReal2Sim Benchmark Batch Summary",
        "====================================",
        f"output_tag: {batch_meta.get('output_tag')}",
        f"tasks: {agg['num_tasks']}",
        f"run_success: {agg['run_success']}",
        f"run_partial_results: {agg['run_partial_results']}",
        f"run_failed_no_results: {agg['run_failed_no_results']}",
        f"placement_success_rate: {agg['placement_success_rate']}",
        f"pddl_success_rate: {agg['pddl_success_rate']}",
        f"overall_vlm_accuracy: {agg['overall_vlm_accuracy']} "
        f"({agg['overall_vlm_correct']}/{agg['overall_vlm_total']})",
    ]
    timing = batch_meta.get("timing") or {}
    if timing:
        lines.extend(
            [
                "",
                "Timing:",
                f"  tasks_timed: {timing.get('tasks_timed')}",
                f"  total_run_sec: {timing.get('total_run_sec')}",
                f"  avg_task_sec: {timing.get('avg_task_sec'):.1f}",
                f"  min_task_sec: {timing.get('min_task_sec')}",
                f"  max_task_sec: {timing.get('max_task_sec')}",
            ]
        )
    lines.extend(["", "Per-question accuracy:"])
    for label, stats in agg["per_question"].items():
        acc = stats["accuracy"]
        acc_str = f"{acc:.4f}" if acc is not None else "n/a"
        lines.append(f"  {label}: {acc_str} ({stats['correct']}/{stats['total']})")

    failed = [s for s in summaries if s.run_exit_code not in (0, None) or not s.has_results_json]
    if failed:
        lines.extend(["", f"Failed / incomplete tasks ({len(failed)}):"])
        for s in failed[:50]:
            lines.append(
                f"  {s.key}: exit={s.run_exit_code} results={s.has_results_json} note={s.error_note}"
            )
        if len(failed) > 50:
            lines.append(f"  ... +{len(failed) - 50} more")

    report = "\n".join(lines) + "\n"
    (summary_dir / "report.txt").write_text(report)
    print(report)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate benchmark batch results")
    parser.add_argument("--output-tag", required=True, help="Batch output tag used during run")
    parser.add_argument(
        "--output-root",
        default="/home/peiqiduan/OpenReal2Sim/benchmark/output",
        help="Root benchmark output directory",
    )
    parser.add_argument(
        "--ok-task-dir",
        default="/home/peiqiduan/OpenReal2Sim/ok_task",
        help="ok_task directory (for key list fallback)",
    )
    parser.add_argument(
        "--summary-dir",
        default="",
        help="Where to write summary files (default: benchmark/output/batch_summary/<tag>)",
    )
    parser.add_argument(
        "--run-status-csv",
        default="",
        help="CSV with columns key,exit_code from batch runner",
    )
    parser.add_argument(
        "--include-all-task-dirs",
        action="store_true",
        help="Also summarize any output dirs matching *_<tag> even if not in ok_task",
    )
    args = parser.parse_args()

    output_root = Path(args.output_root)
    ok_task_dir = Path(args.ok_task_dir)
    summary_dir = Path(args.summary_dir) if args.summary_dir else (
        output_root / "batch_summary" / args.output_tag
    )
    status_csv = Path(args.run_status_csv) if args.run_status_csv else (
        summary_dir / "run_status.csv"
    )

    keys = collect_keys(ok_task_dir, require_reference=True)
    run_status = load_run_status(status_csv)

    if args.include_all_task_dirs:
        suffix = f"_{args.output_tag}"
        for child in sorted(output_root.iterdir()):
            if child.is_dir() and child.name.endswith(suffix):
                key = child.name[: -len(suffix)]
                if key not in keys:
                    keys.append(key)
        keys = sorted(set(keys))

    summaries = [
        summarize_task(
            key,
            output_root=output_root,
            output_tag=args.output_tag,
            run_exit_code=run_status.get(key),
        )
        for key in keys
    ]

    batch_meta = {
        "output_tag": args.output_tag,
        "output_root": str(output_root),
        "ok_task_dir": str(ok_task_dir),
        "num_keys": len(keys),
        "run_status_csv": str(status_csv),
        "timing": load_run_timing(status_csv),
    }
    write_outputs(summary_dir, summaries, batch_meta)


if __name__ == "__main__":
    main()
