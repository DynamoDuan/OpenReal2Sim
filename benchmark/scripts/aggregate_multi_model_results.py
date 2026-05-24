#!/usr/bin/env python3
"""Aggregate benchmark results across multiple VLM models."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

_repo_root = Path(__file__).resolve().parents[2]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from benchmark.scripts.aggregate_benchmark_results import (
    QUESTION_LABELS,
    _is_correct,
    _load_json,
)


def _find_output_dir(output_root: Path, key: str, output_tag: str, vlm_tag: str) -> Optional[Path]:
    name = f"{key}_{output_tag}_{vlm_tag}"
    candidate = output_root / name
    if candidate.is_dir():
        return candidate
    return None


def summarize_task_for_model(
    key: str,
    output_root: Path,
    output_tag: str,
    vlm_tag: str,
    run_exit_code: Optional[int] = None,
) -> Dict[str, Any]:
    out_dir = _find_output_dir(output_root, key, output_tag, vlm_tag)
    summary: Dict[str, Any] = {
        "key": key,
        "vlm_tag": vlm_tag,
        "output_dir": str(out_dir) if out_dir else "",
        "run_exit_code": run_exit_code,
        "has_results_json": False,
        "question_counts": Counter(),
        "question_correct": Counter(),
        "overall_vlm_accuracy": None,
        "placement_success": None,
        "error_note": "",
    }
    if out_dir is None:
        summary["error_note"] = "output_dir_missing"
        return summary

    results_path = out_dir / f"{key}_results.json"
    if not results_path.exists():
        summary["error_note"] = "results_json_missing"
        return summary

    summary["has_results_json"] = True
    data = _load_json(results_path) or {}
    history = data.get("question_history") or []
    scored: List[bool] = []
    for entry in history:
        qtype = entry.get("question_type")
        if qtype not in QUESTION_LABELS:
            continue
        ok = _is_correct(entry)
        if ok is None:
            continue
        summary["question_counts"][qtype] += 1
        summary["question_correct"][qtype] += int(ok)
        scored.append(ok)

    exec_hist = data.get("execution_history") or []
    if exec_hist:
        summary["placement_success"] = bool(exec_hist[0].get("success"))

    if scored:
        summary["overall_vlm_accuracy"] = sum(scored) / len(scored)
    return summary


def load_keys(keys_file: Path) -> List[str]:
    return [ln.strip() for ln in keys_file.read_text().splitlines() if ln.strip()]


def load_run_status(summary_dir: Path) -> Dict[tuple[str, str], int]:
    status_csv = summary_dir / "run_status.csv"
    out: Dict[tuple[str, str], int] = {}
    if not status_csv.exists():
        return out
    with status_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = row.get("key", "")
            vlm_tag = row.get("vlm_tag", "")
            if key and vlm_tag:
                out[(key, vlm_tag)] = int(row.get("exit_code", 1))
    return out


def main() -> None:
    parser = argparse.ArgumentParser("Aggregate multi-model benchmark results")
    parser.add_argument("--output-tag", required=True)
    parser.add_argument("--keys-file", required=True)
    parser.add_argument("--summary-dir", required=True)
    parser.add_argument(
        "--vlm-tags",
        default="claude,openai,gemini,glm,qwen,kimi",
        help="Comma-separated model tags",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    output_root = repo_root / "benchmark" / "output"
    summary_dir = Path(args.summary_dir)
    keys = load_keys(Path(args.keys_file))
    vlm_tags = [t.strip() for t in args.vlm_tags.split(",") if t.strip()]
    run_status = load_run_status(summary_dir)

    per_model: Dict[str, Dict[str, Any]] = {}
    per_q_by_model: Dict[str, Counter] = defaultdict(Counter)
    per_q_correct_by_model: Dict[str, Counter] = defaultdict(Counter)

    for vlm_tag in vlm_tags:
        model_stats = {
            "tasks_total": len(keys),
            "tasks_with_results": 0,
            "run_ok": 0,
            "run_fail": 0,
            "placement_ok": 0,
            "vlm_scored": 0,
            "vlm_correct": 0,
        }
        for key in keys:
            ec = run_status.get((key, vlm_tag))
            summary = summarize_task_for_model(key, output_root, args.output_tag, vlm_tag, ec)
            if summary["has_results_json"]:
                model_stats["tasks_with_results"] += 1
            if ec == 0:
                model_stats["run_ok"] += 1
            elif ec is not None:
                model_stats["run_fail"] += 1
            if summary.get("placement_success"):
                model_stats["placement_ok"] += 1

            for qtype, cnt in summary["question_counts"].items():
                per_q_by_model[vlm_tag][qtype] += cnt
                per_q_correct_by_model[vlm_tag][qtype] += summary["question_correct"][qtype]
                model_stats["vlm_scored"] += cnt
                model_stats["vlm_correct"] += summary["question_correct"][qtype]

        if model_stats["vlm_scored"]:
            model_stats["overall_vlm_accuracy"] = model_stats["vlm_correct"] / model_stats["vlm_scored"]
        else:
            model_stats["overall_vlm_accuracy"] = None
        if model_stats["tasks_total"]:
            model_stats["run_success_rate"] = model_stats["run_ok"] / model_stats["tasks_total"]
        else:
            model_stats["run_success_rate"] = None
        per_model[vlm_tag] = model_stats

    report_lines = [
        f"Multi-model benchmark report: {args.output_tag}",
        f"Scenes: {len(keys)}",
        "",
        "Model summary (run_ok / tasks, VLM accuracy, placement ok):",
    ]
    for vlm_tag in vlm_tags:
        st = per_model[vlm_tag]
        acc = st.get("overall_vlm_accuracy")
        acc_s = f"{acc:.1%}" if acc is not None else "n/a"
        rs = st.get("run_success_rate")
        rs_s = f"{rs:.1%}" if rs is not None else "n/a"
        report_lines.append(
            f"  {vlm_tag:8s}  run_ok={st['run_ok']:3d}/{st['tasks_total']} ({rs_s})  "
            f"vlm_acc={acc_s}  placement_ok={st['placement_ok']}"
        )

    report_lines.extend(["", "Per-question accuracy by model:"])
    for qtype, label in QUESTION_LABELS.items():
        row = [f"  {label}:"]
        for vlm_tag in vlm_tags:
            total = per_q_by_model[vlm_tag][qtype]
            correct = per_q_correct_by_model[vlm_tag][qtype]
            if total:
                row.append(f"{vlm_tag}={correct}/{total} ({correct/total:.0%})")
            else:
                row.append(f"{vlm_tag}=n/a")
        report_lines.append("  ".join(row))

    report_text = "\n".join(report_lines)
    report_path = summary_dir / "multi_model_report.txt"
    report_path.write_text(report_text + "\n")

    json_path = summary_dir / "multi_model_report.json"
    json_path.write_text(json.dumps({
        "output_tag": args.output_tag,
        "keys": keys,
        "vlm_tags": vlm_tags,
        "per_model": per_model,
        "per_question": {
            vlm: {QUESTION_LABELS.get(q, q): {
                "total": int(per_q_by_model[vlm][q]),
                "correct": int(per_q_correct_by_model[vlm][q]),
            } for q in QUESTION_LABELS}
            for vlm in vlm_tags
        },
    }, indent=2))

    print(report_text)
    print(f"\n[Wrote] {report_path}")
    print(f"[Wrote] {json_path}")


if __name__ == "__main__":
    main()
