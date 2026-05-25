#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("eval_benchmark_logs")
    parser.add_argument(
        "--base",
        type=Path,
        required=True,
        help="Benchmark output directory, e.g. benchmark/output/<tag>",
    )
    parser.add_argument(
        "--report-name",
        type=str,
        default="evaluation_report.md",
        help="Markdown report filename written under --base",
    )
    parser.add_argument(
        "--always-zero",
        action="store_true",
        help="Always exit 0 even when failures are detected.",
    )
    return parser.parse_args()


def _to_bool01(value: str) -> int:
    try:
        return int(bool(int(value)))
    except Exception:
        return 0


def main() -> int:
    args = parse_args()
    base = args.base
    logs = base / "logs"
    summary = logs / "run_summary.tsv"
    report = base / args.report_name

    rows = []
    if summary.exists():
        with open(summary, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                if not row:
                    continue
                rows.append(
                    {
                        "key": row.get("key", ""),
                        "exit_code": row.get("exit_code", ""),
                        "elapsed_s": row.get("elapsed_s", ""),
                        "semantic_ok": row.get("semantic_ok", ""),
                        "reason": row.get("reason", ""),
                    }
                )
    else:
        print(f"[ERROR] Summary not found: {summary}")
        return 2

    markers = {
        "task_complete": "TASK COMPLETE",
        "traceback": "Traceback",
        "error": "[ERROR]",
        "fatal": "FATAL ERROR",
        "fallback": "_fallback",
        "cuda_unsuitable": "no suitable CUDA GPU",
        "usd_missing": "USD file not found",
    }

    details = []
    for row in rows:
        log = logs / f"{row['key']}.log"
        info = {
            "key": row["key"],
            "exit_code": row["exit_code"],
            "elapsed_s": row["elapsed_s"],
            "semantic_ok": _to_bool01(row.get("semantic_ok", "0")),
            "reason": row.get("reason", ""),
            "log_exists": log.exists(),
        }
        if log.exists():
            txt = log.read_text(errors="ignore")
            for name, needle in markers.items():
                info[name] = needle in txt
        else:
            for name in markers:
                info[name] = False
        details.append(info)

    success_exit = sum(1 for d in details if d["exit_code"] == "0")
    success_semantic = sum(1 for d in details if int(d["semantic_ok"]) == 1)
    fail = len(details) - success_exit
    combined_fail = sum(1 for d in details if not (d["exit_code"] == "0" and int(d["semantic_ok"]) == 1))

    out = []
    out.append("# Benchmark Evaluation Report")
    out.append("")
    out.append(f"- Total keys in summary: {len(details)}")
    out.append(f"- Exit-code success (0): {success_exit}")
    out.append(f"- Exit-code failure (!=0): {fail}")
    out.append(f"- Semantic success (semantic_ok=1): {success_semantic}")
    out.append(f"- Combined failures (exit!=0 or semantic_ok=0): {combined_fail}")
    out.append("")
    out.append("## Per-Key")
    out.append("")
    out.append("| key | exit_code | semantic_ok | reason | elapsed_s | task_complete | traceback | error | fatal | fallback | cuda_unsuitable | usd_missing |")
    out.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for d in details:
        reason = (d.get("reason") or "").replace("|", "\\|")
        out.append(
            f"| {d['key']} | {d['exit_code']} | {int(d['semantic_ok'])} | {reason} | {d['elapsed_s']} | "
            f"{int(d['task_complete'])} | {int(d['traceback'])} | {int(d['error'])} | "
            f"{int(d['fatal'])} | {int(d['fallback'])} | {int(d['cuda_unsuitable'])} | "
            f"{int(d['usd_missing'])} |"
        )

    out.append("")
    out.append("## Notes")
    out.append("- `task_complete=1` means the log contains `TASK COMPLETE`.")
    out.append("- `usd_missing=1` indicates scene USD resolution failure.")
    out.append("- `cuda_unsuitable=1` indicates prior GPU suitability error signature.")
    out.append("- Combined failure means either process-level failure or semantic failure.")

    report.write_text("\n".join(out))
    print(f"WROTE {report}")
    print("EVAL_DONE")
    if combined_fail > 0 and not args.always_zero:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
