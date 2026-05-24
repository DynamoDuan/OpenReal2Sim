#!/usr/bin/env python3
"""
Collect Q6 / Q7 / Q8 images and answers from per-scene output dirs
into a single summary folder: benchmark/output/q678_test/
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional


REPO_ROOT = Path(__file__).resolve().parents[2]
# Prefer the real resolved path (follows symlinks) so we find files written by
# the benchmark runner which also uses resolve().
OUTPUT_ROOT = REPO_ROOT.resolve() / "benchmark" / "output"


def _find_output_dir(key: str, tag: str) -> Optional[Path]:
    candidate = OUTPUT_ROOT / f"{key}_{tag}"
    if candidate.exists():
        return candidate
    candidate = OUTPUT_ROOT / key
    if candidate.exists():
        return candidate
    return None


def _load_results(out_dir: Path) -> Optional[List[Dict[str, Any]]]:
    for p in sorted(out_dir.glob("*_results.json")):
        try:
            data = json.loads(p.read_text())
            return data.get("question_history", [])
        except Exception:
            continue
    return None


def _filter_q(history: List[Dict], qtype: str) -> List[Dict]:
    return [e for e in history if e.get("question_type") == qtype]


def _accuracy(entries: List[Dict]) -> str:
    total = len(entries)
    if total == 0:
        return "n/a (0 entries)"
    correct = sum(1 for e in entries if e.get("vlm_matches_gt") is True)
    return f"{correct}/{total} ({100*correct/total:.0f}%)"


def _format_q6(entries: List[Dict]) -> str:
    lines = []
    for e in entries:
        lines.append(
            f"  correct_option={e.get('correct_option','?')}  "
            f"pred={e.get('pred_option','?')}  "
            f"match={e.get('vlm_matches_gt')}  "
            f"order={e.get('chronological_order_panels','?')}"
        )
    return "\n".join(lines) if lines else "  (none)"


def _format_q7(entries: List[Dict]) -> str:
    lines = []
    for e in entries:
        lines.append(
            f"  gt={e.get('gt_status','?')}({e.get('gt_letter','?')})  "
            f"pred={e.get('pred_status','?')}({e.get('pred_letter','?')})  "
            f"match={e.get('vlm_matches_gt')}"
        )
    return "\n".join(lines) if lines else "  (none)"


def _format_q8(entries: List[Dict]) -> str:
    lines = []
    for e in entries:
        lines.append(
            f"  step={e.get('step_idx','?')}  phase={e.get('phase','?')}  "
            f"gt={e.get('gt_status','?')}({e.get('gt_letter','?')})  "
            f"pred={e.get('pred_status','?')}({e.get('pred_letter','?')})  "
            f"match={e.get('vlm_matches_gt')}"
        )
    return "\n".join(lines) if lines else "  (none)"


def collect(keys: List[str], tag: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)

    summary_lines: List[str] = [
        "Q6 / Q7 / Q8 Test Summary",
        "=" * 60,
        f"tag: {tag}",
        f"keys: {', '.join(keys)}",
        "",
    ]

    for key in keys:
        out_dir = _find_output_dir(key, tag)
        key_dest = dest / key
        key_dest.mkdir(exist_ok=True)

        summary_lines += [f"── {key} {'(dir missing)' if out_dir is None else ''}", ""]

        if out_dir is None:
            summary_lines.append("  [ERROR] output directory not found\n")
            continue

        # ── Copy Q6 image ──────────────────────────────────────────────────
        q6_img = out_dir / "temporal_ordering_panels.png"
        if q6_img.exists():
            shutil.copy2(q6_img, key_dest / "Q6_temporal_ordering.png")
            summary_lines.append("  Q6 image: Q6_temporal_ordering.png")
        else:
            summary_lines.append("  Q6 image: NOT FOUND")

        # ── Copy Q7 images (floating task completion at settle) ─────────────
        q7_imgs = sorted(out_dir.glob("task_completion_step*.png"))
        if q7_imgs:
            for img in q7_imgs:
                shutil.copy2(img, key_dest / img.name)
            summary_lines.append(f"  Q7 images: {len(q7_imgs)} frame(s) -> {[i.name for i in q7_imgs]}")
        else:
            summary_lines.append("  Q7 images: NOT FOUND")

        # ── Legacy Q8 slot (same as Q7 now) ────────────────────────────────
        q8_imgs = sorted(out_dir.glob("task_completion_step*.png"))
        if q8_imgs:
            for img in q8_imgs:
                shutil.copy2(img, key_dest / img.name)
            summary_lines.append(f"  Q8 images: {len(q8_imgs)} frame(s) -> {[i.name for i in q8_imgs]}")
        else:
            summary_lines.append("  Q8 images: NOT FOUND")

        # ── Load results JSON ──────────────────────────────────────────────
        history = _load_results(out_dir)
        if history is None:
            summary_lines.append("  [ERROR] results JSON not found\n")
            continue

        q6 = _filter_q(history, "temporal_ordering")
        q7 = _filter_q(history, "task_completion")
        q8: List[Dict] = []

        # Save per-question JSON
        (key_dest / "Q6_answers.json").write_text(json.dumps(q6, indent=2))
        (key_dest / "Q7_answers.json").write_text(json.dumps(q7, indent=2))
        (key_dest / "Q8_answers.json").write_text(json.dumps(q8, indent=2))

        summary_lines += [
            f"  Q6 accuracy: {_accuracy(q6)}",
            _format_q6(q6),
            f"  Q7 accuracy: {_accuracy(q7)}",
            _format_q7(q7),
            f"  Q8 accuracy: {_accuracy(q8)}",
            _format_q8(q8),
            "",
        ]

    # ── Overall accuracy ───────────────────────────────────────────────────
    summary_lines += ["", "=" * 60, "Overall (across all keys)"]
    for qtag, qtype in [
        ("Q6", "temporal_ordering"),
        ("Q7", "task_completion"),
    ]:
        all_entries: List[Dict] = []
        for key in keys:
            out_dir = _find_output_dir(key, tag)
            if out_dir is None:
                continue
            h = _load_results(out_dir)
            if h:
                all_entries.extend(_filter_q(h, qtype))
        summary_lines.append(f"  {qtag} ({qtype}): {_accuracy(all_entries)}")

    summary_text = "\n".join(summary_lines) + "\n"
    (dest / "summary.txt").write_text(summary_text)
    print(summary_text)
    print(f"[collect] Output folder: {dest}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keys", nargs="+", required=True)
    parser.add_argument("--output-tag", default="q678_test")
    parser.add_argument("--dest", default=None,
                        help="Destination folder (default: benchmark/output/q678_test/)")
    args = parser.parse_args()

    dest = Path(args.dest) if args.dest else OUTPUT_ROOT / "q678_test"
    collect(args.keys, args.output_tag, dest)


if __name__ == "__main__":
    main()
