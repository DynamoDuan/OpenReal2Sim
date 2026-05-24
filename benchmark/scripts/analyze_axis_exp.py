#!/usr/bin/env python3
"""Aggregate axis-experiment JSONs and rank EEF candidates on robot mask."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def _count_labels(items: list[dict], side: str) -> Counter:
    c: Counter = Counter()
    for p in items:
        data = json.loads(p.read_text())
        for label in data.get(side, []):
            c[label] += 1
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("output_dir", type=Path, help="benchmark output dir with axis_exp JSONs")
    args = ap.parse_args()
    files = sorted(args.output_dir.glob("action_recognition_axis_exp_*.json"))
    if not files:
        print(f"No axis exp JSON in {args.output_dir}")
        return

    before = Counter()
    after = Counter()
    cur_before_ok = 0
    cur_after_ok = 0
    n = 0
    for p in files:
        data = json.loads(p.read_text())
        n += 1
        for label in data.get("on_mask_before", []):
            before[label] += 1
        for label in data.get("on_mask_after", []):
            after[label] += 1
        if data.get("current_on_mask_before"):
            cur_before_ok += 1
        if data.get("current_on_mask_after"):
            cur_after_ok += 1
        print(f"\n== {p.name} ==")
        print("  on_mask_before:", data.get("on_mask_before"))
        print("  on_mask_after:", data.get("on_mask_after"))
        print("  current Zp before/after on mask:",
              data.get("current_on_mask_before"), data.get("current_on_mask_after"))

    print(f"\n=== aggregate over {n} pairs ===")
    print("BEFORE on-mask counts:", dict(before.most_common()))
    print("AFTER  on-mask counts:", dict(after.most_common()))
    print(f"Current Zp on mask: before {cur_before_ok}/{n}, after {cur_after_ok}/{n}")
    if before:
        print("Suggested BEFORE label:", before.most_common(1)[0][0])
    if after:
        print("Suggested AFTER  label:", after.most_common(1)[0][0])
    both = before & after
    if both:
        joint = {k: before[k] + after[k] for k in set(before) | set(after)}
        best = max(joint, key=joint.get)
        print("Suggested joint label:", best, "score=", joint[best])


if __name__ == "__main__":
    main()
