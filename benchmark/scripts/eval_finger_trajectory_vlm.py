#!/usr/bin/env python3
"""Evaluate finger_trajectory MCQ on all available VLMs."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from benchmark.pipeline.questions.finger_trajectory import (  # noqa: E402
    TRAJ_COLOR_NAMES,
    _parse_color_response,
)

DEFAULT_DATA_ROOT = REPO_ROOT / "finger_trajectory_ok_task"
DEFAULT_OUT_ROOT = REPO_ROOT / "finger_trajectory_ok_task" / "vlm_eval"


def build_prompt() -> str:
    colors = ", ".join(TRAJ_COLOR_NAMES)
    return (
        "You are looking at a composite image.\n"
        "TOP ROW: Frames from the same video in chronological order (t1 → t6, left to right), "
        "showing how the hand moved while manipulating the object.\n"
        "BOTTOM PANEL: The first frame with four colored trajectories "
        f"({colors}). Each color is a candidate path for the midpoint between the "
        "thumb tip and index fingertip.\n\n"
        "Study the hand motion in the top row, then decide which colored trajectory "
        "in the bottom panel matches that motion.\n\n"
        f"Answer with a single color name only ({colors})."
    )


@dataclass
class VlmBackend:
    name: str
    kind: str  # "http" | "hf"
    url: str = ""
    model_id: str = ""
    device: str = "cuda:0"


def discover_http_vlms(urls: List[str]) -> List[VlmBackend]:
    found = []
    for url in urls:
        try:
            r = requests.get(f"{url.rstrip('/')}/health", timeout=5)
            if r.status_code == 200:
                model = r.json().get("model", url)
                found.append(VlmBackend(name=model.replace("/", "_"), kind="http", url=url.rstrip("/")))
        except Exception:
            pass
    return found


class HttpVlm:
    def __init__(self, backend: VlmBackend):
        self.backend = backend

    def query(self, image_rgb: np.ndarray, prompt: str, timeout: int = 120) -> str:
        import base64
        from io import BytesIO
        from PIL import Image

        pil = Image.fromarray(image_rgb)
        buf = BytesIO()
        pil.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        r = requests.post(
            f"{self.backend.url}/query",
            json={"image_base64": b64, "prompt": prompt},
            timeout=timeout,
        )
        r.raise_for_status()
        return r.json().get("response", "")


class HfQwenVlm:
    def __init__(self, backend: VlmBackend):
        import torch
        from PIL import Image
        from qwen_vl_utils import process_vision_info

        self.torch = torch
        self.Image = Image
        self.process_vision_info = process_vision_info
        self.model_id = backend.model_id
        self.device = backend.device

        if "2.5" in backend.model_id or "2_5" in backend.model_id:
            from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
            cls = Qwen2_5_VLForConditionalGeneration
        else:
            from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
            cls = Qwen2VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(backend.model_id)
        self.model = cls.from_pretrained(
            backend.model_id, torch_dtype=torch.float16, device_map=backend.device,
        )
        self.model.eval()

    def query(self, image_rgb: np.ndarray, prompt: str, timeout: int = 120) -> str:
        pil = self.Image.fromarray(image_rgb)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": pil},
            {"type": "text", "text": prompt},
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = self.process_vision_info(messages)[0]
        inputs = self.processor(text=[text], images=images, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=128)
        resp = self.processor.batch_decode(out, skip_special_tokens=True)[0]
        if prompt in resp:
            resp = resp.split(prompt)[-1].strip()
        return resp


def make_vlm(backend: VlmBackend):
    if backend.kind == "http":
        return HttpVlm(backend)
    return HfQwenVlm(backend)


def eval_model(vlm, backend: VlmBackend, data_root: Path, out_dir: Path, keys: List[str], prompt: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    correct = 0
    parsed = 0
    errors = 0
    t0 = time.time()

    with open(results_path, "w") as fout:
        for i, key in enumerate(keys):
            kdir = data_root / key
            qpath = kdir / "question.json"
            img_path = kdir / "finger_trajectory_composite.png"
            if not qpath.is_file() or not img_path.is_file():
                rec = {"key": key, "status": "missing"}
                fout.write(json.dumps(rec) + "\n")
                continue
            with open(qpath) as f:
                q = json.load(f)
            gt = (q.get("ground_truth_color") or q.get("ground_truth_label", "")).lower()
            letter_map = dict(zip("abcd", TRAJ_COLOR_NAMES))
            if gt in letter_map:
                gt = letter_map[gt]

            bgr = cv2.imread(str(img_path))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            try:
                raw = vlm.query(rgb, prompt)
                pred = _parse_color_response(raw, TRAJ_COLOR_NAMES)
                ok = pred == gt if pred else False
                if pred:
                    parsed += 1
                if ok:
                    correct += 1
                rec = {
                    "key": key, "status": "ok", "gt": gt, "pred": pred,
                    "correct": ok, "raw_response": raw[:500],
                }
            except Exception as e:
                errors += 1
                rec = {"key": key, "status": "error", "error": str(e), "gt": gt}
            fout.write(json.dumps(rec) + "\n")
            if (i + 1) % 20 == 0:
                print(f"  [{backend.name}] {i+1}/{len(keys)} acc={correct}/{parsed}", flush=True)

    total = len(keys)
    summary = {
        "model": backend.name,
        "kind": backend.kind,
        "total": total,
        "parsed": parsed,
        "correct": correct,
        "errors": errors,
        "accuracy": (correct / parsed) if parsed else None,
        "elapsed_sec": time.time() - t0,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--http-urls", nargs="*", default=["http://localhost:5000"])
    ap.add_argument("--hf-models", nargs="*", default=["Qwen/Qwen2.5-VL-3B-Instruct"])
    ap.add_argument("--hf-device", default="cuda:1")
    ap.add_argument("--keys", nargs="*")
    ap.add_argument("--max-keys", type=int, default=0)
    ap.add_argument("--skip-http", action="store_true")
    ap.add_argument("--skip-hf", action="store_true")
    args = ap.parse_args()

    keys = args.keys or sorted(
        p.name for p in args.data_root.iterdir()
        if p.is_dir() and (p / "question.json").is_file()
    )
    if args.max_keys > 0:
        keys = keys[: args.max_keys]

    prompt = build_prompt()
    backends: List[VlmBackend] = []
    if not args.skip_http:
        backends.extend(discover_http_vlms(args.http_urls))
    if not args.skip_hf:
        for mid in args.hf_models:
            backends.append(VlmBackend(
                name=mid.replace("/", "_"),
                kind="hf",
                model_id=mid,
                device=args.hf_device,
            ))

    if not backends:
        print("No VLM backends available.")
        sys.exit(1)

    print("Backends:", [b.name for b in backends])
    all_summaries = []
    for backend in backends:
        print(f"\n=== Eval {backend.name} ({backend.kind}) ===", flush=True)
        out_dir = args.out_root / backend.name
        vlm = make_vlm(backend)
        summary = eval_model(vlm, backend, args.data_root, out_dir, keys, prompt)
        all_summaries.append(summary)
        print(json.dumps(summary, indent=2))
        if backend.kind == "hf":
            del vlm
            import torch
            torch.cuda.empty_cache()

    with open(args.out_root / "all_models_summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2)


if __name__ == "__main__":
    main()
