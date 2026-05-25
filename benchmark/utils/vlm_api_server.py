#!/usr/bin/env python3
"""
HTTP VLM proxy for cloud API models (Claude, OpenAI, Gemini, GLM, Qwen, Kimi).

Exposes the same endpoints as benchmark/utils/vlm_server.py so run_benchmark.py
works unchanged: /health, /query, /simple_select, /reset.

Usage:
    python benchmark/utils/vlm_api_server.py --provider claude --port 5000
    python benchmark/utils/vlm_api_server.py --provider openai --port 5001 --model gpt-4.1
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import time
from io import BytesIO
from typing import Any, Dict, List, Optional, Sequence

import requests
from flask import Flask, jsonify, request
from PIL import Image

from benchmark.utils.api_keys import load_api_key

DEFAULT_MODELS = {
    "claude": "claude-sonnet-4-20250514",
    "openai": "gpt-4.1",
    "gemini": "gemini-2.5-pro",
    "glm": "glm-4.6v-flash",
    "qwen": "qwen-vl-max",
    "kimi": "moonshot-v1-8k-vision-preview",
    "grok": "grok-2-vision-1212",
}

OPENAI_COMPAT = {"openai", "qwen", "kimi", "glm", "grok"}


def _decode_image(b64: str) -> Image.Image:
    data = base64.b64decode(b64)
    return Image.open(BytesIO(data)).convert("RGB")


def _images_from_payload(data: dict) -> List[Image.Image]:
    multi = data.get("images_base64")
    if multi:
        return [_decode_image(b) for b in multi]
    single = data.get("image_base64")
    if single:
        return [_decode_image(single)]
    return []


def _images_from_history_entry(entry: dict) -> List[Image.Image]:
    multi = entry.get("images_base64")
    if multi:
        return [_decode_image(b) for b in multi]
    single = entry.get("image_base64")
    if single:
        return [_decode_image(single)]
    return []


def _pil_to_b64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _extract_json(text: str) -> dict:
    for marker in ("```json", "```"):
        if marker in text:
            start = text.find(marker) + len(marker)
            end = text.find("```", start)
            text = text[start:end].strip()
    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        return json.loads(text[start:end])
    raise ValueError("No JSON object found in model response")


class ApiVLMBackend:
    def __init__(
        self,
        provider: str,
        model: str,
        *,
        timeout: int = 120,
        max_retries: int = 3,
    ):
        self.provider = provider.lower()
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.api_key = load_api_key(self.provider)

    def query(
        self,
        *,
        prompt: str,
        images: Sequence[Image.Image],
        history: Optional[List[dict]] = None,
    ) -> str:
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                if self.provider == "claude":
                    return self._query_claude(prompt, images, history or [])
                if self.provider == "gemini":
                    return self._query_gemini(prompt, images, history or [])
                if self.provider in OPENAI_COMPAT:
                    return self._query_openai_compat(prompt, images, history or [])
                raise RuntimeError(f"Unsupported provider: {self.provider}")
            except requests.HTTPError as exc:
                last_err = exc
                status = exc.response.status_code if exc.response is not None else None
                if status in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    time.sleep(min(2 ** (attempt + 1), 30))
                    continue
                break
            except Exception as exc:
                last_err = exc
                if attempt + 1 >= self.max_retries:
                    break
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"{self.provider} query failed after retries: {last_err}")

    def _query_claude(
        self,
        prompt: str,
        images: Sequence[Image.Image],
        history: List[dict],
    ) -> str:
        messages: List[dict] = []
        for entry in history:
            role = entry.get("role", "user")
            if role not in ("user", "assistant"):
                role = "user"
            content: List[dict] = []
            for img in _images_from_history_entry(entry):
                content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": _pil_to_b64(img),
                    },
                })
            text = entry.get("text", "")
            if text:
                content.append({"type": "text", "text": text})
            if not content:
                content = [{"type": "text", "text": ""}]
            messages.append({"role": role, "content": content})

        user_content: List[dict] = []
        for img in images:
            user_content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": _pil_to_b64(img),
                },
            })
        user_content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": user_content})

        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": 1024,
                "messages": messages,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        parts = data.get("content") or []
        texts = [p.get("text", "") for p in parts if p.get("type") == "text"]
        return "\n".join(t for t in texts if t).strip()

    def _openai_image_part(self, img: Image.Image) -> dict:
        return {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{_pil_to_b64(img)}"},
        }

    def _openai_messages(
        self,
        prompt: str,
        images: Sequence[Image.Image],
        history: List[dict],
    ) -> List[dict]:
        messages: List[dict] = []
        for entry in history:
            role = entry.get("role", "user")
            if role not in ("user", "assistant", "system"):
                role = "user"
            hist_imgs = _images_from_history_entry(entry)
            text = entry.get("text", "")
            if role == "user" and hist_imgs:
                content: Any = [self._openai_image_part(img) for img in hist_imgs]
                if text:
                    content.append({"type": "text", "text": text})
            else:
                content = text
            messages.append({"role": role, "content": content})

        user_content: List[dict] = [self._openai_image_part(img) for img in images]
        user_content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": user_content})
        return messages

    def _openai_base_url(self) -> str:
        if self.provider == "qwen":
            return "https://dashscope.aliyuncs.com/compatible-mode/v1"
        if self.provider == "kimi":
            return "https://api.moonshot.cn/v1"
        if self.provider == "glm":
            return "https://open.bigmodel.cn/api/paas/v4"
        if self.provider == "grok":
            return "https://api.x.ai/v1"
        return "https://api.openai.com/v1"

    def _query_openai_compat(
        self,
        prompt: str,
        images: Sequence[Image.Image],
        history: List[dict],
    ) -> str:
        messages = self._openai_messages(prompt, images, history)
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 1024,
        }
        # GLM vision models default to "thinking" mode; disable for benchmark latency.
        if self.provider == "glm" and "v" in self.model.lower():
            payload["thinking"] = {"type": "disabled"}
        resp = requests.post(
            f"{self._openai_base_url()}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self.timeout,
        )
        if not resp.ok:
            detail = resp.text[:500]
            try:
                detail = resp.json().get("error", detail)
            except Exception:
                pass
            raise requests.HTTPError(
                f"{resp.status_code} {detail}",
                response=resp,
            )
        data = resp.json()
        return (data["choices"][0]["message"]["content"] or "").strip()

    def _query_gemini(
        self,
        prompt: str,
        images: Sequence[Image.Image],
        history: List[dict],
    ) -> str:
        contents: List[dict] = []
        for entry in history:
            role = entry.get("role", "user")
            g_role = "model" if role == "assistant" else "user"
            parts: List[dict] = []
            for img in _images_from_history_entry(entry):
                parts.append({
                    "inline_data": {
                        "mime_type": "image/png",
                        "data": _pil_to_b64(img),
                    }
                })
            text = entry.get("text", "")
            if text:
                parts.append({"text": text})
            if parts:
                contents.append({"role": g_role, "parts": parts})

        parts = []
        for img in images:
            parts.append({
                "inline_data": {
                    "mime_type": "image/png",
                    "data": _pil_to_b64(img),
                }
            })
        parts.append({"text": prompt})
        contents.append({"role": "user", "parts": parts})

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        resp = requests.post(
            url,
            params={"key": self.api_key},
            headers={"Content-Type": "application/json"},
            json={"contents": contents},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates: {data}")
        parts_out = candidates[0].get("content", {}).get("parts") or []
        texts = [p.get("text", "") for p in parts_out if "text" in p]
        return "\n".join(t for t in texts if t).strip()


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("VLM API Server")
    p.add_argument("--provider", required=True, choices=sorted(DEFAULT_MODELS))
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--model", default=None, help="Override default model name")
    p.add_argument("--timeout", type=int, default=120)
    return p


def create_app(backend: ApiVLMBackend) -> Flask:
    app = Flask(__name__)

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({
            "status": "ok",
            "provider": backend.provider,
            "model": backend.model,
        })

    @app.route("/reset", methods=["POST"])
    def reset():
        return jsonify({"status": "ok", "cleared": "stateless_api"})

    @app.route("/query", methods=["POST"])
    def query():
        try:
            data = request.json or {}
            prompt = data.get("prompt", "Describe this image.")
            history = data.get("history") or []
            images = _images_from_payload(data)
            if not images:
                return jsonify({"error": "image_base64 or images_base64 required"}), 400
            response = backend.query(prompt=prompt, images=images, history=history)
            return jsonify({"response": response})
        except Exception as exc:
            import traceback
            return jsonify({
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }), 500

    @app.route("/simple_select", methods=["POST"])
    def simple_select():
        try:
            data = request.json or {}
            task = data.get("task", "Place the object")
            images = _images_from_payload(data)
            if not images:
                return jsonify({"error": "image_base64 required"}), 400

            prompt = f"""Select waypoints for pick-place manipulation.

Task: {task}

Image shows a grid with labeled tiles (columns a-e, rows 1-5) and numbered function points.

Respond ONLY with JSON:
{{"function_idx": 1, "target": "d3", "pre_contact_tile": "c3", "post_contact_tile": "e3", "reasoning": "brief"}}"""

            text = backend.query(prompt=prompt, images=images, history=[])
            result = _extract_json(text)
            return jsonify(result)
        except Exception as exc:
            task = (request.json or {}).get("task", "").lower()
            if "right" in task:
                target, pre, post = "d3", "c3", "e3"
            elif "left" in task:
                target, pre, post = "b3", "a3", "c3"
            else:
                target, pre, post = "c3", "b3", "d3"
            return jsonify({
                "target": target,
                "function_idx": 1,
                "pre_contact_tile": pre,
                "post_contact_tile": post,
                "_fallback": True,
                "_error": str(exc),
            })

    return app


def main() -> None:
    args = _build_parser().parse_args()
    model = args.model or DEFAULT_MODELS[args.provider]
    backend = ApiVLMBackend(args.provider, model, timeout=args.timeout)
    app = create_app(backend)
    print(f"[VLM API Server] provider={args.provider} model={model} port={args.port}")
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
