#!/usr/bin/env python3
"""
VLM Server - Runs Qwen2-VL as a standalone service

Usage:
    cd /home/peiqiduan/OpenReal2Sim
    /data/peiqiduan/miniconda3/envs/issaclab/bin/python benchmark/vlm_server.py --port 5000
"""

from __future__ import annotations

import argparse
import json
import base64
from io import BytesIO
from pathlib import Path
from flask import Flask, request, jsonify
from PIL import Image
import torch
import numpy as np

print("[VLM Server] Starting...")

parser = argparse.ArgumentParser("vlm_server")
parser.add_argument("--port", type=int, default=5000)
parser.add_argument("--model", type=str, default="Qwen/Qwen2-VL-7B-Instruct")
args = parser.parse_args()

# Load model once at startup
print(f"[VLM Server] Loading {args.model} on GPU...")
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

processor = AutoProcessor.from_pretrained(args.model)
model = Qwen2VLForConditionalGeneration.from_pretrained(
    args.model,
    torch_dtype=torch.float16,
    device_map="auto"
)
model.eval()
print(f"[VLM Server] Model loaded on {model.device}")

app = Flask(__name__)


@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "model": args.model, "port": args.port})


@app.route('/reset', methods=['POST'])
def reset():
    """
    Optional client hook between benchmark episode reruns.
    Server is stateless (history lives on the client); this clears GPU cache only.
    """
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return jsonify({"status": "ok", "cleared": "cuda_cache"})


@app.route('/query', methods=['POST'])
def query():
    """
    General VLM query endpoint.

    Expects JSON:
    {
        "image_base64": "...",          // single image (legacy)
        "images_base64": ["...", ...],  // optional multi-image (preferred when >1)
        "prompt": "Your question here",
        "history": [  // optional multi-turn context
            {"role": "user", "text": "...", "image_base64": "..."},
            {"role": "user", "text": "...", "images_base64": ["...", ...]},
            {"role": "assistant", "text": "..."}
        ]
    }

    Returns JSON:
    {
        "response": "VLM's answer"
    }
    """
    try:
        data = request.json
        image_base64 = data.get('image_base64')
        prompt = data.get('prompt', 'Describe this image.')
        history = data.get('history') or []

        def _decode_image(b64: str):
            image_data = base64.b64decode(b64)
            return Image.open(BytesIO(image_data)).convert('RGB')

        def _images_from_entry(entry: dict) -> list:
            multi = entry.get('images_base64')
            if multi:
                return [_decode_image(b64) for b64 in multi]
            single = entry.get('image_base64')
            if single:
                return [_decode_image(single)]
            return []

        messages = []
        for entry in history:
            role = entry.get('role', 'user')
            text = entry.get('text', '')
            hist_imgs = _images_from_entry(entry)
            if role == 'user' and hist_imgs:
                content = [{'type': 'image', 'image': img} for img in hist_imgs]
                content.append({'type': 'text', 'text': text})
            else:
                content = text
            messages.append({'role': role, 'content': content})

        query_imgs = _images_from_entry(data)
        if not query_imgs and image_base64:
            query_imgs = [_decode_image(image_base64)]
        if not query_imgs:
            return jsonify({"error": "image_base64 or images_base64 required"}), 400

        content = [{'type': 'image', 'image': img} for img in query_imgs]
        content.append({'type': 'text', 'text': prompt})
        messages.append({'role': 'user', 'content': content})

        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=process_vision_info(messages)[0], return_tensors='pt')
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=512)

        response = processor.batch_decode(outputs, skip_special_tokens=True)[0]

        # Extract response after the prompt
        if prompt in response:
            response = response.split(prompt)[-1].strip()

        return jsonify({"response": response})

    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/select_waypoints', methods=['POST'])
def select_waypoints():
    """
    Select waypoints from annotated image.

    Expects JSON:
    {
        "image_base64": "...",  # Base64 encoded PNG/JPG
        "task_desc": "Place the signholder to the right",
        "num_candidates": 8
    }

    Returns JSON:
    {
        "function_idx": 3,
        "target": "d3",
        "pre_contact_tile": "c3",
        "post_contact_tile": "e3",
        "reasoning": "..."
    }
    """
    try:
        data = request.json
        image_base64 = data.get('image_base64')
        task_desc = data.get('task_desc', 'Place the object')
        num_candidates = data.get('num_candidates', 8)

        # Decode image
        image_data = base64.b64decode(image_base64)
        pil_img = Image.open(BytesIO(image_data)).convert('RGB')

        # Build prompt
        prompt = f"""Select waypoints for pick-place manipulation.

Task: {task_desc}

Image shows:
- YELLOW circles with numbers (1-{num_candidates}): Candidate function points on the grasped object
- Gray grid tiles labeled a-e (columns) and 1-5 (rows)

Your task:
1. Select a FUNCTION point from the numbered candidates (this is where to hold the object)
2. Select a TARGET tile from the grid (where to place the object)
3. Determine PRE-CONTACT and POST-CONTACT positions

Respond ONLY with JSON:
{{"function_idx": 3, "target": "d3", "pre_contact_tile": "c3", "post_contact_tile": "e3", "reasoning": "brief explanation"}}"""

        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': pil_img},
            {'type': 'text', 'text': prompt}
        ]}]

        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=process_vision_info(messages)[0], return_tensors='pt')
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=512)

        response = processor.batch_decode(outputs, skip_special_tokens=True)[0]

        # Parse response
        for marker in ['```json', '```']:
            if marker in response:
                start = response.find(marker) + len(marker)
                end = response.find('```', start)
                response = response[start:end].strip()

        start = response.find('{')
        end = response.rfind('}') + 1
        result = json.loads(response[start:end])

        return jsonify(result)

    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/simple_select', methods=['POST'])
def simple_select():
    """
    Simple waypoint selection - just return target tile.

    Expects JSON:
    {
        "image_base64": "...",
        "task": "Place to the right"
    }

    Returns:
    {
        "target": "d3",
        "function_idx": 1
    }
    """
    try:
        data = request.json
        task = data.get('task', '').lower()

        # Simple rule-based selection
        if 'right' in task:
            target = 'd3'
            function_idx = 1
        elif 'left' in task:
            target = 'b3'
            function_idx = 1
        else:
            target = 'c3'
            function_idx = 1

        return jsonify({
            "target": target,
            "function_idx": function_idx,
            "pre_contact_tile": chr(ord(target[0]) - 1) + target[1] if target[0] > 'a' else target,
            "post_contact_tile": chr(ord(target[0]) + 1) + target[1] if target[0] < 'e' else target
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print(f"[VLM Server] Starting on port {args.port}...")
    print(f"[VLM Server] Endpoints:")
    print(f"  - GET  /health")
    print(f"  - POST /select_waypoints  (full VLM inference)")
    print(f"  - POST /simple_select     (fast rule-based)")

    # Run in threaded mode for concurrent requests
    app.run(host='0.0.0.0', port=args.port, threaded=True, debug=False)
