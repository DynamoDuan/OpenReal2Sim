from __future__ import annotations
import base64
import json
import time
from collections import deque
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image

ImageInput = Union[np.ndarray, Sequence[np.ndarray]]

VLM_COT_INSTRUCTION = (
    "\n\nThink step by step before answering. "
    "Write your reasoning first. "
    "Your very last line must be the final answer in the format requested above "
    "(e.g. Answer: ... or JSON only as specified)."
)


def append_vlm_cot(prompt: str) -> str:
    """Append chain-of-thought instructions unless already present."""
    if "Think step by step" in (prompt or ""):
        return prompt
    return (prompt or "").rstrip() + VLM_COT_INSTRUCTION


def is_vlm_error(response: str) -> bool:
    """True when the VLM server failed and returned a synthetic error string."""
    return str(response or "").strip().startswith("ERROR:")


class VLMMixin:
    # ============ VLM Communication ============

    def _encode_image_base64(self, image: np.ndarray) -> str:
        pil_img = Image.fromarray(image)
        buffer = BytesIO()
        pil_img.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    @staticmethod
    def _normalize_vlm_images(image: ImageInput) -> List[np.ndarray]:
        if isinstance(image, np.ndarray):
            return [np.asarray(image, dtype=np.uint8)]
        imgs: List[np.ndarray] = []
        for item in image:
            arr = np.asarray(item, dtype=np.uint8)
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            imgs.append(arr)
        if not imgs:
            raise ValueError("VLM query requires at least one image")
        return imgs

    def _vlm_history_payload(self) -> list[dict]:
        """Return conversation turns to send with the next VLM query."""
        cap = max(0, int(self.vlm_history_max_turns))
        if cap <= 0:
            return []
        return list(self.vlm_conversation_history[-cap:])

    def _append_vlm_turn(
        self,
        *,
        prompt: str,
        response: str,
        image_base64: Optional[str] = None,
        images_base64: Optional[List[str]] = None,
    ) -> None:
        imgs = list(images_base64 or [])
        if not imgs and image_base64:
            imgs = [image_base64]
        turn: Dict[str, Any] = {"role": "user", "text": prompt}
        if len(imgs) == 1:
            turn["image_base64"] = imgs[0]
        elif imgs:
            turn["images_base64"] = imgs
        self.vlm_conversation_history.append(turn)
        self.vlm_conversation_history.append(
            {"role": "assistant", "text": response}
        )
        cap = max(2, int(self.vlm_history_max_turns))
        if len(self.vlm_conversation_history) > cap:
            self.vlm_conversation_history = self.vlm_conversation_history[-cap:]

    def _query_vlm(
        self,
        image: ImageInput,
        prompt: str,
        *,
        use_history: bool = True,
    ) -> str:
        """Query VLM server with one or more images plus prompt."""
        import time
        from datetime import datetime

        images = self._normalize_vlm_images(image)
        prompt = append_vlm_cot(prompt)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        query_idx = len(self.vlm_queries)

        image_paths: List[str] = []
        for i, img in enumerate(images):
            suffix = f"_{i}" if len(images) > 1 else ""
            image_path = self.output_dir / f"vlm_query_{query_idx:03d}{suffix}_{timestamp}.png"
            Image.fromarray(img).save(image_path)
            image_paths.append(str(image_path))

        try:
            import requests

            images_base64 = [self._encode_image_base64(img) for img in images]
            payload: Dict[str, Any] = {"prompt": prompt}
            if len(images_base64) == 1:
                payload["image_base64"] = images_base64[0]
            else:
                payload["images_base64"] = images_base64
                payload["image_base64"] = images_base64[0]
            if use_history:
                history = self._vlm_history_payload()
                if history:
                    payload["history"] = history

            response = requests.post(
                f"{self.vlm_url}/query",
                json=payload,
                timeout=60
            )

            if response.status_code == 200:
                result = response.json().get("response", "")
            else:
                err_detail = ""
                try:
                    err_body = response.json()
                    err_detail = err_body.get("error") or err_body
                except Exception:
                    err_detail = (response.text or "")[:500]
                print(f"  [Warning] VLM error: {response.status_code} — {err_detail}")
                result = f"ERROR: HTTP {response.status_code}"

        except Exception as e:
            print(f"  [Warning] VLM query failed: {e}")
            result = f"ERROR: {str(e)}"

        if use_history and not is_vlm_error(result):
            self._append_vlm_turn(
                prompt=prompt,
                response=result,
                images_base64=images_base64,
            )

        log_entry: Dict[str, Any] = {
            "timestamp": timestamp,
            "prompt": prompt,
            "response": result,
            "image_path": image_paths[0],
            "history_turns": len(self._vlm_history_payload()) if use_history else 0,
        }
        if len(image_paths) > 1:
            log_entry["image_paths"] = image_paths
            log_entry["n_images"] = len(image_paths)
        self.vlm_queries.append(log_entry)

        self._save_vlm_log()

        return result

    def _save_vlm_log(self) -> None:
        """Save VLM query log to JSON file."""
        import json
        log_path = self.output_dir / "vlm_queries.json"
        with open(log_path, 'w') as f:
            json.dump(self.vlm_queries, f, indent=2)

    def _query_vlm_simple(self, image: np.ndarray, task: str, num_candidates: int) -> Dict:
        """Query VLM server with simple_select endpoint."""
        import time
        from datetime import datetime

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        query_idx = len(self.vlm_queries)

        # Save image
        image_path = self.output_dir / f"vlm_simple_{query_idx:03d}_{timestamp}.png"
        Image.fromarray(image).save(image_path)

        prompt = append_vlm_cot(
            f"Select waypoint for task: {task} (num_candidates={num_candidates})"
        )

        try:
            import requests

            pil_img = Image.fromarray(image)
            buffer = BytesIO()
            pil_img.save(buffer, format='PNG')
            image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

            response = requests.post(
                f"{self.vlm_url}/simple_select",
                json={"image_base64": image_base64, "task": task},
                timeout=60
            )

            if response.status_code == 200:
                result = response.json()
            else:
                # Fallback
                result = self._fallback_waypoint_selection(task)
                result = {**result, "_fallback": True, "_error": f"HTTP {response.status_code}"}

        except Exception as e:
            print(f"  [Warning] VLM query failed: {e}, using fallback")
            result = self._fallback_waypoint_selection(task)
            result = {**result, "_fallback": True, "_error": str(e)}

        # Log query
        self.vlm_queries.append({
            "timestamp": timestamp,
            "prompt": prompt,
            "response": result,
            "image_path": str(image_path),
            "endpoint": "simple_select"
        })

        # Save to JSON file
        self._save_vlm_log()

        return result

    def _fallback_waypoint_selection(self, task: str) -> Dict:
        """Rule-based fallback for waypoint selection."""
        task_lower = task.lower()
        if 'right' in task_lower:
            target = 'd3'
            pre = 'c3'
            post = 'e3'
        elif 'left' in task_lower:
            target = 'b3'
            pre = 'a3'
            post = 'c3'
        else:
            target = 'c3'
            pre = 'b3'
            post = 'd3'

        return {
            "target": target,
            "function_idx": 1,
            "pre_contact_tile": pre,
            "post_contact_tile": post
        }
