"""
Unified VLM Client for Benchmark System

Provides a unified interface for communicating with various VLM servers.
"""

import base64
import json
from typing import Dict, Any, Optional
from io import BytesIO
from PIL import Image
import numpy as np


class VLMClient:
    """Unified client for VLM server communication."""

    def __init__(self, server_url: str = "http://localhost:5000"):
        """
        Initialize VLM client.

        Args:
            server_url: URL of the VLM server
        """
        self.server_url = server_url
        self._check_connection()

    def _check_connection(self) -> None:
        """Check if server is available."""
        try:
            import requests
            resp = requests.get(f"{self.server_url}/health", timeout=5)
            if resp.status_code == 200:
                print(f"[VLMClient] Connected to server: {resp.json()}")
            else:
                print(f"[VLMClient] Warning: server returned {resp.status_code}")
        except Exception as e:
            print(f"[VLMClient] Warning: Could not connect to server: {e}")

    def query(
        self,
        image,
        prompt: str,
        timeout: int = 60,
    ) -> str:
        """
        Send image(s) and prompt to VLM server.

        Args:
            image: RGB numpy array, or sequence of arrays for multi-image queries
            prompt: Text prompt
            timeout: Request timeout in seconds

        Returns:
            VLM response text
        """
        import requests

        def _to_b64(arr) -> str:
            pil_img = Image.fromarray(np.asarray(arr, dtype=np.uint8))
            buffer = BytesIO()
            pil_img.save(buffer, format='PNG')
            return base64.b64encode(buffer.getvalue()).decode('utf-8')

        if isinstance(image, str):
            with open(image, 'rb') as f:
                images_base64 = [base64.b64encode(f.read()).decode('utf-8')]
        elif isinstance(image, np.ndarray):
            images_base64 = [_to_b64(image)]
        else:
            images_base64 = [_to_b64(item) for item in image]

        payload: dict = {"prompt": prompt}
        if len(images_base64) == 1:
            payload["image_base64"] = images_base64[0]
        else:
            payload["images_base64"] = images_base64
            payload["image_base64"] = images_base64[0]

        response = requests.post(
            f"{self.server_url}/query",
            json=payload,
            timeout=timeout
        )

        if response.status_code == 200:
            return response.json().get("response", "")
        else:
            raise Exception(f"VLM server error: {response.status_code}")

    def simple_select(
        self,
        image,
        task: str,
        num_candidates: int = 8,
        timeout: int = 60
    ) -> Dict[str, Any]:
        """
        Simple waypoint selection using VLM.

        Args:
            image: RGB image as numpy array
            task: Task description (e.g., "Place to the right")
            num_candidates: Number of candidates shown
            timeout: Request timeout

        Returns:
            Dict with target, function_idx, pre_contact_tile, post_contact_tile
        """
        import requests

        # Convert to base64
        pil_img = Image.fromarray(image)
        buffer = BytesIO()
        pil_img.save(buffer, format='PNG')
        image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

        # Send request
        response = requests.post(
            f"{self.server_url}/simple_select",
            json={"image_base64": image_base64, "task": task},
            timeout=timeout
        )

        if response.status_code == 200:
            return response.json()
        else:
            # Return fallback
            return self._fallback_selection(task)

    def _fallback_selection(self, task: str) -> Dict[str, Any]:
        """Rule-based fallback for waypoint selection."""
        task_lower = task.lower()
        if 'right' in task_lower:
            return {
                "target": "d3",
                "function_idx": 1,
                "pre_contact_tile": "c3",
                "post_contact_tile": "e3"
            }
        elif 'left' in task_lower:
            return {
                "target": "b3",
                "function_idx": 1,
                "pre_contact_tile": "a3",
                "post_contact_tile": "c3"
            }
        else:
            return {
                "target": "c3",
                "function_idx": 1,
                "pre_contact_tile": "b3",
                "post_contact_tile": "d3"
            }
