#!/usr/bin/env python3
"""
Q1 single-image runner (migrated from backup benchmark).

Workflow:
1) Launch IsaacLab
2) Load current benchmark environment (video key)
3) Sample first camera image
4) Generate 4 grasp candidates on object mask
5) Ask Q1 to VLM and print question + answer
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any

import cv2
import numpy as np
import torch


# Parse CLI args before AppLauncher import.
parser = argparse.ArgumentParser(description="Run Q1 from first sampled image")
parser.add_argument("--key", type=str, default="video_00210", help="Task key")
parser.add_argument("--vlm-url", type=str, default="http://localhost:5000", help="VLM server URL")
parser.add_argument(
    "--output",
    type=str,
    default="",
    help="Output directory (default: benchmark/output/<key>/q1_single)",
)
parser.add_argument("--no-headless", action="store_true", help="Run with GUI")
args_cli, _unknown = parser.parse_known_args()


# Project paths.
PROJECT_ROOT = Path("/home/peiqiduan/OpenReal2Sim")
BENCHMARK_ROOT = PROJECT_ROOT / "benchmark"
ISAACLAB_SRC = PROJECT_ROOT / "third_party" / "IsaacLab" / "source" / "isaaclab"
DEMO_DIR = PROJECT_ROOT / "openreal2sim" / "simulation" / "isaaclab" / "demo"

sys.path.insert(0, str(DEMO_DIR))
sys.path.insert(0, str(ISAACLAB_SRC))
sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher

app_launcher = AppLauncher({"headless": not args_cli.no_headless, "enable_cameras": True})
simulation_app = app_launcher.app

from benchmark.sim_env.envs.running_cfg import get_heuristic_config
from benchmark.sim_env.sim_env_factory_demo import make_env
from benchmark.sim_env.sim_utils_demo.demo_sim_utils import load_sim_parameters
from benchmark.utils.vlm_client import VLMClient


def _load_object_name(task_key: str) -> str:
    task_json = PROJECT_ROOT / "tasks" / task_key / "task.json"
    if not task_json.exists():
        return "object"
    try:
        data = json.loads(task_json.read_text(encoding="utf-8"))
        objs = data.get("objects", [])
        if objs and isinstance(objs[0], dict):
            return str(objs[0].get("object_name", "object"))
    except Exception:
        pass
    return "object"


def _load_task_json(task_key: str) -> Dict[str, Any]:
    task_json = PROJECT_ROOT / "tasks" / task_key / "task.json"
    if not task_json.exists():
        raise FileNotFoundError(f"task.json not found: {task_json}")
    return json.loads(task_json.read_text(encoding="utf-8"))


def _quat_wxyz_to_rotmat(quat: np.ndarray) -> np.ndarray:
    """Quaternion [w, x, y, z] -> rotation matrix."""
    w, x, y, z = quat.astype(np.float64)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def _ground_truth_from_task(task_data: Dict[str, Any]) -> Dict[str, np.ndarray]:
    traj = task_data.get("reference_trajectory", [])
    if not traj:
        raise ValueError("reference_trajectory missing in task.json")
    grasp_pose = np.array(traj[0].get("grasp_pose", []), dtype=np.float32)
    if grasp_pose.shape[0] != 7:
        raise ValueError("grasp_pose should have 7 elements [x,y,z,qw,qx,qy,qz]")
    pos = grasp_pose[:3]
    quat_wxyz = grasp_pose[3:7]
    rot = _quat_wxyz_to_rotmat(quat_wxyz)
    approach_axis = rot[:, 2]
    approach_angle_2d = math.atan2(-float(approach_axis[1]), float(approach_axis[0]))
    return {
        "position_3d": pos,
        "quat_wxyz": quat_wxyz,
        "approach_angle_2d": np.array([approach_angle_2d], dtype=np.float32),
    }


def _project_3d_to_pixel(position_3d: np.ndarray, camera_info: Dict[str, Any]) -> Tuple[int, int]:
    fx = float(camera_info["fx"])
    fy = float(camera_info["fy"])
    cx = float(camera_info["cx"])
    cy = float(camera_info["cy"])

    cam_to_world = np.array(camera_info["camera_opencv_to_world"], dtype=np.float64)
    world_to_cam = np.linalg.inv(cam_to_world)
    p_h = np.concatenate([position_3d.astype(np.float64), np.array([1.0], dtype=np.float64)], axis=0)
    p_cam = world_to_cam @ p_h
    z = float(p_cam[2])
    if z <= 1e-6:
        return int(cx), int(cy)
    u = fx * float(p_cam[0]) / z + cx
    v = fy * float(p_cam[1]) / z + cy
    return int(round(u)), int(round(v))


def _refine_gt_pixel_on_mask(gt_u: int, gt_v: int, object_mask: np.ndarray) -> Tuple[int, int]:
    """Clamp and move GT point to valid object mask area if needed."""
    h, w = object_mask.shape
    ys_xs = np.argwhere(object_mask > 0)
    if len(ys_xs) == 0:
        return int(np.clip(gt_u, 0, w - 1)), int(np.clip(gt_v, 0, h - 1))

    min_v, max_v = int(ys_xs[:, 0].min()), int(ys_xs[:, 0].max())
    min_u, max_u = int(ys_xs[:, 1].min()), int(ys_xs[:, 1].max())
    center_u = int((min_u + max_u) / 2)
    center_v = int((min_v + max_v) / 2)

    u = int(np.clip(gt_u, 0, w - 1))
    v = int(np.clip(gt_v, 0, h - 1))
    if object_mask[v, u] > 0:
        return u, v

    clamped_u = int(np.clip(gt_u, min_u, max_u))
    clamped_v = int(np.clip(gt_v, min_v, max_v))
    if object_mask[clamped_v, clamped_u] > 0:
        return clamped_u, clamped_v

    # Find nearest point on mask and move slightly inward.
    d = np.sqrt((ys_xs[:, 1] - clamped_u) ** 2 + (ys_xs[:, 0] - clamped_v) ** 2)
    nearest = ys_xs[int(np.argmin(d))]
    near_v, near_u = int(nearest[0]), int(nearest[1])
    du, dv = center_u - near_u, center_v - near_v
    norm = math.sqrt(du * du + dv * dv)
    if norm > 1e-6:
        in_u = int(round(near_u + 10.0 * du / norm))
        in_v = int(round(near_v + 10.0 * dv / norm))
        in_u = int(np.clip(in_u, 0, w - 1))
        in_v = int(np.clip(in_v, 0, h - 1))
        if object_mask[in_v, in_u] > 0:
            return in_u, in_v
    return near_u, near_v


def _get_first_frame(env, scene, device: str = "cuda:0") -> Tuple[np.ndarray, np.ndarray, object]:
    """Return (rgb, object_mask, camera)."""
    camera = scene["camera"]

    # Step frames so camera buffers are populated with a valid rendered scene.
    action_dim = int(env.action_space.shape[-1])
    zero_action = torch.zeros(env.num_envs, action_dim, device=device)
    for _ in range(12):
        env.step(zero_action)
        env.sim.render()
        time.sleep(0.01)

    rgb = camera.data.output["rgb"][0].cpu().numpy()
    if rgb.dtype in (np.float32, np.float64):
        rgb = np.clip(rgb, 0.0, 1.0)
        rgb = (rgb * 255).astype(np.uint8)
    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, axis=-1)
    elif rgb.shape[-1] == 4:
        rgb = rgb[:, :, :3]

    seg_key = None
    for k in ("instance_id_segmentation_fast", "segmask", "instance_segmentation"):
        if k in camera.data.output:
            seg_key = k
            break
    if seg_key is None:
        return rgb, np.zeros(rgb.shape[:2], dtype=np.uint8), camera

    seg = camera.data.output[seg_key][0].cpu().numpy()
    seg_2d = seg.squeeze() if seg.ndim == 3 else seg
    object_id = None

    try:
        info_list = camera.data.info if isinstance(camera.data.info, list) else list(camera.data.info.values())
        for env_info in info_list:
            if seg_key in env_info and "idToLabels" in env_info[seg_key]:
                id_to_labels = env_info[seg_key]["idToLabels"]
                for id_val, label_info in id_to_labels.items():
                    label = label_info.get("label", "") if isinstance(label_info, dict) else str(label_info)
                    label_l = label.lower()
                    if ("object_00" in label_l or "object" in label_l) and "robot" not in label_l and "background" not in label_l:
                        object_id = id_val
                        break
            if object_id is not None:
                break
    except Exception:
        object_id = None

    if object_id is None:
        unique_ids, counts = np.unique(seg_2d, return_counts=True)
        best_count = -1
        for uid, cnt in zip(unique_ids, counts):
            if int(uid) == 0:
                continue
            if int(cnt) > best_count:
                best_count = int(cnt)
                object_id = uid

    if object_id is None:
        object_mask = np.zeros(seg_2d.shape, dtype=np.uint8)
    else:
        object_mask = (seg_2d == object_id).astype(np.uint8)
    return rgb, object_mask, camera


def _generate_q1_candidates(
    object_mask: np.ndarray,
    gt_pixel: Tuple[int, int],
    gt_angle: float,
    num_candidates: int = 4,
) -> List[Dict[str, Any]]:
    """Generate 1 GT + 3 distractors, then shuffle to A/B/C/D."""
    ys_xs = np.argwhere(object_mask > 0)  # [y, x]
    h, w = object_mask.shape

    gt_u, gt_v = _refine_gt_pixel_on_mask(gt_pixel[0], gt_pixel[1], object_mask)
    candidates: List[Dict[str, Any]] = []

    # Correct candidate from GT grasp pose.
    candidates.append(
        {
            "label": None,
            "pixel_coords": (gt_u, gt_v),
            "approach_angle": float(gt_angle),
            "is_correct": True,
            "description": "Optimal grasp",
            "color": (0, 255, 0),  # green
        }
    )

    # Wrong direction: same point, opposite approach.
    candidates.append(
        {
            "label": None,
            "pixel_coords": (int(np.clip(gt_u + 15, 0, w - 1)), int(np.clip(gt_v + 10, 0, h - 1))),
            "approach_angle": float(gt_angle + np.pi),
            "is_correct": False,
            "description": "Wrong approach direction",
            "color": (0, 0, 255),  # red
        }
    )

    # Random point on object far from GT.
    if len(ys_xs) == 0:
        cx, cy = w // 2, h // 2
        rand_u, rand_v = cx, cy
    else:
        rand_u, rand_v = gt_u, gt_v
        for _ in range(60):
            idx = np.random.randint(0, len(ys_xs))
            vv, uu = int(ys_xs[idx, 0]), int(ys_xs[idx, 1])
            if math.sqrt((uu - gt_u) ** 2 + (vv - gt_v) ** 2) > 30:
                rand_u, rand_v = uu, vv
                break
    candidates.append(
        {
            "label": None,
            "pixel_coords": (rand_u, rand_v),
            "approach_angle": float(gt_angle + np.random.uniform(-0.5, 0.5)),
            "is_correct": False,
            "description": "Suboptimal grasp position",
            "color": (255, 0, 255),  # magenta
        }
    )

    # Outside object.
    if len(ys_xs) > 0:
        center_v = int(ys_xs[:, 0].mean())
        center_u = int(ys_xs[:, 1].mean())
    else:
        center_u, center_v = w // 2, h // 2
    outside_u, outside_v = center_u, center_v
    found_outside = False
    for du in (-100, -50, 50, 100):
        for dv in (-100, -50, 50, 100):
            uu = int(np.clip(center_u + du, 0, w - 1))
            vv = int(np.clip(center_v + dv, 0, h - 1))
            if object_mask[vv, uu] == 0:
                outside_u, outside_v = uu, vv
                found_outside = True
                break
        if found_outside:
            break
    candidates.append(
        {
            "label": None,
            "pixel_coords": (outside_u, outside_v),
            "approach_angle": float(np.random.uniform(0.0, 2.0 * np.pi)),
            "is_correct": False,
            "description": "Grasp outside object",
            "color": (255, 255, 0),  # cyan
        }
    )

    candidates = candidates[:num_candidates]
    np.random.shuffle(candidates)
    labels = ["A", "B", "C", "D"]
    for i, c in enumerate(candidates):
        c["label"] = labels[i]
    return candidates


def _annotate_candidates(rgb: np.ndarray, candidates: List[Dict[str, Any]]) -> np.ndarray:
    img = rgb.copy()
    for c in candidates:
        x, y = c["pixel_coords"]
        color = c["color"]
        angle = float(c["approach_angle"])
        label = c["label"]

        # Draw approach arrow.
        arrow_len = 50
        end_x = int(round(x + arrow_len * math.cos(angle)))
        end_y = int(round(y - arrow_len * math.sin(angle)))
        cv2.arrowedLine(img, (x, y), (end_x, end_y), color, 4, tipLength=0.3)

        # Draw gripper opening arc (semi-circle).
        cv2.ellipse(
            img,
            (x, y),
            (25, 25),
            math.degrees(-angle),
            -60,
            60,
            color,
            4,
        )
        cv2.circle(img, (x, y), 5, color, -1)
        cv2.putText(img, label, (x + 14, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return img


def _parse_choice(response: str) -> Tuple[str, int]:
    labels = ["A", "B", "C", "D"]
    m = re.search(r"Answer:\s*([A-Da-d])", response)
    if m:
        label = m.group(1).upper()
        return label, labels.index(label)
    # Prefer standalone option letters, and choose the last one.
    hits = re.findall(r"\b([A-Da-d])\b", response)
    if hits:
        label = hits[-1].upper()
        return label, labels.index(label)
    return "A", 0


def main() -> int:
    print("=" * 70)
    print(f"Q1 single-image test for {args_cli.key}")
    print("=" * 70)

    output_dir = Path(args_cli.output) if args_cli.output else (BENCHMARK_ROOT / "output" / args_cli.key / "q1_single")
    output_dir.mkdir(parents=True, exist_ok=True)
    task_data = _load_task_json(args_cli.key)

    # Setup environment.
    _heuristic_cfg = get_heuristic_config(args_cli.key)
    sim_cfgs = load_sim_parameters(PROJECT_ROOT, args_cli.key)
    sim_cfgs["scene_cfg"] = sim_cfgs.get("scene", {})
    env, _ = make_env(cfgs=sim_cfgs, num_envs=1, device="cuda:0")

    try:
        scene = env.scene
        sim = env.sim

        # Reset once before sampling first frame.
        env.reset()
        for _ in range(6):
            sim.render()
            time.sleep(0.01)

        rgb, object_mask, _camera = _get_first_frame(env, scene, device="cuda:0")
        gt = _ground_truth_from_task(task_data)
        gt_pixel = _project_3d_to_pixel(gt["position_3d"], task_data["camera_info"])
        gt_angle = float(gt["approach_angle_2d"][0])

        candidates = _generate_q1_candidates(object_mask, gt_pixel, gt_angle, 4)
        annotated = _annotate_candidates(rgb, candidates)

        object_name = _load_object_name(args_cli.key)
        question = f"Which grasp pose should the robot use to pick up the {object_name}?"

        candidate_lines = [f"{c['label']}. {c['description']}" for c in candidates]
        prompt = f"""Question: {question}

Candidates:
{candidate_lines[0]}
{candidate_lines[1]}
{candidate_lines[2]}
{candidate_lines[3]}

Please provide your answer as a single letter (A, B, C, or D).

Answer:"""

        vlm = VLMClient(args_cli.vlm_url)
        response = vlm.query(annotated, prompt, timeout=120)
        selected_label, selected_idx = _parse_choice(response)

        rgb_path = output_dir / "q1_first_frame.png"
        ann_path = output_dir / "q1_first_frame_annotated.png"
        json_path = output_dir / "q1_result.json"
        cv2.imwrite(str(rgb_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(ann_path), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

        payload = {
            "task_key": args_cli.key,
            "question_text": question,
            "prompt": prompt,
            "vlm_response": response,
            "selected_label": selected_label,
            "selected_idx": selected_idx,
            "ground_truth_pixel": [gt_pixel[0], gt_pixel[1]],
            "ground_truth_angle_2d": gt_angle,
            "candidates": candidates,
            "rgb_path": str(rgb_path),
            "annotated_path": str(ann_path),
        }
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        print("\nQUESTION:")
        print(question)
        print("\nANSWER:")
        print(response)
        print(f"\nParsed choice: {selected_label} (idx={selected_idx})")
        print(f"\nSaved result: {json_path}")
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    try:
        code = main()
    finally:
        simulation_app.close()
    sys.exit(code)
