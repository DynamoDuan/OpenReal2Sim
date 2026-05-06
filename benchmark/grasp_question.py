"""
Grasp selection question: VLM multiple-choice over candidate grasp poses.

Ground truth comes from task.json; three structured distractors are generated:
1) Off-object but same approach direction as GT
2) On-object with approach angle rotated (wrong)
3) Near object edge with approach opposite to GT
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def _quat_wxyz_to_rotmat(quat: np.ndarray) -> np.ndarray:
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


def ground_truth_from_task(task_data: Dict[str, Any]) -> Dict[str, np.ndarray]:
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


def project_3d_to_pixel(position_3d: np.ndarray, camera_info: Dict[str, Any]) -> Tuple[int, int]:
    fx = float(camera_info["fx"])
    fy = float(camera_info["fy"])
    cx = float(camera_info["cx"])
    cy = float(camera_info["cy"])
    cam_to_world = np.array(camera_info["camera_opencv_to_world"], dtype=np.float64)
    world_to_cam = np.linalg.inv(cam_to_world)
    p_h = np.concatenate(
        [position_3d.astype(np.float64), np.array([1.0], dtype=np.float64)], axis=0
    )
    p_cam = world_to_cam @ p_h
    z = float(p_cam[2])
    if z <= 1e-6:
        return int(cx), int(cy)
    u = fx * float(p_cam[0]) / z + cx
    v = fy * float(p_cam[1]) / z + cy
    return int(round(u)), int(round(v))


def refine_gt_pixel_on_mask(gt_u: int, gt_v: int, object_mask: np.ndarray) -> Tuple[int, int]:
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


def _find_off_object_pixel(object_mask: np.ndarray, rng: np.random.Generator) -> Tuple[int, int]:
    h, w = object_mask.shape
    ys, xs = np.where(object_mask > 0)
    if len(xs) == 0:
        return w // 4, h // 4
    c_u = int(float(xs.mean()))
    c_v = int(float(ys.mean()))
    u0, u1 = int(xs.min()), int(xs.max())
    v0, v1 = int(ys.min()), int(ys.max())
    # Prefer pixels outside the tight bbox, still “near” the object for a meaningful arrow.
    candidates: List[Tuple[int, int]] = []
    for du, dv in (
        (u1 - u0 + 30, 0),
        (-(u1 - u0 + 30), 0),
        (0, v1 - v0 + 30),
        (0, -(v1 - v0 + 30)),
    ):
        u = int(np.clip(c_u + du, 0, w - 1))
        v = int(np.clip(c_v + dv, 0, h - 1))
        if object_mask[v, u] == 0:
            candidates.append((u, v))
    if candidates:
        return candidates[int(rng.integers(0, len(candidates)))]
    for _ in range(400):
        u, v = int(rng.integers(0, w)), int(rng.integers(0, h))
        if object_mask[v, u] == 0:
            return u, v
    return int(np.clip(u1 + 20, 0, w - 1)), c_v


def _find_on_object_pixel_apart(
    object_mask: np.ndarray,
    gt_u: int,
    gt_v: int,
    rng: np.random.Generator,
    min_dist: float = 28.0,
) -> Tuple[int, int]:
    ys_xs = np.argwhere(object_mask > 0)
    if len(ys_xs) < 2:
        return gt_u, gt_v
    for _ in range(120):
        idx = int(rng.integers(0, len(ys_xs)))
        y, x = int(ys_xs[idx, 0]), int(ys_xs[idx, 1])
        if math.hypot(x - gt_u, y - gt_v) >= min_dist:
            return x, y
    return int(ys_xs[0, 1]), int(ys_xs[0, 0])


def _find_edge_pixel(object_mask: np.ndarray, rng: np.random.Generator) -> Optional[Tuple[int, int]]:
    m = (object_mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) < 1:
        return None
    idx = int(rng.integers(0, len(cnt)))
    x, y = int(cnt[idx][0][0]), int(cnt[idx][0][1])
    return x, y


def build_grasp_mcq_from_gt(
    object_mask: np.ndarray,
    gt_u: int,
    gt_v: int,
    gt_angle: float,
    rng: np.random.Generator,
) -> List[Dict[str, Any]]:
    """
    1 GT + 3 distractors, then caller shuffles to A–D.
    """
    m = (object_mask > 0).astype(np.uint8)
    h, w = m.shape
    cands: List[Dict[str, Any]] = [
        {
            "key": "gt",
            "u": int(gt_u),
            "v": int(gt_v),
            "angle": float(gt_angle),
            "is_correct": True,
            "description": "Grasp from task (reference)",
        }
    ]
    u_off, v_off = _find_off_object_pixel(m, rng)
    cands.append(
        {
            "key": "off_object_same_dir",
            "u": int(u_off),
            "v": int(v_off),
            "angle": float(gt_angle),
            "is_correct": False,
            "description": "Off object; approach direction same as reference",
        }
    )
    u_in, v_in = _find_on_object_pixel_apart(m, gt_u, gt_v, rng, min_dist=28.0)
    rot = float(rng.uniform(0.45, 1.05))
    cands.append(
        {
            "key": "on_object_rotated",
            "u": int(u_in),
            "v": int(v_in),
            "angle": float(gt_angle + rot),
            "is_correct": False,
            "description": "On object; approach direction rotated from reference",
        }
    )
    edge = _find_edge_pixel(m, rng)
    if edge is not None:
        u_e, v_e = edge
    else:
        u_e, v_e = int(gt_u), int(gt_v)
    cands.append(
        {
            "key": "edge_opposite",
            "u": int(np.clip(u_e, 0, w - 1)),
            "v": int(np.clip(v_e, 0, h - 1)),
            "angle": float(_wrap_pi(gt_angle + math.pi)),
            "is_correct": False,
            "description": "Near object edge; approach opposite to reference",
        }
    )
    return cands


def _wrap_pi(a: float) -> float:
    return float((a + math.pi) % (2 * math.pi) - math.pi)


def object_name_from_task_config(task_key: str, task_config: Dict[str, Any]) -> str:
    _ = task_key
    objs = task_config.get("objects", [])
    if objs and isinstance(objs[0], dict):
        return str(objs[0].get("object_name", "object"))
    return "object"


def run_grasp_question(
    pipeline: Any,
    task_config: Dict[str, Any],
    key: str,
    rng: np.random.Generator,
) -> bool:
    """
    Ask Q1 (grasp MCQ) *before* heuristic grasp. Appends to ``pipeline.question_history`` and
    enriches the last entry with ``floating`` and GT match flags.

    Returns True if Q1 ran, False if skipped (missing data).
    """
    if "camera_info" not in task_config:
        print("    [INFO] Q1 skipped: no camera_info in task config")
        return False
    try:
        gt = ground_truth_from_task(task_config)
    except Exception as e:  # noqa: BLE001
        print(f"    [INFO] Q1 skipped: {e}")
        return False

    cam = pipeline.get_camera_data()
    rgb = cam.get("rgb")
    seg = cam.get("segmask")
    if rgb is None or seg is None or not isinstance(seg, np.ndarray):
        print("    [INFO] Q1 skipped: no rgb/segmask from camera")
        return False
    if seg.ndim == 3:
        seg = np.squeeze(seg, axis=-1) if seg.shape[-1] == 1 else seg[:, :, 0]
    object_mask = (seg > 0).astype(np.uint8)
    if int(object_mask.max()) == 0:
        print("    [INFO] Q1 skipped: empty object mask")
        return False

    gt_u0, gt_v0 = project_3d_to_pixel(gt["position_3d"], task_config["camera_info"])
    gt_u, gt_v = refine_gt_pixel_on_mask(gt_u0, gt_v0, object_mask)
    gt_angle = float(gt["approach_angle_2d"][0])

    cands = build_grasp_mcq_from_gt(object_mask, gt_u, gt_v, gt_angle, rng)
    order = np.arange(4)
    rng.shuffle(order)
    shuffled: List[Dict[str, Any]] = [cands[i] for i in order.tolist()]
    labels = ("A", "B", "C", "D")
    for i, c in enumerate(shuffled):
        c["label"] = labels[i]

    pipeline_cands: List[Dict[str, Any]] = [
        {"position": [int(c["u"]), int(c["v"])], "description": c["description"]} for c in shuffled
    ]
    oname = object_name_from_task_config(key, task_config)
    qtext = f"Which grasp pose should the robot use to pick up the {oname}?"
    res = pipeline.ask_grasp_question(pipeline_cands, question_text=qtext)
    correct = next(c for c in shuffled if c["is_correct"])
    is_ok = res.get("selected_label") == correct["label"]
    if pipeline.question_history:
        pipeline.question_history[-1].update(
            {
                "floating": True,
                "ground_truth_label": correct["label"],
                "vlm_matches_gt": is_ok,
                "internal_order": shuffled,
            }
        )
    print(
        f"    [INFO] Q1 (floating): VLM {res.get('selected_label')} "
        f"vs GT {correct['label']} -> {'ok' if is_ok else 'mismatch'}"
    )
    return True
