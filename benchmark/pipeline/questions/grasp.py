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
    # z = approach (top-down, ~vertical), so it carries no useful in-plane
    # direction. The gripper *opening* orientation is the finger-closing axis
    # (Franka hand y-axis) — that is what the gripper-bar icon should align with.
    return {
        "position_3d": pos,
        "quat_wxyz": quat_wxyz,
        "approach_axis_world": rot[:, 2].astype(np.float32),
        "jaw_axis_world": rot[:, 1].astype(np.float32),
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


def grasp_arrow_end_pixel(
    u: int,
    v: int,
    angle: float,
    depth: Optional[np.ndarray],
    camera_info: Dict[str, Any],
    length_m: float = 0.05,
    fallback_px: int = 34,
) -> list:
    """End pixel of the grasp-direction arrow for a candidate.

    Unprojects (u,v) via depth to world, steps ``length_m`` along the in-plane
    approach direction (cos a, -sin a, 0), then reprojects with the same camera
    convention as ``project_3d_to_pixel``. Falls back to a fixed image-space
    arrow when depth is unavailable, so an arrow is always drawn.
    """
    fb = [int(round(u + fallback_px * math.cos(angle))),
          int(round(v - fallback_px * math.sin(angle)))]
    try:
        if depth is None:
            return fb
        d = np.asarray(depth)
        h, w = d.shape[:2]
        uu = int(np.clip(u, 0, w - 1))
        vv = int(np.clip(v, 0, h - 1))
        z = float(d[vv, uu])
        if not np.isfinite(z) or z <= 1e-3:
            return fb
        fx = float(camera_info["fx"]); fy = float(camera_info["fy"])
        cx = float(camera_info["cx"]); cy = float(camera_info["cy"])
        cam_to_world = np.array(camera_info["camera_opencv_to_world"], dtype=np.float64)
        x_cam = (uu - cx) * z / fx
        y_cam = (vv - cy) * z / fy
        p_world = (cam_to_world @ np.array([x_cam, y_cam, z, 1.0]))[:3]
        d_world = np.array([math.cos(angle), -math.sin(angle), 0.0], dtype=np.float64)
        p2 = (p_world + length_m * d_world).astype(np.float32)
        eu, ev = project_3d_to_pixel(p2, camera_info)
        if not (np.isfinite(eu) and np.isfinite(ev)):
            return fb
        return [int(eu), int(ev)]
    except Exception:  # noqa: BLE001
        return fb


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


def _find_off_object_pixels(
    object_mask: np.ndarray, rng: np.random.Generator, n: int = 2
) -> List[Tuple[int, int]]:
    """Up to ``n`` distinct off-object pixels, on different sides of the object."""
    h, w = object_mask.shape
    ys, xs = np.where(object_mask > 0)
    if len(xs) == 0:
        return [(w // 4, h // 4), (3 * w // 4, h // 4)][:n]
    c_u = int(float(xs.mean()))
    c_v = int(float(ys.mean()))
    u0, u1 = int(xs.min()), int(xs.max())
    v0, v1 = int(ys.min()), int(ys.max())
    # Just off the object (a bit outside the bbox) on each side — visibly missing
    # the object, without flinging the marker far across the table.
    off = 38
    sides = [
        (u1 - u0 + off, 0),
        (-(u1 - u0 + off), 0),
        (0, v1 - v0 + off),
        (0, -(v1 - v0 + off)),
    ]
    order = list(range(len(sides)))
    rng.shuffle(order)
    out: List[Tuple[int, int]] = []
    for i in order:
        du, dv = sides[i]
        u = int(np.clip(c_u + du, 0, w - 1))
        v = int(np.clip(c_v + dv, 0, h - 1))
        if object_mask[v, u] == 0 and (u, v) not in out:
            out.append((u, v))
        if len(out) >= n:
            return out
    # Fallback: random off-object pixels.
    for _ in range(600):
        if len(out) >= n:
            break
        u, v = int(rng.integers(0, w)), int(rng.integers(0, h))
        if object_mask[v, u] == 0 and (u, v) not in out:
            out.append((u, v))
    while len(out) < n:
        out.append((int(np.clip(u1 + 45, 0, w - 1)), c_v))
    return out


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
    rng: np.random.Generator,
) -> List[Dict[str, Any]]:
    """
    1 GT + 3 distractors, then caller shuffles to A–D.

    ``jaw_rot`` is the gripper-opening rotation *relative to* the GT jaw axis
    (radians, image plane). The caller turns it into an absolute on-screen bar
    direction. Distractors are wrong by position (off / edge) or orientation
    (moderately rotated), tuned to be clearly-but-not-trivially wrong.
    """
    m = (object_mask > 0).astype(np.uint8)
    h, w = m.shape
    # 2 on the object (GT + one rotated), 2 clearly off the object. Keeps small
    # objects uncluttered: the two off-object grasps are easy to reject, leaving a
    # fair GT-vs-rotated orientation judgement.
    cands: List[Dict[str, Any]] = [
        {"key": "gt", "u": int(gt_u), "v": int(gt_v), "jaw_rot": 0.0, "is_correct": True},
    ]
    # On the object, rotated opening (~60-77deg) — clearly cross-axis but not the
    # trivial full 90deg.
    u_in, v_in = _find_on_object_pixel_apart(m, gt_u, gt_v, rng, min_dist=18.0)
    rot = float(rng.uniform(1.05, 1.35)) * (1.0 if rng.random() < 0.5 else -1.0)
    cands.append(
        {"key": "on_object_rotated", "u": int(u_in), "v": int(v_in), "jaw_rot": rot, "is_correct": False}
    )
    # Two off the object (different sides), correct orientation — wrong by position.
    offs = _find_off_object_pixels(m, rng, n=2)
    for idx, (u_off, v_off) in enumerate(offs[:2]):
        cands.append(
            {"key": f"off_object_{idx}", "u": int(u_off), "v": int(v_off),
             "jaw_rot": 0.0, "is_correct": False}
        )
    return cands


def _wrap_pi(a: float) -> float:
    return float((a + math.pi) % (2 * math.pi) - math.pi)


def object_name_from_task_config(task_key: str, task_config: Dict[str, Any]) -> str:
    """Name of the *manipulated* object (matched by ``manipulated_oid``).

    Falls back to the first object only if the manipulated id can't be resolved,
    so Q1/Q3 prompts name the same object the sim actually grasps.
    """
    _ = task_key
    objs = task_config.get("objects", [])
    moid = str(task_config.get("manipulated_oid", "")).strip()
    if moid:
        for o in objs:
            if isinstance(o, dict) and str(o.get("object_id")) == moid:
                name = o.get("object_name")
                if name:
                    return str(name)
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

    # Warm up the RTX + instance-segmentation render so every object (incl. the
    # manipulated one) is actually segmented before Q1 reads the camera. The
    # pre-grasp scene is at rest, so these steps don't change the object pose;
    # without this the seg buffer can be stale and the manipulated object's mask
    # comes back empty (then the wrong object / region is used).
    manip = getattr(pipeline, "manip", None)
    if manip is not None:
        try:
            for _ in range(4):
                manip.step()
        except Exception:  # noqa: BLE001
            pass

    # Prefer the pre-captured clean frame (robot teleported away) so Q1 sees
    # the object without occlusion. Fall back to live camera if not available.
    q1_rgb = getattr(pipeline, "q1_rgb", None)
    q1_seg = getattr(pipeline, "q1_segmask", None)
    if q1_rgb is not None and q1_seg is not None:
        rgb = q1_rgb
        seg = q1_seg
    else:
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

    cam_info = task_config["camera_info"]
    gt_u0, gt_v0 = project_3d_to_pixel(gt["position_3d"], cam_info)
    gt_u, gt_v = refine_gt_pixel_on_mask(gt_u0, gt_v0, object_mask)

    # GT gripper-opening direction on screen: project the finger-closing (jaw)
    # axis. (The approach axis is ~vertical for top-down grasps and carries no
    # in-plane direction.)
    jaw_w = np.asarray(gt["jaw_axis_world"], dtype=np.float32)
    e_u, e_v = project_3d_to_pixel((gt["position_3d"] + 0.04 * jaw_w).astype(np.float32), cam_info)
    gt_jaw_angle = math.atan2(float(e_v - gt_v0), float(e_u - gt_u0))

    cands = build_grasp_mcq_from_gt(object_mask, gt_u, gt_v, rng)
    order = np.arange(4)
    rng.shuffle(order)
    shuffled: List[Dict[str, Any]] = [cands[i] for i in order.tolist()]

    # Choices are colors (gripper icons), not letters.
    from benchmark.pipeline.visualizer_mixin import GRASP_CHOICE_COLORS
    labels = tuple(n for n, _ in GRASP_CHOICE_COLORS)[:4]
    for i, c in enumerate(shuffled):
        c["label"] = labels[i]

    bar_len = 22
    pipeline_cands: List[Dict[str, Any]] = []
    for c in shuffled:
        theta = gt_jaw_angle + float(c["jaw_rot"])  # on-screen gripper-bar angle
        u, v = int(c["u"]), int(c["v"])
        bar_end = [int(round(u + bar_len * math.cos(theta))),
                   int(round(v + bar_len * math.sin(theta)))]
        pipeline_cands.append({"position": [u, v], "bar_end": bar_end})
    oname = pipeline.get_object_map().get("manipulated_name") or object_name_from_task_config(key, task_config)
    qtext = f"Which grasp pose should the robot use to pick up the {oname}?"
    res = pipeline.ask_grasp_question(pipeline_cands, question_text=qtext)
    correct = next(c for c in shuffled if c["is_correct"])
    is_ok = res.get("selected_label") == correct["label"]
    annotated = res.pop("_annotated_rgb", None)
    prompt_text = res.pop("_prompt_text", "")
    res.pop("_question_text", None)
    if pipeline.question_history:
        pipeline.question_history[-1].update(
            {
                "floating": True,
                "ground_truth_label": correct["label"],
                "vlm_matches_gt": is_ok,
                "internal_order": shuffled,
            }
        )
    if annotated is not None:
        from benchmark.pipeline.questions.qa_overlay import stamp_qa

        review = stamp_qa(
            annotated,
            qtext,
            correct["label"],
            res.get("selected_label", "?"),
            ok=is_ok,
            prompt_full=prompt_text,
        )
        pipeline._save_image(review, f"grasp_selection_{pipeline.current_step}_review")
    print(
        f"    [INFO] Q1: VLM {res.get('selected_label')} "
        f"vs GT {correct['label']} -> {'ok' if is_ok else 'mismatch'}"
    )
    return True
