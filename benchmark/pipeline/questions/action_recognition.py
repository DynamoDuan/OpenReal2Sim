"""
Action recognition Q4: arrow-based direction MCQ.

Shows a side-by-side pair (before | after).
On the BEFORE frame, four arrows are drawn from the projected gripper-tip
position, all starting from the same point.  One arrow matches the actual
direction of gripper-tip motion (GT = projected before→after vector).
The other three are distractors at 90 / 180 / 270 degree offsets.

GT is determined purely geometrically — no text heuristics.
"""

from __future__ import annotations

import random
import re
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

def _grasp_gen_franka_gripper_depth_m() -> float:
    """GraspGen ``get_gripper_depth('franka_panda')`` — base link → tool TCP."""
    try:
        import sys
        from pathlib import Path

        gg_root = Path(__file__).resolve().parents[3] / "third_party" / "GraspGen"
        gg_str = str(gg_root)
        if gg_str not in sys.path:
            sys.path.insert(0, gg_str)
        from grasp_gen.robot import get_gripper_depth

        return float(get_gripper_depth("franka_panda"))
    except Exception:  # noqa: BLE001
        return 0.10527314


# Franka URDF / GraspGen franka_panda.py: finger joint from hand along local +Z.
FRANKA_FINGER_JOINT_OFFSET_M = 0.0584
# GraspGen gripper depth (panda_hand → TCP), loaded from grasp_gen.robot.
FRANKA_GRIPPER_TIP_OFFSET_M = _grasp_gen_franka_gripper_depth_m()
# Tip extent from sim finger-body origin along approach axis.
FRANKA_FINGER_LINK_TIP_EXTENT_M = FRANKA_GRIPPER_TIP_OFFSET_M - FRANKA_FINGER_JOINT_OFFSET_M
# Legacy alias (finger joint — not the visual fingertip pad).
FRANKA_FINGER_BASE_OFFSET_M = FRANKA_FINGER_JOINT_OFFSET_M


# ── gripper-tip helpers ──────────────────────────────────────────────────────

def _approach_axis_world(quat_wxyz: np.ndarray) -> np.ndarray:
    """EE local +Z in world frame (same as grasp_approach_axis_batch / transform_utils)."""
    import transforms3d

    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    R = transforms3d.quaternions.quat2mat(q)
    axis = R[:, 2]
    n = float(np.linalg.norm(axis))
    return axis / (n + 1e-12)


def _rotation_world(quat_wxyz: np.ndarray) -> np.ndarray:
    import transforms3d

    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    return transforms3d.quaternions.quat2mat(q)


def _gripper_tip_from_ee(
    ee_pos: np.ndarray,
    ee_quat: np.ndarray,
    *,
    offset_m: float = FRANKA_GRIPPER_TIP_OFFSET_M,
) -> np.ndarray:
    """Gripper fingertip pad: EEF + approach_axis * offset (URDF + finger mesh)."""
    pos = np.asarray(ee_pos, dtype=np.float64).reshape(3)
    quat = np.asarray(ee_quat, dtype=np.float64).reshape(4)
    return pos + _approach_axis_world(quat) * float(offset_m)


def _tip_spec_for_label(label: str) -> Optional[tuple[int, float, float]]:
    """Map experiment label -> (axis_col, sign, offset_m). None for sim-only labels."""
    d = FRANKA_FINGER_JOINT_OFFSET_M
    d_tip = FRANKA_GRIPPER_TIP_OFFSET_M
    table: dict[str, tuple[int, float, float]] = {
        "0": (2, 0.0, 0.0),
        "Xp": (0, 1.0, d), "Xm": (0, -1.0, d),
        "Yp": (1, 1.0, d), "Ym": (1, -1.0, d),
        "Zp": (2, 1.0, d), "Zm": (2, -1.0, d),
        "Z105": (2, 1.0, FRANKA_GRIPPER_TIP_OFFSET_M),
        "Z112": (2, 1.0, 0.112249),
        "Z107": (2, 1.0, 0.107),
        "Z150": (2, 1.0, 0.150),
        "Z103": (2, 1.0, 0.1034),
        "Z165": (2, 1.0, 0.1654),
    }
    return table.get(label)


def _mask_visibility_stats(
    pipeline: Any,
    cam_data: Optional[dict] = None,
) -> Tuple[float, bool, Optional[np.ndarray]]:
    """Return (robot_mask_area_fraction, object_segmask_has_pixels, robot_mask HxW)."""
    try:
        cam = cam_data if cam_data is not None else pipeline.get_camera_data()
        h, w = cam["rgb"].shape[:2]
        robot = np.asarray(cam.get("robot_mask", 0))
        obj = np.asarray(cam.get("segmask", 0))
        robot_frac = float(np.count_nonzero(robot)) / float(max(h * w, 1))
        obj_visible = int(np.count_nonzero(obj)) > 0
        robot_mask = np.asarray(robot, dtype=np.uint8).copy() if robot is not None else None
        if robot_mask is not None and robot_mask.shape[:2] != (h, w):
            robot_mask = cv2.resize(robot_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        return robot_frac, obj_visible, robot_mask
    except Exception:  # noqa: BLE001
        return 0.0, True, None


def _uv_on_robot_mask(
    uv: np.ndarray,
    robot_mask: Optional[np.ndarray],
    *,
    dilate_px: int = 0,
) -> Optional[bool]:
    """True if anchor pixel lies on robot mask; False if off-mask/OOB; None if no mask."""
    if robot_mask is None:
        return None
    mask = np.asarray(robot_mask, dtype=np.uint8)
    if mask.ndim != 2 or mask.size == 0:
        return False
    if dilate_px > 0:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1)
        )
        mask = cv2.dilate(mask, k)
    h, w = mask.shape[:2]
    u = int(round(float(uv[0])))
    v = int(round(float(uv[1])))
    if u < 0 or u >= w or v < 0 or v >= h:
        return False
    return bool(mask[v, u] > 0)


def _is_robot_dominated_no_object(robot_mask_frac: float, object_visible: bool) -> bool:
    """Skip frame: robot covers >50% image and manipulated object mask is empty."""
    return robot_mask_frac > 0.5 and not object_visible


def _get_grasptarget_world(pipeline: Any) -> Optional[np.ndarray]:
    try:
        names = [str(n) for n in pipeline.robot.body_names]
        gi = next((i for i, n in enumerate(names) if "grasptarget" in n.lower()), None)
        if gi is not None:
            return (
                pipeline.robot.data.body_state_w[0, gi, :3].cpu().numpy().astype(np.float64)
            )
    except Exception:  # noqa: BLE001
        pass
    return None


def _get_finger_bodies_world(pipeline: Any) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Return (left_pos, right_pos) of the two finger body origins in world frame.
    Returns None if the finger bodies cannot be located.
    """
    try:
        bsw = pipeline.robot.data.body_state_w
        names = [str(n) for n in pipeline.robot.body_names]
        li = next((i for i, n in enumerate(names) if "leftfinger" in n.lower()), None)
        ri = next((i for i, n in enumerate(names) if "rightfinger" in n.lower()), None)
        if li is not None and ri is not None:
            lp = bsw[0, li, :3].cpu().numpy().astype(np.float64)
            rp = bsw[0, ri, :3].cpu().numpy().astype(np.float64)
            return lp, rp
    except Exception:  # noqa: BLE001
        pass
    return None


def _get_gripper_midpoint_pixel(pipeline: Any) -> Optional[np.ndarray]:
    """
    Project the visual gripper-tip anchor to pixel space.

    Uses the same 3D point as ``_get_fingertip_world`` so before/after frames
    stay consistent.
    """
    tip = _get_fingertip_world(pipeline)
    if tip is None:
        return None
    return _project_to_pixel(pipeline, tip)


def _get_fingertip_world(pipeline: Any) -> Optional[np.ndarray]:
    """World-frame gripper fingertip pad (between fingers, at pad depth).

    Prefer sim finger-body midpoint + link tip extent along approach axis; fall
    back to ``EEF + approach * (0.0584 + 0.0538)`` from URDF + finger mesh.
    """
    try:
        ee_pos, ee_quat = pipeline.get_ee_pose()
        ee_pos = np.asarray(ee_pos, dtype=np.float64).reshape(3)
        quat = np.asarray(ee_quat, dtype=np.float64).reshape(4)
        pair = _get_finger_bodies_world(pipeline)
        if pair is not None:
            mid = (pair[0] + pair[1]) * 0.5
            return mid + _approach_axis_world(quat) * FRANKA_FINGER_LINK_TIP_EXTENT_M
        return _gripper_tip_from_ee(ee_pos, quat)
    except Exception:  # noqa: BLE001
        return None


def _tip_anchor_candidates(
    ee: np.ndarray,
    quat: np.ndarray,
    *,
    pipeline: Any = None,
    include_sim_bodies: bool = False,
) -> list[tuple[str, str, np.ndarray]]:
    """Return [(short_label, description, world_xyz), ...] for axis experiments."""
    ee = np.asarray(ee, dtype=np.float64).reshape(3)
    R = _rotation_world(quat)
    d = FRANKA_FINGER_JOINT_OFFSET_M
    d_tip = FRANKA_GRIPPER_TIP_OFFSET_M
    cands: list[tuple[str, str, np.ndarray]] = [
        ("0", "EE center", ee.copy()),
        ("Xp", f"EE + X * {d}", ee + R[:, 0] * d),
        ("Xm", f"EE - X * {d}", ee - R[:, 0] * d),
        ("Yp", f"EE + Y * {d}", ee + R[:, 1] * d),
        ("Ym", f"EE - Y * {d}", ee - R[:, 1] * d),
        ("Zp", f"EE + Z * {d}  [finger joint]", ee + R[:, 2] * d),
        ("Zm", f"EE - Z * {d}", ee - R[:, 2] * d),
        ("Z105", f"EE + Z * {FRANKA_GRIPPER_TIP_OFFSET_M:.4f}  [GraspGen TCP]", ee + R[:, 2] * FRANKA_GRIPPER_TIP_OFFSET_M),
        ("Z112", f"EE + Z * 0.1122  [mesh max]", ee + R[:, 2] * 0.112249),
        ("Z107", "EE + Z * 0.107  [IK offset]", ee + R[:, 2] * 0.107),
        ("Z150", "EE + Z * 0.150  [MuJoCo TCP]", ee + R[:, 2] * 0.150),
        ("Z103", "EE + Z * 0.1034", ee + R[:, 2] * 0.1034),
        ("Z165", "EE + Z * 0.1654  [0.107+0.0584]", ee + R[:, 2] * 0.1654),
    ]
    if include_sim_bodies and pipeline is not None:
        pair = _get_finger_bodies_world(pipeline)
        if pair is not None:
            cands.append(("Fm", "finger midpoint (sim)", (pair[0] + pair[1]) / 2.0))
            cands.append(("Fl", "left finger body (sim)", pair[0]))
            cands.append(("Fr", "right finger body (sim)", pair[1]))
        gt = _get_grasptarget_world(pipeline)
        if gt is not None:
            cands.append(("GT", "grasptarget body (sim)", gt))
    return cands


def _annotate_records_on_mask(
    records: list[dict],
    robot_mask: Optional[np.ndarray],
) -> None:
    for rec in records:
        uv = rec.get("uv")
        if uv is None:
            rec["on_robot_mask"] = False
        else:
            on = _uv_on_robot_mask(np.asarray(uv, dtype=np.float64), robot_mask)
            rec["on_robot_mask"] = bool(on) if on is not None else None


def _rank_eef_candidates_on_mask(records: list[dict]) -> list[str]:
    """EEF+axis labels that land on robot mask, EEF labels first."""
    eef_labels = []
    sim_labels = []
    for rec in records:
        if not rec.get("on_robot_mask"):
            continue
        label = str(rec.get("label", ""))
        if _tip_spec_for_label(label) is not None and label != "0":
            eef_labels.append(label)
        elif label in ("Fm", "Fl", "Fr", "GT"):
            sim_labels.append(label)
    return eef_labels + sim_labels


def _draw_axis_experiment_frame(
    rgb: np.ndarray,
    ee: np.ndarray,
    quat: np.ndarray,
    pipeline: Any,
    *,
    title: str,
    include_sim_bodies: bool,
    uv_snap: Optional[np.ndarray] = None,
    robot_mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, list[dict]]:
    """Draw all anchor candidates on one RGB frame; return (image, uv records)."""
    img = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8).copy(), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    palette = [
        (0, 255, 255), (255, 0, 255), (0, 165, 255), (255, 255, 0),
        (0, 255, 0), (255, 128, 0), (128, 255, 128), (200, 100, 255),
        (100, 255, 255), (255, 100, 100), (180, 180, 255), (255, 180, 180),
        (120, 220, 120), (220, 120, 220), (80, 200, 240),
    ]
    records: list[dict] = []
    for i, (label, desc, p_w) in enumerate(
        _tip_anchor_candidates(
            ee, quat, pipeline=pipeline, include_sim_bodies=include_sim_bodies
        )
    ):
        uv = _project_to_pixel(pipeline, p_w)
        rec: dict = {"label": label, "desc": desc, "world": p_w.tolist()}
        if uv is None:
            rec["uv"] = None
            records.append(rec)
            continue
        rec["uv"] = [round(float(uv[0]), 1), round(float(uv[1]), 1)]
        records.append(rec)
        color = palette[i % len(palette)]
        x = int(round(float(np.clip(uv[0], 4, w - 5))))
        y = int(round(float(np.clip(uv[1], 4, h - 5))))
        cv2.circle(img, (x, y), 9, (255, 255, 255), -1)
        cv2.circle(img, (x, y), 7, color, -1)
        cv2.putText(
            img, label, (x + 10, y - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2, cv2.LINE_AA,
        )

    if uv_snap is not None:
        sx = int(round(float(np.clip(uv_snap[0], 4, w - 5))))
        sy = int(round(float(np.clip(uv_snap[1], 4, h - 5))))
        cv2.drawMarker(img, (sx, sy), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(
            img, "snap", (sx + 10, sy + 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2, cv2.LINE_AA,
        )
        records.append({
            "label": "snap",
            "desc": "synced snapshot uv (white cross)",
            "uv": [round(float(uv_snap[0]), 1), round(float(uv_snap[1]), 1)],
        })

    _annotate_records_on_mask(records, robot_mask)
    for rec in records:
        if rec.get("on_robot_mask"):
            label = str(rec["label"])
            # highlight on-mask candidates with green ring
            uv = rec.get("uv")
            if uv is not None:
                x = int(round(float(np.clip(uv[0], 4, w - 5))))
                y = int(round(float(np.clip(uv[1], 4, h - 5))))
                cv2.circle(img, (x, y), 11, (0, 255, 0), 2)

    cv2.putText(img, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), records


def _build_axis_experiment_panel(
    pipeline: Any,
    rgb_before: np.ndarray,
    rgb_after: np.ndarray,
    ee_before: np.ndarray,
    ee_quat_before: np.ndarray,
    ee_after: np.ndarray,
    ee_quat_after: np.ndarray,
    uv_before: Optional[np.ndarray] = None,
    uv_after: Optional[np.ndarray] = None,
    robot_mask_before: Optional[np.ndarray] = None,
    robot_mask_after: Optional[np.ndarray] = None,
    thumb_h: int = 420,
    thumb_w: int = 560,
) -> tuple[np.ndarray, dict]:
    """Side-by-side BEFORE/AFTER axis experiment + legend strip."""
    before_img, before_recs = _draw_axis_experiment_frame(
        rgb_before, ee_before, ee_quat_before, pipeline,
        title="BEFORE — pick the label on fingertips",
        include_sim_bodies=False,
        uv_snap=uv_before,
        robot_mask=robot_mask_before,
    )
    after_img, after_recs = _draw_axis_experiment_frame(
        rgb_after, ee_after, ee_quat_after, pipeline,
        title="AFTER — sim bodies included on right",
        include_sim_bodies=True,
        uv_snap=uv_after,
        robot_mask=robot_mask_after,
    )
    b = cv2.resize(before_img, (thumb_w, thumb_h))
    a = cv2.resize(after_img, (thumb_w, thumb_h))
    panel = np.vstack([b, a])

    legend_h = max(220, 18 * len(before_recs))
    legend = np.full((legend_h, thumb_w * 2, 3), 240, dtype=np.uint8)
    y = 18
    cv2.putText(
        legend, "BEFORE candidates:", (8, y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA,
    )
    y += 18
    for rec in before_recs:
        line = f"{rec['label']:4s}  {rec['desc']}"
        if rec.get("uv") is not None:
            line += f"  uv=({rec['uv'][0]:.0f},{rec['uv'][1]:.0f})"
        else:
            line += "  (behind cam)"
        cv2.putText(
            legend, line[:95], (12, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (30, 30, 30), 1, cv2.LINE_AA,
        )
        y += 16
    y += 8
    cv2.putText(
        legend, "AFTER candidates (+ sim bodies):", (8, y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA,
    )
    y += 18
    for rec in after_recs:
        line = f"{rec['label']:4s}  {rec['desc']}"
        if rec.get("uv") is not None:
            line += f"  uv=({rec['uv'][0]:.0f},{rec['uv'][1]:.0f})"
        else:
            line += "  (behind cam)"
        cv2.putText(
            legend, line[:95], (12, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (30, 30, 30), 1, cv2.LINE_AA,
        )
        y += 16

    full = np.vstack([panel, legend[:legend_h, : panel.shape[1]]])
    meta = {
        "before": before_recs,
        "after": after_recs,
        "on_mask_before": _rank_eef_candidates_on_mask(before_recs),
        "on_mask_after": _rank_eef_candidates_on_mask(after_recs),
        "current_label": "Zp",
        "current_on_mask_before": _uv_on_robot_mask(
            np.asarray(uv_before, dtype=np.float64), robot_mask_before
        ) if uv_before is not None else None,
        "current_on_mask_after": _uv_on_robot_mask(
            np.asarray(uv_after, dtype=np.float64), robot_mask_after
        ) if uv_after is not None else None,
    }
    return full, meta


def _save_axis_experiment_if_enabled(
    pipeline: Any,
    *,
    move_phase: str,
    move_substep_index: int,
    pair_gap_substeps: int,
    rgb_before: np.ndarray,
    rgb_after: np.ndarray,
    ee_before: np.ndarray,
    ee_after: np.ndarray,
    ee_quat_before: np.ndarray,
    ee_quat_after: np.ndarray,
    uv_before: np.ndarray,
    uv_after: np.ndarray,
    robot_mask_before: Optional[np.ndarray],
    robot_mask_after: Optional[np.ndarray],
) -> Optional[dict]:
    try:
        import json

        exp_img, exp_meta = _build_axis_experiment_panel(
            pipeline,
            rgb_before,
            rgb_after,
            np.asarray(ee_before, dtype=np.float64).reshape(3),
            np.asarray(ee_quat_before, dtype=np.float64).reshape(4),
            np.asarray(ee_after, dtype=np.float64).reshape(3),
            np.asarray(ee_quat_after, dtype=np.float64).reshape(4),
            uv_before=uv_before,
            uv_after=uv_after,
            robot_mask_before=robot_mask_before,
            robot_mask_after=robot_mask_after,
        )
        stem = (
            f"action_recognition_axis_exp_{move_phase}_s{move_substep_index:04d}"
            f"_g{pair_gap_substeps:02d}"
        )
        cv2.imwrite(
            str(pipeline.output_dir / f"{stem}.png"),
            cv2.cvtColor(exp_img, cv2.COLOR_RGB2BGR),
        )
        with open(pipeline.output_dir / f"{stem}.json", "w", encoding="utf-8") as f:
            json.dump(exp_meta, f, indent=2)
        best_b = exp_meta.get("on_mask_before") or []
        best_a = exp_meta.get("on_mask_after") or []
        print(
            f"    [INFO] Q4 axis experiment saved: {stem}.png  "
            f"on_mask before={best_b[:4]} after={best_a[:4]}"
        )
        return exp_meta
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Q4 axis experiment failed: {e}")
    return None


def _project_to_pixel(pipeline: Any, point_world: np.ndarray) -> Optional[np.ndarray]:
    """World-frame 3-D point → image pixel (u, v).  None if behind camera."""
    try:
        pc = pipeline._world_to_camera(  # noqa: SLF001
            np.asarray(point_world, dtype=np.float64)
        )
        if pc[2] >= -1e-3:
            return None
        fx = pipeline.camera.data.intrinsic_matrices[0, 0, 0].item()
        fy = pipeline.camera.data.intrinsic_matrices[0, 1, 1].item()
        cx = pipeline.camera.data.intrinsic_matrices[0, 0, 2].item()
        cy = pipeline.camera.data.intrinsic_matrices[0, 1, 2].item()
        u = fx * (pc[0] / -pc[2]) + cx
        v = cy - fy * (pc[1] / -pc[2])
        return np.array([u, v])
    except Exception:  # noqa: BLE001
        return None


# Fixed slot colors for Q4 MCQ (BGR for OpenCV). Slot i → letter A/B/C/D.
Q4_ARROW_COLORS_BGR = [
    (34, 200, 34),
    (240, 80, 0),
    (0, 165, 255),
    (210, 0, 210),
]
Q4_ARROW_COLOR_NAMES = ("green", "orange", "blue", "magenta")


def _q4_color_legend() -> str:
    return ", ".join(Q4_ARROW_COLOR_NAMES)


def _task_description(pipeline: Any) -> str:
    for attr in ("forward_dynamics_task_description", "task_description"):
        val = str(getattr(pipeline, attr, "") or "").strip()
        if val:
            return val
    try:
        tc = getattr(pipeline, "task_config", None) or {}
        desc = tc.get("task_desc")
        if isinstance(desc, list) and desc:
            return str(desc[0]).strip()
        for key in ("description", "task", "instruction"):
            val = str(tc.get(key) or "").strip()
            if val:
                return val
    except Exception:  # noqa: BLE001
        pass
    return ""


def _ar_translation_prompt(task_desc: str) -> str:
    task_line = f"Task: {task_desc}\n\n" if task_desc else ""
    colors = _q4_color_legend()
    return (
        f"{task_line}"
        "You are given two robot-scene images.\n"
        "Image 1 (BEFORE): four colored arrows from the white dot at the gripper tip "
        f"({colors}).\n"
        "Image 2 (AFTER): the scene after the same motion step.\n\n"
        "Which arrow COLOR on Image 1 (BEFORE) best matches the direction "
        "the gripper tip actually moved from BEFORE to AFTER?\n\n"
        f"Reply with exactly one color: {colors}.\n"
        "Return exactly one line:\nAnswer: <color>\nExample: Answer: blue"
    )


def _ar_rotation_prompt(task_desc: str) -> str:
    task_line = f"Task: {task_desc}\n\n" if task_desc else ""
    colors = _q4_color_legend()
    return (
        f"{task_line}"
        "You are given two robot-scene images.\n"
        "Image 1 (BEFORE): four colored arc arrows around the gripper tip "
        f"({colors}).\n"
        "Image 2 (AFTER): the scene after the same rotation step.\n\n"
        "Which arc COLOR on Image 1 (BEFORE) best matches how the gripper "
        "actually rotated from BEFORE to AFTER?\n\n"
        f"Reply with exactly one color: {colors}.\n"
        "Return exactly one line:\nAnswer: <color>\nExample: Answer: blue"
    )


def _save_ar_human_review(
    pipeline: Any,
    panel: np.ndarray,
    prompt: str,
    gt: str,
    pred: str,
    *,
    ok: bool,
    out_path: Any,
) -> None:
    from benchmark.pipeline.questions.qa_overlay import stamp_qa

    review = stamp_qa(
        panel,
        "Q4 action recognition",
        gt,
        pred,
        ok=ok,
        prompt_full=prompt,
    )
    cv2.imwrite(str(out_path), cv2.cvtColor(review, cv2.COLOR_RGB2BGR))


def _parse_q4_color(response: str) -> Optional[str]:
    """Parse VLM answer as one of green/orange/blue/magenta."""
    raw = (response or "").strip().lower()
    m = re.search(r"Answer:\s*(\w+)", raw, re.IGNORECASE)
    token = m.group(1).lower() if m else raw
    for name in Q4_ARROW_COLOR_NAMES:
        if re.search(rf"\b{re.escape(name)}\b", token):
            return name
    for name in Q4_ARROW_COLOR_NAMES:
        if re.search(rf"\b{re.escape(name)}\b", raw):
            return name
    return None


# ── rotation helpers ─────────────────────────────────────────────────────────

_ROTATION_MCQ_MIN_DEG = 8.0


def _rotation_delta_signed_deg(
    quat_before_wxyz: np.ndarray,
    quat_after_wxyz: np.ndarray,
) -> Tuple[float, Optional[bool]]:
    """
    Returns (angle_deg, gt_cw) for the rotation from before to after.
    gt_cw=True  → clockwise in image plane (camera looks down at table).
    Returns (0.0, None) when rotation is below _ROTATION_MCQ_MIN_DEG.
    """
    import transforms3d

    q_b = np.asarray(quat_before_wxyz, dtype=np.float64).reshape(4)
    q_a = np.asarray(quat_after_wxyz, dtype=np.float64).reshape(4)
    q_b /= np.linalg.norm(q_b) + 1e-12
    q_a /= np.linalg.norm(q_a) + 1e-12

    R_b = transforms3d.quaternions.quat2mat(q_b)
    R_a = transforms3d.quaternions.quat2mat(q_a)
    R_delta = R_a @ R_b.T

    trace = float(np.clip((np.trace(R_delta) - 1.0) / 2.0, -1.0, 1.0))
    angle_deg = float(np.degrees(np.arccos(trace)))
    if angle_deg < _ROTATION_MCQ_MIN_DEG:
        return 0.0, None

    # Rotation axis from skew-symmetric part of R_delta
    axis = np.array([
        R_delta[2, 1] - R_delta[1, 2],
        R_delta[0, 2] - R_delta[2, 0],
        R_delta[1, 0] - R_delta[0, 1],
    ])
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-6:
        return angle_deg, True
    axis /= axis_norm

    # Camera looks roughly down at table → world +Z points toward camera back.
    # By right-hand rule: axis pointing up (+Z) → CCW in image; down (-Z) → CW.
    gt_cw = float(axis[2]) < 0.0
    return angle_deg, gt_cw


def _draw_rotation_mcq(
    rgb: np.ndarray,
    center_px: np.ndarray,
    gt_cw: bool,
    radius: int = 60,
) -> Tuple[np.ndarray, Optional[str]]:
    """
    Draw 4 arc-arrow options for a rotation MCQ centered at center_px.
    Returns (annotated_rgb, gt_color_name).
      CW  arc  — 270° clockwise circle arc
      CCW arc  — 270° counterclockwise circle arc
      Tilt-A   — semi-ellipse at top (forward tilt distractor)
      Tilt-B   — semi-ellipse at bottom (backward tilt distractor)

    gt_cw=True → GT is the CW arc; gt_cw=False → GT is the CCW arc.
    """
    img = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    margin = radius + 14
    cx = int(np.clip(float(center_px[0]), margin, w - margin))
    cy = int(np.clip(float(center_px[1]), margin, h - margin))

    # option defs: (kind, is_gt)
    options_def = [
        ("cw",     gt_cw),
        ("ccw",    not gt_cw),
        ("tilt_a", False),
        ("tilt_b", False),
    ]
    order = list(range(4))
    random.shuffle(order)

    gt_color: Optional[str] = None

    for out_i, in_i in enumerate(order):
        kind, is_gt = options_def[in_i]
        color_bgr = Q4_ARROW_COLORS_BGR[out_i]
        color_name = Q4_ARROW_COLOR_NAMES[out_i]
        if is_gt:
            gt_color = color_name

        # Build arc point arrays
        if kind in ("cw", "ccw"):
            start_rad = np.radians(-90.0)  # top of circle
            sweep = np.radians(270.0)
            n_pts = 64
            angles = (
                np.linspace(start_rad, start_rad + sweep, n_pts)
                if kind == "cw"
                else np.linspace(start_rad, start_rad - sweep, n_pts)
            )
            xs = cx + radius * np.cos(angles)
            ys = cy + radius * np.sin(angles)  # y-down image coords

        elif kind == "tilt_a":
            # Semi-ellipse across top half: left → right
            angles = np.linspace(np.radians(180.0), np.radians(0.0), 48)
            xs = cx + radius * np.cos(angles)
            ys = (cy - radius // 2) + (radius // 3) * np.sin(angles)

        else:  # tilt_b
            # Semi-ellipse across bottom half: right → left
            angles = np.linspace(np.radians(0.0), np.radians(180.0), 48)
            xs = cx + radius * np.cos(angles)
            ys = (cy + radius // 2) - (radius // 3) * np.sin(angles)

        pts = np.column_stack([xs, ys]).astype(np.int32)
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        cv2.polylines(img, [pts], False, color_bgr, 2, cv2.LINE_AA)

        # Arrowhead at arc endpoint
        end = pts[-1]
        if len(pts) >= 3:
            tang = pts[-1].astype(float) - pts[-3].astype(float)
            tang_len = float(np.linalg.norm(tang))
            if tang_len > 1e-3:
                tang /= tang_len
                ah = 11
                for da in (np.radians(145), np.radians(215)):
                    c_da, s_da = np.cos(da), np.sin(da)
                    ax = int(np.clip(end[0] + ah * (tang[0] * c_da - tang[1] * s_da), 0, w - 1))
                    ay = int(np.clip(end[1] + ah * (tang[0] * s_da + tang[1] * c_da), 0, h - 1))
                    cv2.line(img, tuple(end), (ax, ay), color_bgr, 2, cv2.LINE_AA)

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), gt_color


def _emit_rotation_mcq(
    pipeline: Any,
    rgb_before: np.ndarray,
    rgb_after: np.ndarray,
    center_px: np.ndarray,
    move_phase: str,
    move_substep_index: int,
    pair_gap_substeps: int,
    rot_deg: float,
    gt_cw: bool,
    debug: bool = False,
) -> bool:
    """Draw rotation arc MCQ, query VLM, log result. Returns True if emitted."""
    _th, _tw = 300, 400
    mean_diff = float(np.mean(np.abs(
        cv2.resize(rgb_before, (_tw, _th)).astype(np.float32)
        - cv2.resize(rgb_after,  (_tw, _th)).astype(np.float32)
    )))
    if mean_diff < 3.0:
        print(f"    [WARN] Q4 rotation: before/after too similar (mean_diff={mean_diff:.2f}), skipping")
        return False

    annotated, gt_color = _draw_rotation_mcq(rgb_before, center_px, gt_cw)
    if gt_color is None:
        return False

    pair_img = _build_pair(annotated, rgb_after)

    task_desc = _task_description(pipeline)
    prompt = _ar_rotation_prompt(task_desc)

    try:
        raw = pipeline._query_vlm([annotated, rgb_after], prompt, use_history=False)  # noqa: SLF001
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Q4 rotation VLM failed: {e}")
        return False

    pred_color = _parse_q4_color(raw) or "?"
    ok = pred_color == gt_color

    entry: Dict[str, Any] = {
        "question_type": "action_recognition",
        "ar_subtype": "rotation",
        "floating": True,
        "move_phase": move_phase,
        "move_substep_index": int(move_substep_index),
        "pair_gap_substeps": int(pair_gap_substeps),
        "rotation_deg": round(rot_deg, 2),
        "gt_cw": gt_cw,
        "ground_truth_color": gt_color,
        "pred_color": pred_color,
        "ground_truth_label": gt_color,
        "pred_label": pred_color,
        "vlm_matches_heuristic": ok,
        "raw_response": raw,
        "timestamp": time.time(),
    }
    pipeline.question_history.append(entry)
    print(
        f"    [INFO] Q4 rotation ({move_phase} step={move_substep_index}): "
        f"rot={rot_deg:.1f}° {'CW' if gt_cw else 'CCW'}  pred={pred_color}  GT={gt_color} "
        f"-> {'ok' if ok else 'miss'}"
    )

    out = (
        pipeline.output_dir
        / f"action_recognition_{move_phase}_s{move_substep_index:04d}_g{pair_gap_substeps:02d}_rot.png"
    )
    _save_ar_human_review(pipeline, pair_img, prompt, gt_color, pred_color, ok=ok, out_path=out)

    return True


# ── image helpers ────────────────────────────────────────────────────────────

def _draw_arrow_mcq(
    rgb: np.ndarray,
    origin_px: np.ndarray,
    gt_end_px: np.ndarray,
    arrow_len: int = 72,
) -> Tuple[np.ndarray, Optional[str]]:
    """
    Draw 4 arrows on rgb, all starting from origin_px.

    GT arrow  = direction of (gt_end_px - origin_px).
    Distractors at 90 / 180 / 270 degree offsets, shuffled into A-D.

    Returns (annotated_rgb_uint8, gt_color_name).
    """
    img = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]

    delta = gt_end_px - origin_px
    if np.linalg.norm(delta) < 1e-3:
        return rgb, None

    # GT angle in image space (image y is downward, so flip)
    gt_angle = np.arctan2(-delta[1], delta[0])
    offsets = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]   # 0 = GT

    order = list(range(4))
    random.shuffle(order)

    gt_color: Optional[str] = None

    ox = int(round(float(np.clip(origin_px[0], 5, w - 6))))
    oy = int(round(float(np.clip(origin_px[1], 5, h - 6))))

    for out_i, in_i in enumerate(order):
        angle = gt_angle + offsets[in_i]
        color_bgr = Q4_ARROW_COLORS_BGR[out_i]
        color_name = Q4_ARROW_COLOR_NAMES[out_i]
        if in_i == 0:
            gt_color = color_name

        ex = int(round(ox + arrow_len * np.cos(angle)))
        ey = int(round(oy - arrow_len * np.sin(angle)))
        ex = int(np.clip(ex, 5, w - 6))
        ey = int(np.clip(ey, 5, h - 6))

        cv2.arrowedLine(img, (ox, oy), (ex, ey), color_bgr, 3,
                        tipLength=0.28, line_type=cv2.LINE_AA)

    # Origin marker at gripper tip
    cv2.circle(img, (ox, oy), 5, (255, 255, 255), -1, lineType=cv2.LINE_AA)
    cv2.circle(img, (ox, oy), 5, (0, 0, 0), 1, lineType=cv2.LINE_AA)

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), gt_color


def _build_pair(
    before_annotated: np.ndarray,
    after_clean: np.ndarray,
    thumb_h: int = 360,
    thumb_w: int = 480,
    *,
    with_legend: bool = True,
) -> np.ndarray:
    """Side-by-side BEFORE|AFTER panel with optional color legend strip."""
    a = cv2.resize(before_annotated, (thumb_w, thumb_h))
    b = cv2.resize(after_clean, (thumb_w, thumb_h))

    for panel, label in ((a, "BEFORE"), (b, "AFTER")):
        bgr = cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)
        cv2.rectangle(bgr, (0, 0), (thumb_w, 30), (0, 0, 0), -1)
        cv2.putText(
            bgr, label, (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA,
        )
        panel[:] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    pair = np.hstack([a, b])
    if not with_legend:
        return pair

    legend_h = 38
    leg_bgr = np.full((legend_h, pair.shape[1], 3), 240, dtype=np.uint8)
    x = 12
    for name, color_bgr in zip(Q4_ARROW_COLOR_NAMES, Q4_ARROW_COLORS_BGR):
        cv2.rectangle(leg_bgr, (x, 10), (x + 20, 28), color_bgr, -1)
        cv2.rectangle(leg_bgr, (x, 10), (x + 20, 28), (80, 80, 80), 1)
        cv2.putText(
            leg_bgr, name, (x + 26, 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 30), 1, cv2.LINE_AA,
        )
        x += int(pair.shape[1] / len(Q4_ARROW_COLOR_NAMES))
    leg = cv2.cvtColor(leg_bgr, cv2.COLOR_BGR2RGB)
    return np.vstack([pair, leg])


def _save_action_recognition_debug(
    pipeline: Any,
    *,
    move_phase: str,
    move_substep_index: int,
    pair_gap_substeps: int,
    rgb_before: np.ndarray,
    rgb_after: np.ndarray,
    uv_before: np.ndarray,
    uv_after: np.ndarray,
    reason: str = "",
) -> None:
    """Write 3-panel debug PNG (before+dot | after+dot | before+arrows)."""
    try:
        annotated, _ = _draw_arrow_mcq(rgb_before, uv_before, uv_after)
        dbg = _build_debug_panel(rgb_before, rgb_after, uv_before, uv_after, annotated)
        bgr = cv2.cvtColor(dbg, cv2.COLOR_RGB2BGR)
        if reason:
            cv2.putText(
                bgr, reason[:80], (8, bgr.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA,
            )
        dbg_out = (
            pipeline.output_dir
            / f"action_recognition_debug_{move_phase}_s{move_substep_index:04d}"
            f"_g{pair_gap_substeps:02d}.png"
        )
        cv2.imwrite(str(dbg_out), bgr)
        print(f"    [INFO] Q4 debug saved: {dbg_out.name}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Q4 debug save failed: {e}", flush=True)


# ── main entry ───────────────────────────────────────────────────────────────

def _build_debug_panel(
    rgb_before: np.ndarray,
    rgb_after: np.ndarray,
    uv_before: np.ndarray,
    uv_after: np.ndarray,
    annotated_before: np.ndarray,
    thumb_h: int = 300,
    thumb_w: int = 400,
) -> np.ndarray:
    """3-panel debug image: [before+dot | after+dot | before+arrows].

    Helps visually verify gripper center projection and arrow direction.
    """
    def _dot(img: np.ndarray, uv: np.ndarray, color=(0, 255, 255)) -> np.ndarray:
        out = cv2.cvtColor(img.copy(), cv2.COLOR_RGB2BGR)
        x = int(round(float(np.clip(uv[0], 2, img.shape[1] - 3))))
        y = int(round(float(np.clip(uv[1], 2, img.shape[0] - 3))))
        cv2.circle(out, (x, y), 8, (255, 255, 255), -1)
        cv2.circle(out, (x, y), 6, color, -1)
        return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)

    p1 = cv2.resize(_dot(rgb_before, uv_before), (thumb_w, thumb_h))
    p2 = cv2.resize(_dot(rgb_after, uv_after), (thumb_w, thumb_h))
    p3 = cv2.resize(annotated_before, (thumb_w, thumb_h))
    panel = np.hstack([p1, p2, p3])
    bgr = cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)
    for i, label in enumerate(["BEFORE+dot", "AFTER+dot", "BEFORE+arrows"]):
        cv2.putText(bgr, label, (i * thumb_w + 6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def run_action_recognition_question(
    pipeline: Any,
    rgb_before: np.ndarray,
    rgb_after: np.ndarray,
    ee_before: np.ndarray,
    ee_after: np.ndarray,
    move_phase: str,
    move_substep_index: int,
    pair_gap_substeps: int = 1,
    tip_before: Optional[np.ndarray] = None,
    uv_before: Optional[np.ndarray] = None,
    uv_after: Optional[np.ndarray] = None,
    robot_mask_frac_before: Optional[float] = None,
    object_visible_before: Optional[bool] = None,
    robot_mask_frac_after: Optional[float] = None,
    object_visible_after: Optional[bool] = None,
    robot_mask_before: Optional[np.ndarray] = None,
    robot_mask_after: Optional[np.ndarray] = None,
    ee_quat_before: Optional[np.ndarray] = None,
    ee_quat_after: Optional[np.ndarray] = None,
    axis_experiment: bool = False,
    debug: bool = False,
) -> bool:
    """Returns True if a question was emitted, False if skipped."""
    """
    Append one Q4 entry to pipeline.question_history.

    tip_before / uv_before: synced with rgb_before at capture time.
    uv_after: synced with rgb_after at capture time (EE+offset projected together).
    """
    ee_after_arr = np.asarray(ee_after, dtype=np.float64).reshape(3)
    if uv_after is not None:
        uv_after_arr = np.asarray(uv_after, dtype=np.float64).reshape(2)
    else:
        try:
            _, ee_quat_after = pipeline.get_ee_pose()
            tip_after_world = _gripper_tip_from_ee(ee_after_arr, ee_quat_after)
        except Exception:  # noqa: BLE001
            tip_after_world = ee_after_arr
        uv_after_arr = _project_to_pixel(pipeline, tip_after_world)

    # ── before anchor: use synced uv from snapshot; never re-project later ───
    if uv_before is not None:
        uv_before_arr = np.asarray(uv_before, dtype=np.float64).reshape(2)
    elif tip_before is not None:
        uv_before_arr = _project_to_pixel(
            pipeline, np.asarray(tip_before, dtype=np.float64).reshape(3)
        )
    else:
        try:
            _, ee_quat_before = pipeline.get_ee_pose()
            tip_before_world = _gripper_tip_from_ee(
                np.asarray(ee_before, dtype=np.float64).reshape(3),
                np.asarray(ee_quat_before, dtype=np.float64).reshape(4),
            )
        except Exception:  # noqa: BLE001
            tip_before_world = np.asarray(ee_before, dtype=np.float64).reshape(3)
        uv_before_arr = _project_to_pixel(pipeline, tip_before_world)

    uv_before = uv_before_arr
    uv_after = uv_after_arr

    if uv_before is None or uv_after is None:
        print("    [WARN] Q4: tip projection failed, skipping")
        return False

    if axis_experiment and ee_quat_before is not None and ee_quat_after is not None:
        _save_axis_experiment_if_enabled(
            pipeline,
            move_phase=move_phase,
            move_substep_index=move_substep_index,
            pair_gap_substeps=pair_gap_substeps,
            rgb_before=rgb_before,
            rgb_after=rgb_after,
            ee_before=ee_before,
            ee_after=ee_after,
            ee_quat_before=ee_quat_before,
            ee_quat_after=ee_quat_after,
            uv_before=uv_before,
            uv_after=uv_after,
            robot_mask_before=robot_mask_before,
            robot_mask_after=robot_mask_after,
        )

    # Skip if either frame has robot dominating the view with no visible object.
    if (
        robot_mask_frac_before is not None
        and object_visible_before is not None
        and _is_robot_dominated_no_object(robot_mask_frac_before, object_visible_before)
    ):
        print(
            f"    [WARN] Q4: before frame robot-dominated "
            f"(robot_frac={robot_mask_frac_before:.2f}, object_visible={object_visible_before}), skipping"
        )
        return False
    if robot_mask_frac_after is None or object_visible_after is None:
        robot_mask_frac_after, object_visible_after, mask_after_live = _mask_visibility_stats(
            pipeline
        )
        if robot_mask_after is None:
            robot_mask_after = mask_after_live
    if _is_robot_dominated_no_object(robot_mask_frac_after, object_visible_after):
        print(
            f"    [WARN] Q4: after frame robot-dominated "
            f"(robot_frac={robot_mask_frac_after:.2f}, object_visible={object_visible_after}), skipping"
        )
        return False

    # Check rotation first: if significant, emit rotation MCQ regardless of displacement.
    if ee_quat_before is not None and ee_quat_after is not None:
        _rot_deg, _gt_cw = _rotation_delta_signed_deg(ee_quat_before, ee_quat_after)
        if _gt_cw is not None:
            return _emit_rotation_mcq(
                pipeline, rgb_before, rgb_after, uv_before,
                move_phase, move_substep_index, pair_gap_substeps,
                _rot_deg, _gt_cw, debug,
            )

    # No significant rotation — require enough tip displacement for a visible arrow.
    disp_px = float(np.linalg.norm(uv_after - uv_before))
    img_h, img_w = rgb_before.shape[:2]
    min_disp_px = max(20.0, min(img_h, img_w) * 0.06)
    if disp_px < min_disp_px:
        print(f"    [WARN] Q4: displacement {disp_px:.1f}px < {min_disp_px:.1f}px threshold, skipping")
        return False

    # Skip when the before/after images are nearly pixel-identical (robot barely
    # moved or frames were captured at the same pose).
    _th, _tw = 300, 400
    _before_thumb = cv2.resize(rgb_before, (_tw, _th)).astype(np.float32)
    _after_thumb  = cv2.resize(rgb_after,  (_tw, _th)).astype(np.float32)
    mean_diff = float(np.mean(np.abs(_before_thumb - _after_thumb)))
    if mean_diff < 3.0:
        print(f"    [WARN] Q4: before/after too similar (mean_diff={mean_diff:.2f}), skipping")
        return False

    # ── draw arrows on before frame, build pair image ─────────────────────────
    annotated, gt_color = _draw_arrow_mcq(rgb_before, uv_before, uv_after)
    if gt_color is None:
        print("    [WARN] Q4: arrow drawing failed, skipping")
        return False

    pair_img = _build_pair(annotated, rgb_after)

    task_desc = _task_description(pipeline)
    prompt = _ar_translation_prompt(task_desc)

    try:
        raw = pipeline._query_vlm([annotated, rgb_after], prompt, use_history=False)  # noqa: SLF001
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Q4 VLM failed: {e}")
        return False

    pred_color = _parse_q4_color(raw) or "?"
    ok = pred_color == gt_color

    entry: Dict[str, Any] = {
        "question_type": "action_recognition",
        "floating": True,
        "move_phase": move_phase,
        "move_substep_index": int(move_substep_index),
        "pair_gap_substeps": int(pair_gap_substeps),
        "uv_before": [round(float(v), 1) for v in uv_before],
        "uv_after":  [round(float(v), 1) for v in uv_after],
        "displacement_px": round(disp_px, 1),
        "ground_truth_color": gt_color,
        "pred_color": pred_color,
        "ground_truth_label": gt_color,
        "pred_label": pred_color,
        "vlm_matches_heuristic": ok,
        "raw_response": raw,
        "ee_delta_m": (
            np.asarray(ee_after,  dtype=np.float64).reshape(-1)[:3]
            - np.asarray(ee_before, dtype=np.float64).reshape(-1)[:3]
        ).tolist(),
        "timestamp": time.time(),
    }
    pipeline.question_history.append(entry)
    print(
        f"    [INFO] Q4 arrow ({move_phase} step={move_substep_index}): "
        f"disp={disp_px:.1f}px  pred={pred_color}  GT={gt_color} "
        f"-> {'ok' if ok else 'miss'}"
    )

    out = (
        pipeline.output_dir
        / f"action_recognition_{move_phase}_s{move_substep_index:04d}_g{pair_gap_substeps:02d}.png"
    )
    _save_ar_human_review(pipeline, pair_img, prompt, gt_color, pred_color, ok=ok, out_path=out)

    if debug:
        _save_action_recognition_debug(
            pipeline,
            move_phase=move_phase,
            move_substep_index=move_substep_index,
            pair_gap_substeps=pair_gap_substeps,
            rgb_before=rgb_before,
            rgb_after=rgb_after,
            uv_before=uv_before,
            uv_after=uv_after,
        )

    return True
