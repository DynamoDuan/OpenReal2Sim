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

import re
import time
from pathlib import Path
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


# Fixed slot colors for Q4 MCQ. Canonical RGB → BGR at draw time.
Q4_ARROW_COLORS_RGB: Tuple[Tuple[int, int, int], ...] = (
    (34, 200, 34),    # green
    (255, 140, 0),    # orange
    (0, 120, 255),    # blue
    (210, 0, 210),    # magenta
)
Q4_ARROW_COLOR_NAMES = ("green", "orange", "blue", "magenta")


def _question_rng(pipeline: Any) -> np.random.Generator:
    seed = getattr(pipeline, "question_seed", None)
    if seed is not None:
        return np.random.default_rng(int(seed))
    return np.random.default_rng()


def _q4_color_bgr(slot: int) -> Tuple[int, int, int]:
    r, g, b = Q4_ARROW_COLORS_RGB[slot]
    return (b, g, r)


# Back-compat alias for tests / external imports.
Q4_ARROW_COLORS_BGR = tuple(_q4_color_bgr(i) for i in range(len(Q4_ARROW_COLORS_RGB)))

_ROTATION_MCQ_MIN_DEG = 8.0
_ROTATION_ARC_SWEEP_DEG = 60.0


def _rotation_mcq_allowed(pipeline: Any, move_phase: str) -> bool:
    """
    Rotation MCQ only when rotation was commanded — not from incidental IK on grid moves.

    Allowed when move_phase tags a wrist step (``wrist_CCW``, etc.) or the task prompt
    contains ``rotate``.
    """
    if _gt_cw_from_move_phase(move_phase) is not None:
        return True
    td = _task_description(pipeline).lower()
    return "rotate" in td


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
        f"Reply with one of these colors: {colors}.\n"
        "Your final answer must be on the last line in the format:\nAnswer: <color>\nExample: Answer: blue"
    )


def _ar_rotation_prompt(task_desc: str) -> str:
    task_line = f"Task: {task_desc}\n\n" if task_desc else ""
    colors = _q4_color_legend()
    sweep = int(_ROTATION_ARC_SWEEP_DEG)
    return (
        f"{task_line}"
        "You are given two robot-scene images.\n"
        "Image 1 (BEFORE): four colored options drawn at the gripper tip "
        f"({colors}). Two are short curved arcs (about "
        f"{sweep}°) showing clockwise or counterclockwise rotation around the "
        "gripper approach axis on opposite sides of the tip; two are straight "
        "arrows showing linear translation directions.\n"
        "Image 2 (AFTER): the scene after the actual gripper motion step.\n\n"
        "Which COLOR on Image 1 (BEFORE) best matches how the gripper actually "
        "moved from BEFORE to AFTER? Pick the matching arc if it rotated; pick "
        "a straight arrow only if it translated without rotating.\n\n"
        f"Reply with one of these colors: {colors}.\n"
        "Your final answer must be on the last line in the format:\nAnswer: <color>\nExample: Answer: blue"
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
    """Save Q4 human-review overlay PNG (GT/pred/prompt below the before|after panel)."""
    from benchmark.pipeline.questions.qa_overlay import stamp_qa_below

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    review = stamp_qa_below(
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

def _rotation_delta_signed_deg(
    quat_before_wxyz: np.ndarray,
    quat_after_wxyz: np.ndarray,
) -> Tuple[float, Optional[bool], Optional[np.ndarray]]:
    """
    Returns (angle_deg, gt_cw_fallback, axis_world) for the rotation from before to after.
    gt_cw_fallback uses world-Z heuristic and is only reliable for top-down cameras.
    axis_world is the unit rotation axis in world frame (used for camera-frame CW/CCW).
    Returns (0.0, None, None) when rotation is below _ROTATION_MCQ_MIN_DEG.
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
        return 0.0, None, None

    # Rotation axis from skew-symmetric part of R_delta
    axis = np.array([
        R_delta[2, 1] - R_delta[1, 2],
        R_delta[0, 2] - R_delta[2, 0],
        R_delta[1, 0] - R_delta[0, 1],
    ])
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-6:
        return angle_deg, True, np.array([0.0, 0.0, 1.0])
    axis /= axis_norm

    # World-Z heuristic: axis with negative world Z → positive angle is CW on screen.
    gt_cw_fallback = _gt_cw_world_z(axis)
    return angle_deg, gt_cw_fallback, axis.copy()


def _rotation_delta_matrix(
    quat_before_wxyz: np.ndarray,
    quat_after_wxyz: np.ndarray,
) -> np.ndarray:
    import transforms3d

    q_b = np.asarray(quat_before_wxyz, dtype=np.float64).reshape(4)
    q_a = np.asarray(quat_after_wxyz, dtype=np.float64).reshape(4)
    q_b /= np.linalg.norm(q_b) + 1e-12
    q_a /= np.linalg.norm(q_a) + 1e-12
    return transforms3d.quaternions.quat2mat(q_a) @ transforms3d.quaternions.quat2mat(q_b).T


def _signed_angle_about_axis(
    R_delta: np.ndarray,
    axis_world: np.ndarray,
) -> float:
    """Signed rotation angle (rad) about ``axis_world`` encoded in ``R_delta``."""
    from scipy.spatial.transform import Rotation as ScipyR

    axis = np.asarray(axis_world, dtype=np.float64).reshape(3)
    axis = axis / (float(np.linalg.norm(axis)) + 1e-12)
    rotvec = ScipyR.from_matrix(np.asarray(R_delta, dtype=np.float64)).as_rotvec()
    return float(np.dot(rotvec, axis))


def _gt_cw_on_screen_from_quats(
    quat_before_wxyz: np.ndarray,
    quat_after_wxyz: np.ndarray,
    pivot_world: np.ndarray,
    pipeline: Any,
) -> Tuple[Optional[bool], str]:
    """
    Screen CW/CCW from measured R_delta axis + signed angle (world-Z heuristic).

    ``positive rotation about axis`` appears CW when the rotation axis has
    negative world Z (``axis[2] < 0``).
    """
    detail = explain_rotation_gt_cw(
        quat_before_wxyz, quat_after_wxyz, pivot_world, pipeline
    )
    if detail.get("skip_reason"):
        return None, str(detail["skip_reason"])
    return bool(detail["gt_cw"]), "world_z"


def explain_rotation_gt_cw(
    quat_before_wxyz: np.ndarray,
    quat_after_wxyz: np.ndarray,
    pivot_world: np.ndarray,
    pipeline: Any,
) -> dict:
    """
    Full numeric breakdown for rotation Q4 GT (R_delta axis + world-Z heuristic).

    Returns keys: rot_deg, axis_world, signed_deg, axis_cam, axis_cam_z,
    positive_is_cw, gt_cw, gt_label, world_z_heuristic_cw, skip_reason.
    """
    rot_deg, world_z_heur, axis_world = _rotation_delta_signed_deg(
        quat_before_wxyz, quat_after_wxyz
    )
    out: dict = {
        "rot_deg": rot_deg,
        "axis_world": None,
        "signed_deg": 0.0,
        "axis_cam": None,
        "axis_cam_z": None,
        "positive_is_cw": None,
        "gt_cw": None,
        "gt_label": None,
        "world_z_heuristic_cw": world_z_heur,
        "skip_reason": None,
    }
    if axis_world is None or rot_deg < _ROTATION_MCQ_MIN_DEG:
        out["skip_reason"] = "no_rotation"
        return out

    axis = np.asarray(axis_world, dtype=np.float64).reshape(3)
    out["axis_world"] = [round(float(v), 4) for v in axis]

    R_delta = _rotation_delta_matrix(quat_before_wxyz, quat_after_wxyz)
    signed = _signed_angle_about_axis(R_delta, axis)
    out["signed_deg"] = round(float(np.degrees(signed)), 2)

    pivot = np.asarray(pivot_world, dtype=np.float64).reshape(3)
    if pipeline is not None:
        try:
            p0_cam = pipeline._world_to_camera(pivot)  # noqa: SLF001
            p1_cam = pipeline._world_to_camera(pivot + axis * 0.1)  # noqa: SLF001
            axis_cam = np.asarray(p1_cam - p0_cam, dtype=np.float64).reshape(3)
            out["axis_cam"] = [round(float(v), 4) for v in axis_cam]
            out["axis_cam_z"] = round(float(axis_cam[2]), 4)
        except Exception:  # noqa: BLE001
            pass

    positive_is_cw = bool(world_z_heur)
    gt_cw = bool((signed > 0.0) == positive_is_cw)
    out["positive_is_cw"] = positive_is_cw
    out["gt_cw"] = gt_cw
    out["gt_label"] = "CW" if gt_cw else "CCW"
    return out


def _gt_cw_world_z(axis_world: np.ndarray) -> bool:
    """
    World-Z CW/CCW heuristic for rotation about ``axis_world``.

    When the axis has negative world Z (``axis[2] < 0``), positive rotation
    about that axis is treated as clockwise on screen.
    """
    axis = np.asarray(axis_world, dtype=np.float64).reshape(3)
    axis = axis / (float(np.linalg.norm(axis)) + 1e-12)
    return bool(float(axis[2]) < 0.0)


def _gt_cw_camera_frame(
    axis_world: np.ndarray,
    ee_pos: np.ndarray,
    pipeline: Any,
) -> Optional[bool]:
    """
    Legacy camera-frame CW/CCW (OpenGL projection). Kept for tests/debug only;
    production GT and wrist execution use ``_gt_cw_world_z``.
    """
    try:
        pos = np.asarray(ee_pos, dtype=np.float64)
        ax = np.asarray(axis_world, dtype=np.float64)
        p0_cam = pipeline._world_to_camera(pos)           # noqa: SLF001
        p1_cam = pipeline._world_to_camera(pos + ax * 0.1)  # noqa: SLF001
        axis_cam = p1_cam - p0_cam
        return bool(float(axis_cam[2]) < 0.0)
    except Exception:  # noqa: BLE001
        return None


def wrist_delta_deg_for_screen_rotation(
    pipeline: Any,
    ee_pos: np.ndarray,
    ee_quat_wxyz: np.ndarray,
    screen_cw: bool,
    magnitude_deg: float,
) -> Tuple[float, Optional[bool]]:
    """
    Map VLM CW/CCW to signed delta about the approach axis (world-Z heuristic).

    Positive rotation about the approach axis is CW when ``approach[2] < 0``
    in world frame (``positive_is_cw``). ``pipeline`` / ``ee_pos`` are unused
    but kept for call-site compatibility.
    """
    del pipeline, ee_pos
    mag = abs(float(magnitude_deg))
    approach = _approach_axis_world(np.asarray(ee_quat_wxyz, dtype=np.float64))
    positive_is_cw = _gt_cw_world_z(approach)
    if screen_cw:
        delta = mag if positive_is_cw else -mag
    else:
        delta = -mag if positive_is_cw else mag
    return delta, positive_is_cw


def _parse_task_rotation_command(task_description: str) -> Optional[bool]:
    """Return True for CW, False for CCW, None if task text has no rotation direction."""
    td = (task_description or "").lower()
    if re.search(r"counter[\s-]*clockwise|counter[\s-]*clock|\bccw\b", td):
        return False
    if re.search(r"(?<![\w-])clockwise|\bcw\b", td):
        return True
    return None


def _gt_cw_from_move_phase(move_phase: str) -> Optional[bool]:
    """Parse wrist_* / CW / CCW tags embedded in a move phase label."""
    mp = (move_phase or "").upper()
    if "CCW" in mp or "COUNTER" in mp:
        return False
    if "CW" in mp or "CLOCKWISE" in mp:
        return True
    return None


def _resolve_gt_cw_from_command(pipeline: Any, move_phase: str) -> Optional[bool]:
    """
    Resolve screen CW/CCW from commanded wrist rotation or task text.

    Priority: move_phase tag → last wrist decision → question_history → task text.
    """
    from_phase = _gt_cw_from_move_phase(move_phase)
    if from_phase is not None:
        return from_phase

    decision = getattr(pipeline, "last_wrist_rotation_decision", None)
    if decision == "CW":
        return True
    if decision == "CCW":
        return False

    for entry in reversed(getattr(pipeline, "question_history", [])):
        if entry.get("question_type") != "wrist_rotation":
            continue
        d = str(entry.get("decision", "")).upper()
        if d == "CW":
            return True
        if d == "CCW":
            return False

    return _parse_task_rotation_command(_task_description(pipeline))


def _draw_rotation_arc_arrowhead(
    img: np.ndarray,
    pts: np.ndarray,
    color_bgr: Tuple[int, int, int],
    w: int,
    h: int,
) -> None:
    """Draw a polyline arc with an arrowhead at the endpoint."""
    clipped = pts.copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0, w - 1)
    clipped[:, 1] = np.clip(clipped[:, 1], 0, h - 1)
    # Black outline first for contrast on any background, then colored arc on top
    cv2.polylines(img, [clipped], False, (0, 0, 0), 9, cv2.LINE_AA)
    cv2.polylines(img, [clipped], False, color_bgr, 5, cv2.LINE_AA)
    end = clipped[-1]
    if len(clipped) >= 3:
        tang = clipped[-1].astype(float) - clipped[-3].astype(float)
        tang_len = float(np.linalg.norm(tang))
        if tang_len > 1e-3:
            tang /= tang_len
            ah = 16
            for da in (np.radians(145), np.radians(215)):
                c_da, s_da = np.cos(da), np.sin(da)
                ax = int(np.clip(end[0] + ah * (tang[0] * c_da - tang[1] * s_da), 0, w - 1))
                ay = int(np.clip(end[1] + ah * (tang[0] * s_da + tang[1] * c_da), 0, h - 1))
                cv2.line(img, tuple(end), (ax, ay), (0, 0, 0), 9, cv2.LINE_AA)
                cv2.line(img, tuple(end), (ax, ay), color_bgr, 5, cv2.LINE_AA)


def _build_rotation_arc_pts(
    cx: int,
    cy: int,
    radius: int,
    cw: bool,
    pipeline: Any,
    pivot_world: Optional[np.ndarray],
    ee_quat_wxyz: Optional[np.ndarray],
    sweep_deg: float = _ROTATION_ARC_SWEEP_DEG,
    n_pts: int = 48,
) -> np.ndarray:
    """
    Build arc pixel points for rotation MCQ.

    Arc is drawn in the plane perpendicular to the gripper approach axis,
    centered at ``pivot_world`` (fingertip).  ``cw=True`` → clockwise in image.
    """
    SWEEP = np.radians(sweep_deg)

    if pipeline is not None and pivot_world is not None and ee_quat_wxyz is not None:
        try:
            approach = _approach_axis_world(np.asarray(ee_quat_wxyz, dtype=np.float64))
            ref = np.array([0.0, 0.0, 1.0])
            if abs(float(np.dot(approach, ref))) > 0.99:
                ref = np.array([1.0, 0.0, 0.0])
            u = np.cross(approach, ref)
            u /= float(np.linalg.norm(u)) + 1e-12
            v = np.cross(approach, u)
            v /= float(np.linalg.norm(v)) + 1e-12

            pos = np.asarray(pivot_world, dtype=np.float64).reshape(3)

            # Adaptively choose r_m so the arc spans at least `radius` pixels.
            # Start at 0.08 m and scale until projected radius >= target or cap at 0.30 m.
            r_m = 0.08
            pc = _project_to_pixel(pipeline, pos)
            pu = _project_to_pixel(pipeline, pos + r_m * u)
            if pc is not None and pu is not None:
                proj_r_px = float(np.linalg.norm(pu - pc))
                if proj_r_px > 1.0:
                    scale = radius / proj_r_px
                    r_m = float(np.clip(r_m * scale, 0.04, 0.35))

            # Re-project with chosen r_m to determine image-space handedness of u,v.
            pc = _project_to_pixel(pipeline, pos)
            pu = _project_to_pixel(pipeline, pos + r_m * u)
            pv = _project_to_pixel(pipeline, pos + r_m * v)
            if pc is not None and pu is not None and pv is not None:
                du = pu - pc
                dv = pv - pc
                # cross_z > 0 → increasing t sweeps CW in image (y-down coords)
                cross_z = float(du[0] * dv[1] - du[1] * dv[0])

                # Find start angle t0 for the arc.
                # Strategy: for CW arcs start at the leftmost point (9 o'clock),
                # for CCW arcs start at the rightmost point (3 o'clock).
                # This places arcs on the sides of the gripper (not the top where
                # the robot arm blocks the view).
                # In image-space, "leftmost" = smallest x among sampled arc points.
                sample_t = np.linspace(0.0, 2 * np.pi, 25)[:-1]
                side_scores = []
                for t_try in sample_t:
                    p3d = pos + r_m * (np.cos(t_try) * u + np.sin(t_try) * v)
                    px = _project_to_pixel(pipeline, p3d)
                    if px is not None:
                        # CW: want leftmost (min x), CCW: want rightmost (max x)
                        score = -float(px[0]) if cw else float(px[0])
                        side_scores.append((score, float(t_try)))
                if side_scores:
                    best_t0 = max(side_scores, key=lambda s: s[0])[1]
                else:
                    best_t0 = 0.0

                # sweep sign: positive t → CW in image when cross_z > 0
                if (cross_z >= 0) == cw:
                    angles = np.linspace(best_t0, best_t0 + SWEEP, n_pts)
                else:
                    angles = np.linspace(best_t0, best_t0 - SWEEP, n_pts)

                pts_list = []
                for t in angles:
                    p3d = pos + r_m * (np.cos(t) * u + np.sin(t) * v)
                    px = _project_to_pixel(pipeline, p3d)
                    if px is not None:
                        pts_list.append([int(round(float(px[0]))), int(round(float(px[1])))])
                if len(pts_list) >= 2:
                    return np.array(pts_list, dtype=np.int32)
        except Exception:  # noqa: BLE001
            pass

    # 2-D arc on the side of the gripper (avoids robot arm which enters from above).
    # CW  → right side: from upper-right (315°) CW to lower-right (75°).
    # CCW → left side:  from upper-left (225°) CCW to lower-left (105°).
    if cw:
        start_rad = np.radians(-45.0)                          # 315° = upper-right
        angles_2d = np.linspace(start_rad, start_rad + SWEEP, n_pts)
    else:
        start_rad = np.radians(180.0 + 45.0)                  # 225° = upper-left
        angles_2d = np.linspace(start_rad, start_rad - SWEEP, n_pts)
    xs = cx + radius * np.cos(angles_2d)
    ys = cy + radius * np.sin(angles_2d)
    return np.column_stack([xs, ys]).astype(np.int32)


def _draw_rotation_mcq(
    rgb: np.ndarray,
    center_px: np.ndarray,
    gt_cw: bool,
    radius: int = 80,
    *,
    pipeline: Any = None,
    ee_pos_world: Optional[np.ndarray] = None,
    ee_quat_wxyz: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[str]]:
    """
    Draw 4 MCQ options at center_px (gripper tip).

    Two 60° arc options (CW on the right, CCW on the left — non-overlapping)
    and two straight-arrow translation distractors.
    """
    rng = _question_rng(pipeline) if pipeline is not None else np.random.default_rng()
    img = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    margin = radius + 14
    cx = int(np.clip(float(center_px[0]), margin, w - margin))
    cy = int(np.clip(float(center_px[1]), margin, h - margin))

    pivot_world: Optional[np.ndarray] = None
    if ee_pos_world is not None and ee_quat_wxyz is not None:
        pivot_world = _gripper_tip_from_ee(
            np.asarray(ee_pos_world, dtype=np.float64).reshape(3),
            np.asarray(ee_quat_wxyz, dtype=np.float64).reshape(4),
        )

    arc_kw = dict(
        sweep_deg=_ROTATION_ARC_SWEEP_DEG,
    )
    cw_pts = _build_rotation_arc_pts(
        cx, cy, radius, True, pipeline, pivot_world, ee_quat_wxyz, **arc_kw,
    )
    ccw_pts = _build_rotation_arc_pts(
        cx, cy, radius, False, pipeline, pivot_world, ee_quat_wxyz, **arc_kw,
    )

    order = list(range(4))
    rng.shuffle(order)
    gt_color: Optional[str] = None

    def _translation_distractor_dirs() -> Tuple[np.ndarray, np.ndarray]:
        """Two arbitrary straight-arrow directions (need not be opposite)."""

        def _dir_from_angle(a: float) -> np.ndarray:
            return np.array([np.cos(a), np.sin(a)], dtype=np.float64)

        if pipeline is not None and ee_pos_world is not None and ee_quat_wxyz is not None:
            try:
                approach = _approach_axis_world(np.asarray(ee_quat_wxyz, dtype=np.float64))
                ref = np.array([0.0, 0.0, 1.0])
                if abs(float(np.dot(approach, ref))) > 0.99:
                    ref = np.array([1.0, 0.0, 0.0])
                u = np.cross(approach, ref)
                u /= float(np.linalg.norm(u)) + 1e-12
                r_m = 0.05
                pos = np.asarray(ee_pos_world, dtype=np.float64)
                pc = _project_to_pixel(pipeline, pos)
                pu = _project_to_pixel(pipeline, pos + r_m * u)
                if pc is not None and pu is not None:
                    d = pu - pc
                    dn = float(np.linalg.norm(d))
                    if dn > 1e-3:
                        base = float(np.arctan2(d[1] / dn, d[0] / dn))
                        off_a = np.radians(rng.uniform(15.0, 55.0))
                        off_b = np.radians(rng.uniform(75.0, 140.0))
                        return _dir_from_angle(base + off_a), _dir_from_angle(base + off_b)
            except Exception:
                pass
        a1 = rng.uniform(0.0, 2.0 * np.pi)
        a2 = rng.uniform(0.0, 2.0 * np.pi)
        return _dir_from_angle(a1), _dir_from_angle(a2)

    trans_dir_a, trans_dir_b = _translation_distractor_dirs()

    options_def = [
        ("cw", gt_cw),
        ("ccw", not gt_cw),
        ("trans_a", False),
        ("trans_b", False),
    ]

    for out_i, in_i in enumerate(order):
        kind, is_gt = options_def[in_i]
        color_bgr = _q4_color_bgr(out_i)
        color_name = Q4_ARROW_COLOR_NAMES[out_i]
        if is_gt:
            gt_color = color_name

        if kind in ("cw", "ccw"):
            pts = cw_pts if kind == "cw" else ccw_pts
            _draw_rotation_arc_arrowhead(img, pts, color_bgr, w, h)
        else:
            d = trans_dir_a if kind == "trans_a" else trans_dir_b
            ex = int(np.clip(cx + d[0] * radius, 0, w - 1))
            ey = int(np.clip(cy + d[1] * radius, 0, h - 1))
            cv2.arrowedLine(img, (cx, cy), (ex, ey), color_bgr, 3,
                            tipLength=0.28, line_type=cv2.LINE_AA)

    cv2.circle(img, (cx, cy), 5, (255, 255, 255), -1, lineType=cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 5, (0, 0, 0), 1, lineType=cv2.LINE_AA)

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
    *,
    quiet: bool = False,
    ee_pos_before: Optional[np.ndarray] = None,
    ee_quat_before: Optional[np.ndarray] = None,
    ee_quat_after: Optional[np.ndarray] = None,
    uv_after: Optional[np.ndarray] = None,
    tip_before: Optional[np.ndarray] = None,
    axis_world: Optional[np.ndarray] = None,
) -> bool:
    """Draw rotation arc MCQ, query VLM, log result. Returns True if emitted."""
    _th, _tw = 300, 400
    mean_diff = float(np.mean(np.abs(
        cv2.resize(rgb_before, (_tw, _th)).astype(np.float32)
        - cv2.resize(rgb_after,  (_tw, _th)).astype(np.float32)
    )))
    if mean_diff < 3.0:
        if not quiet:
            print(f"    [WARN] Q4 rotation: before/after too similar (mean_diff={mean_diff:.2f}), skipping")
        return False

    cmd_cw = _resolve_gt_cw_from_command(pipeline, move_phase)
    gt_cw_source = "command" if cmd_cw is not None else "world_z"
    if cmd_cw is not None:
        gt_cw = cmd_cw
    pivot = (
        np.asarray(tip_before, dtype=np.float64).reshape(3)
        if tip_before is not None
        else _gripper_tip_from_ee(
            np.asarray(ee_pos_before, dtype=np.float64).reshape(3),
            np.asarray(ee_quat_before, dtype=np.float64).reshape(4),
        )
        if ee_pos_before is not None and ee_quat_before is not None
        else None
    )
    if cmd_cw is None and (
        ee_quat_before is not None
        and ee_quat_after is not None
        and pivot is not None
        and pipeline is not None
    ):
        resolved, gt_cw_source = _gt_cw_on_screen_from_quats(
            np.asarray(ee_quat_before, dtype=np.float64).reshape(4),
            np.asarray(ee_quat_after, dtype=np.float64).reshape(4),
            pivot,
            pipeline,
        )
        if resolved is None:
            if not quiet:
                print(
                    f"    [WARN] Q4 rotation: could not resolve CW/CCW "
                    f"({gt_cw_source}), skipping",
                    flush=True,
                )
            return False
        gt_cw = resolved
    if (
        ee_quat_before is not None
        and ee_quat_after is not None
        and pivot is not None
        and pipeline is not None
    ):
        detail = explain_rotation_gt_cw(
            np.asarray(ee_quat_before, dtype=np.float64).reshape(4),
            np.asarray(ee_quat_after, dtype=np.float64).reshape(4),
            pivot,
            pipeline,
        )
        print(
            f"    [INFO] Q4 rot GT verify ({move_phase}): "
            f"|R|={detail['rot_deg']:.1f}°  "
            f"axis_w={detail['axis_world']}  "
            f"signed={detail['signed_deg']:+.1f}°  "
            f"axis_cam_z={detail['axis_cam_z']:+.3f}  "
            f"+axis→{'CW' if detail['positive_is_cw'] else 'CCW'}  "
            f"→ GT={'CW' if gt_cw else 'CCW'} ({gt_cw_source})",
            flush=True,
        )
    elif cmd_cw is None:
        if not quiet:
            print(f"    [WARN] Q4 rotation: no command or pose GT for {move_phase}, skipping")
        return False

    annotated, gt_color = _draw_rotation_mcq(
        rgb_before, center_px, gt_cw,
        pipeline=pipeline,
        ee_pos_world=ee_pos_before,
        ee_quat_wxyz=ee_quat_before,
    )
    if gt_color is None:
        return False

    pair_img = _build_pair(annotated, rgb_after)

    task_desc = _task_description(pipeline)
    prompt = _ar_rotation_prompt(task_desc)

    try:
        raw = pipeline._query_vlm([annotated, rgb_after], prompt, use_history=False)  # noqa: SLF001
    except Exception as e:  # noqa: BLE001
        if not quiet:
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
        "gt_cw_source": gt_cw_source,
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
        f"rot={rot_deg:.1f}° {'CW' if gt_cw else 'CCW'} ({gt_cw_source})  "
        f"pred={pred_color}  GT={gt_color} "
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
    *,
    pipeline: Any = None,
) -> Tuple[np.ndarray, Optional[str]]:
    """
    Draw 4 arrows on rgb, all starting from origin_px.

    GT arrow  = direction of (gt_end_px - origin_px).
    Distractors at 90 / 180 / 270 degree offsets, shuffled into A-D.

    Returns (annotated_rgb_uint8, gt_color_name).
    """
    rng = _question_rng(pipeline) if pipeline is not None else np.random.default_rng()
    img = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]

    delta = gt_end_px - origin_px
    if np.linalg.norm(delta) < 1e-3:
        return rgb, None

    # GT angle in image space (image y is downward, so flip)
    gt_angle = np.arctan2(-delta[1], delta[0])
    offsets = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]   # 0 = GT

    order = list(range(4))
    rng.shuffle(order)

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


# ── main entry ───────────────────────────────────────────────────────────────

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
    debug: bool = False,
    quiet: bool = False,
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
        if not quiet:
            print("    [WARN] Q4: tip projection failed, skipping")
        return False

    # Skip if either frame has robot dominating the view with no visible object.
    if (
        robot_mask_frac_before is not None
        and object_visible_before is not None
        and _is_robot_dominated_no_object(robot_mask_frac_before, object_visible_before)
    ):
        if not quiet:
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
        if not quiet:
            print(
                f"    [WARN] Q4: after frame robot-dominated "
                f"(robot_frac={robot_mask_frac_after:.2f}, object_visible={object_visible_after}), skipping"
            )
        return False

    disp_px = float(np.linalg.norm(uv_after - uv_before))
    img_h, img_w = rgb_before.shape[:2]
    min_disp_px = max(20.0, min(img_h, img_w) * 0.06)

    # Rotation MCQ only when the task / move command says rotate (not incidental IK).
    if _rotation_mcq_allowed(pipeline, move_phase) and ee_quat_before is not None and ee_quat_after is not None:
        _rot_deg, _gt_cw_cam, _axis_world = _rotation_delta_signed_deg(ee_quat_before, ee_quat_after)
        if _rot_deg >= _ROTATION_MCQ_MIN_DEG and (_gt_cw_cam is not None or _resolve_gt_cw_from_command(pipeline, move_phase) is not None):
            _ee_pos_before = (
                np.asarray(ee_before, dtype=np.float64).reshape(-1)[:3]
                if ee_before is not None else None
            )
            return _emit_rotation_mcq(
                pipeline, rgb_before, rgb_after, uv_before,
                move_phase, move_substep_index, pair_gap_substeps,
                _rot_deg, bool(_gt_cw_cam), debug,
                quiet=quiet,
                ee_pos_before=_ee_pos_before,
                ee_quat_before=np.asarray(ee_quat_before, dtype=np.float64).reshape(4),
                ee_quat_after=np.asarray(ee_quat_after, dtype=np.float64).reshape(4),
                uv_after=uv_after,
                tip_before=(
                    np.asarray(tip_before, dtype=np.float64).reshape(3)
                    if tip_before is not None
                    else None
                ),
                axis_world=_axis_world,
            )
    elif not _rotation_mcq_allowed(pipeline, move_phase) and not quiet:
        print(
            f"    [INFO] Q4: {move_phase} no rotate in task command → translation MCQ only",
            flush=True,
        )

    # Translation MCQ when displacement is large enough.
    if disp_px < min_disp_px:
        if not quiet:
            print(f"    [WARN] Q4: displacement {disp_px:.1f}px < {min_disp_px:.1f}px threshold, skipping")
        return False

    # Skip when the before/after images are nearly pixel-identical (robot barely
    # moved or frames were captured at the same pose).
    _th, _tw = 300, 400
    _before_thumb = cv2.resize(rgb_before, (_tw, _th)).astype(np.float32)
    _after_thumb  = cv2.resize(rgb_after,  (_tw, _th)).astype(np.float32)
    mean_diff = float(np.mean(np.abs(_before_thumb - _after_thumb)))
    if mean_diff < 3.0:
        if not quiet:
            print(f"    [WARN] Q4: before/after too similar (mean_diff={mean_diff:.2f}), skipping")
        return False

    # ── draw arrows on before frame, build pair image ─────────────────────────
    annotated, gt_color = _draw_arrow_mcq(rgb_before, uv_before, uv_after, pipeline=pipeline)
    if gt_color is None:
        if not quiet:
            print("    [WARN] Q4: arrow drawing failed, skipping")
        return False

    pair_img = _build_pair(annotated, rgb_after)

    task_desc = _task_description(pipeline)
    prompt = _ar_translation_prompt(task_desc)

    try:
        raw = pipeline._query_vlm([annotated, rgb_after], prompt, use_history=False)  # noqa: SLF001
    except Exception as e:  # noqa: BLE001
        if not quiet:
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

    return True
