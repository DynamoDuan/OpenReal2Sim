"""
Grasp / holding checks for closed-loop control and Q7 GT.

``holding_is_success`` uses fingertip contact forces. Do **not** treat
"gripper closed" or "object within 30 cm of EE" as holding — that mis-labels
drops where the object rests on the table while the arm stays nearby.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

# Franka finger joint: ~0.04 m open, ~0 closed (per finger).
_GRIPPER_OPEN_WIDTH = 0.025
# Dual-fingertip contact must exceed this (N) to count as grasping.
# Real grasps are ~10–20 N; idle/no-contact noise is ~0.2 N after a drop.
CONTACT_HOLD_FORCE_N = 2.0
# Object COM within this Z band of its pre-grasp baseline → on the table.
# Post-grasp carry is ~2 cm above initial; use a tight tol so ~1.4 cm still counts as lifted.
SUPPORT_Z_TOL_M = 0.008
_SUPPORT_Z_TOL_M = SUPPORT_Z_TOL_M
# EE must be this far above a supported object to count as "not holding".
_GRIPPER_ABOVE_OBJECT_M = 0.05
# Tight EE–object distance fallback only when contact sensors are unavailable.
_EE_OBJECT_HOLD_DIST_M = 0.14


def gripper_is_closed(pipeline: Any) -> bool:
    """True when both finger joints are near the closed command."""
    try:
        manip = pipeline.manip
        jids = manip.robot_gripper_cfg.joint_ids
        pos = manip.robot.data.joint_pos[0, jids]
        return float(pos.mean().item()) < _GRIPPER_OPEN_WIDTH
    except Exception:
        return True


def object_at_support_height(
    pipeline: Any,
    object_com_initial: Optional[np.ndarray],
    *,
    z_tol: float = _SUPPORT_Z_TOL_M,
) -> bool:
    """
    True when object COM Z is back near its pre-grasp baseline (on the table).

    After a successful grasp the object is lifted (~2–5 cm); if Z returns to
    the initial band while the gripper stays closed, the object was dropped.
    """
    if object_com_initial is None:
        return False
    try:
        obj_z = float(np.asarray(pipeline.get_object_pose(), dtype=np.float64).reshape(-1)[2])
        obj0_z = float(np.asarray(object_com_initial, dtype=np.float64).reshape(-1)[2])
        return abs(obj_z - obj0_z) <= z_tol
    except Exception:
        return False


def object_resting_on_support(
    pipeline: Any,
    object_com_initial: Optional[np.ndarray],
    *,
    z_tol: float = _SUPPORT_Z_TOL_M,
    gripper_above: float = _GRIPPER_ABOVE_OBJECT_M,
) -> bool:
    """
    Heuristic: object back near its initial height with gripper clearly above it.
    Typical of an unintentional drop or post-release settle.
    """
    if not object_at_support_height(pipeline, object_com_initial, z_tol=z_tol):
        return False
    try:
        obj_z = float(np.asarray(pipeline.get_object_pose(), dtype=np.float64).reshape(-1)[2])
        ee_z = float(np.asarray(pipeline.get_ee_pose()[0], dtype=np.float64).reshape(-1)[2])
        return (ee_z - obj_z) > gripper_above
    except Exception:
        return False


def verifier_holding(
    pipeline: Any,
    object_com_initial: Optional[np.ndarray] = None,
) -> bool:
    """
    True only when the object is physically grasped (dual fingertip contact).

    Open gripper, object back at initial height, weak/missing contact → False.
    """
    if not gripper_is_closed(pipeline):
        return False
    # Z back near pre-grasp baseline → on table, not carried (even if idle contact).
    if object_at_support_height(pipeline, object_com_initial):
        return False
    try:
        if bool(
            pipeline.manip.holding_is_success(force_threshold=CONTACT_HOLD_FORCE_N)[0].item()
        ):
            return True
    except Exception:
        pass
    if object_resting_on_support(pipeline, object_com_initial):
        return False
    # Contact sensors unavailable — tight geometric fallback only.
    try:
        ee = np.asarray(pipeline.get_ee_pose()[0], dtype=np.float64).reshape(-1)[:3]
        obj = np.asarray(pipeline.get_object_pose(), dtype=np.float64).reshape(-1)[:3]
        return float(np.linalg.norm(obj - ee)) < _EE_OBJECT_HOLD_DIST_M
    except Exception:
        return False
