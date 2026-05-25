"""
Grasp / holding checks for closed-loop control and Q7 GT.

Uses dual-fingertip contact **filtered to the manipulated object**
(``force_matrix_w`` via ContactSensor ``filter_prim_paths_expr``).
Do **not** treat "gripper closed" or "object within 30 cm of EE" as holding.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

# Franka finger joint: ~0.04 m open, ~0 closed (per finger).
_GRIPPER_OPEN_WIDTH = 0.04
# Below this → closed (allow settle slack above fully shut).
_GRIPPER_CLOSED_MAX = 0.038
# Dual-fingertip contact must exceed this (N) to count as grasping.
# Real grasps are ~10–20 N; idle/no-contact noise is ~0.2 N after a drop.
CONTACT_HOLD_FORCE_N = 2.0
# Tight EE–object distance fallback only when contact sensors are unavailable.
_EE_OBJECT_HOLD_DIST_M = 0.14


def gripper_is_closed(pipeline: Any) -> bool:
    """True when both finger joints are near the closed command."""
    try:
        manip = pipeline.manip
        jids = manip.robot_gripper_cfg.joint_ids
        pos = manip.robot.data.joint_pos[0, jids]
        return float(pos.mean().item()) < _GRIPPER_CLOSED_MAX
    except Exception:
        return True


def gripper_is_open(pipeline: Any) -> bool:
    """True when fingers are clearly open (post-release)."""
    try:
        manip = pipeline.manip
        jids = manip.robot_gripper_cfg.joint_ids
        pos = manip.robot.data.joint_pos[0, jids]
        return float(pos.mean().item()) >= _GRIPPER_OPEN_WIDTH
    except Exception:
        return False


def fingertip_object_contact_forces(pipeline: Any) -> Optional[Tuple[float, float]]:
    """Left/right finger force (N) against the manipulated object, or None."""
    try:
        f_left, f_right = pipeline.manip.fingertip_object_contact_forces()
        return float(f_left), float(f_right)
    except Exception:
        return None


def _fingertip_contact_holding(pipeline: Any) -> Optional[bool]:
    """True/False from object-filtered contact sensors, or None if unavailable."""
    try:
        return bool(
            pipeline.manip.holding_is_success(force_threshold=CONTACT_HOLD_FORCE_N)[0].item()
        )
    except Exception:
        return None


def verifier_holding(
    pipeline: Any,
    object_com_initial: Optional[np.ndarray] = None,
) -> bool:
    """
    True when dual fingertip↔object contact exceeds threshold.

    Strong object contact wins over finger-joint heuristics (settle jitter can
    read the gripper as slightly open while contact remains ~10–60 N).
    """
    del object_com_initial
    if gripper_is_open(pipeline):
        return False
    forces = fingertip_object_contact_forces(pipeline)
    if forces is not None:
        f_l, f_r = forces
        if f_l > CONTACT_HOLD_FORCE_N and f_r > CONTACT_HOLD_FORCE_N:
            return True
        if not gripper_is_closed(pipeline):
            return False
        return False
    # Contact sensors unavailable — tight geometric fallback only.
    try:
        ee = np.asarray(pipeline.get_ee_pose()[0], dtype=np.float64).reshape(-1)[:3]
        obj = np.asarray(pipeline.get_object_pose(), dtype=np.float64).reshape(-1)[:3]
        return float(np.linalg.norm(obj - ee)) < _EE_OBJECT_HOLD_DIST_M
    except Exception:
        return False
