"""Unit tests for grasp/holding heuristics (no sim required)."""

from __future__ import annotations

import numpy as np

from benchmark.pipeline.execution.holding import (
    CONTACT_HOLD_FORCE_N,
    verifier_holding,
)


class _FakeManip:
    def __init__(self, *, contact_hold: bool, finger_pos: float):
        self._contact_hold = contact_hold
        self.robot_gripper_cfg = type("Cfg", (), {"joint_ids": [0, 1]})()
        self.robot = type(
            "Robot",
            (),
            {"data": type("Data", (), {"joint_pos": np.array([[finger_pos, finger_pos]])})()},
        )()

    def holding_is_success(self, force_threshold: float = 2.0):
        import torch

        return torch.tensor([self._contact_hold])

    def fingertip_object_contact_forces(self):
        val = 5.0 if self._contact_hold else 0.1
        return float(val), float(val)


class _FakePipeline:
    def __init__(
        self,
        *,
        contact_hold: bool,
        finger_pos: float,
        ee_pos,
        obj_pos,
        manip=None,
    ):
        self.manip = manip or _FakeManip(contact_hold=contact_hold, finger_pos=finger_pos)
        self._ee = np.asarray(ee_pos, dtype=np.float64)
        self._obj = np.asarray(obj_pos, dtype=np.float64)

    def get_ee_pose(self):
        return self._ee, np.array([1.0, 0.0, 0.0, 0.0])

    def get_object_pose(self):
        return self._obj


def test_no_object_contact_is_not_holding():
    """Weak finger↔object contact after drop must not count as grasp."""
    obj0 = np.array([2.43, -1.48, 0.107])
    pipe = _FakePipeline(
        contact_hold=False,
        finger_pos=0.0,
        ee_pos=np.array([2.43, -1.48, 0.25]),
        obj_pos=np.array([2.43, -1.48, 0.107]),
    )
    assert verifier_holding(pipe, object_com_initial=obj0) is False


def test_dual_contact_while_lifted_is_holding():
    obj0 = np.array([2.43, -1.48, 0.107])
    pipe = _FakePipeline(
        contact_hold=True,
        finger_pos=0.0,
        ee_pos=np.array([2.43, -1.48, 0.25]),
        obj_pos=np.array([2.43, -1.48, 0.127]),
    )
    assert verifier_holding(pipe, object_com_initial=obj0) is True


def test_open_gripper_is_not_holding_even_with_contact():
    obj0 = np.array([2.43, -1.48, 0.107])
    pipe = _FakePipeline(
        contact_hold=True,
        finger_pos=0.04,
        ee_pos=np.array([2.43, -1.48, 0.25]),
        obj_pos=np.array([2.43, -1.48, 0.12]),
    )
    assert verifier_holding(pipe, object_com_initial=obj0) is False


def test_weak_contact_after_drop_is_not_holding():
    """Idle ~0.2 N fingertip noise must not count as grasp (threshold is 2 N)."""
    obj0 = np.array([2.43, -1.48, 0.107])
    pipe = _FakePipeline(
        contact_hold=False,
        finger_pos=0.0,
        ee_pos=np.array([2.43, -1.48, 0.25]),
        obj_pos=np.array([2.43, -1.48, 0.107]),
    )
    assert verifier_holding(pipe, object_com_initial=obj0) is False


def test_elevated_shelf_object_contact_is_holding():
    """Shelf object: holding is contact-only (no Z-height check)."""
    obj0 = np.array([2.70, -2.09, 0.243])
    pipe = _FakePipeline(
        contact_hold=True,
        finger_pos=0.0,
        ee_pos=np.array([2.70, -2.09, 0.35]),
        obj_pos=np.array([2.70, -2.09, 0.2486]),
    )
    assert verifier_holding(pipe, object_com_initial=obj0) is True


def test_contact_threshold_constant():
    assert CONTACT_HOLD_FORCE_N == 2.0


def test_parse_planner_json_fields_vlm_error_returns_stay():
    from benchmark.pipeline.execution.grid import parse_planner_json_fields

    parsed = parse_planner_json_fields("ERROR: HTTP 500", grid_n=10)
    assert parsed["move"] == "stay"
    assert parsed["success_state"] == "unknown"
