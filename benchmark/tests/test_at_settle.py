"""Unit tests for settle-time question scheduling (Q4/Q5 pairing)."""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import numpy as np

from benchmark.pipeline.schedule.at_settle import (
    ArBeforeCandidate,
    FloatingAtSettleContext,
    SettleSnapshot,
    build_settle_ar_candidates,
    run_floating_at_settle,
)


def _minimal_ctx(**overrides) -> FloatingAtSettleContext:
    base = dict(
        step_idx=0,
        rgb_before=np.zeros((8, 8, 3), dtype=np.uint8),
        action_recognition=True,
        forward_dynamics=True,
        pair_ar_with_fd=True,
        spatial=False,
        point_labeling=False,
        task_completion=False,
        after_snap=SettleSnapshot(
            rgb=np.ones((8, 8, 3), dtype=np.uint8),
            ee=np.zeros(3),
            ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
            tip=np.zeros(3),
            uv=np.array([4.0, 4.0]),
        ),
    )
    base.update(overrides)
    return FloatingAtSettleContext(**base)


def _run_with_mocks(*, ar_emits: bool, pair: bool):
    fd_mod = ModuleType("benchmark.pipeline.questions.forward_dynamics.question")
    fd_mod.run_batched_forward_dynamics = MagicMock()
    pipeline = MagicMock()
    pipeline.action_recognition_frequency = 1

    with patch(
        "benchmark.pipeline.questions.action_recognition.run_action_recognition_question",
        return_value=ar_emits,
    ) as mock_ar:
        with patch.dict(sys.modules, {fd_mod.__name__: fd_mod}):
            run_floating_at_settle(pipeline, _minimal_ctx(pair_ar_with_fd=pair))

    return mock_ar, fd_mod.run_batched_forward_dynamics


def test_pair_ar_with_fd_skips_q5_when_q4_skips():
    mock_ar, mock_fd = _run_with_mocks(ar_emits=False, pair=True)
    mock_ar.assert_called_once()
    mock_fd.assert_not_called()


def test_pair_ar_with_fd_runs_q5_when_q4_emits():
    mock_ar, mock_fd = _run_with_mocks(ar_emits=True, pair=True)
    mock_ar.assert_called_once()
    mock_fd.assert_called_once()


def test_unpaired_fd_runs_even_when_q4_skips():
    mock_ar, mock_fd = _run_with_mocks(ar_emits=False, pair=False)
    mock_ar.assert_called_once()
    mock_fd.assert_called_once()


def test_build_settle_ar_candidates_recent_first_deduped():
    s0 = SettleSnapshot(
        rgb=np.zeros((4, 4, 3), dtype=np.uint8),
        ee=np.zeros(3),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.zeros(3),
        uv=np.zeros(2),
    )
    s1 = SettleSnapshot(
        rgb=np.ones((4, 4, 3), dtype=np.uint8),
        ee=np.ones(3),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.ones(3),
        uv=np.ones(2),
    )
    cur = SettleSnapshot(
        rgb=np.full((4, 4, 3), 2, dtype=np.uint8),
        ee=np.full(3, 2.0),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.full(3, 2.0),
        uv=np.full(2, 2.0),
    )
    hist = [("post_grasp", s0), ("grasping", s1), ("grasping", s1)]
    cands = build_settle_ar_candidates(cur, hist, max_candidates=4)
    assert [c.phase for c in cands] == ["grasping", "post_grasp"]
    assert [c.gap for c in cands] == [1, 2]
