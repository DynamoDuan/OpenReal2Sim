"""Unit tests for settle-time question scheduling (Q4/Q5 pairing)."""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import numpy as np

from benchmark.pipeline.schedule.at_settle import (
    ArBeforeCandidate,
    FloatingAtSettleContext,
    SettleQuestionResult,
    SettleSnapshot,
    build_ar_backfill_pairs,
    build_settle_ar_candidates,
    run_ar_from_snaps,
    run_floating_at_settle,
    try_backfill_ar_for_settle,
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
            result = run_floating_at_settle(pipeline, _minimal_ctx(pair_ar_with_fd=pair))

    return mock_ar, fd_mod.run_batched_forward_dynamics, result


def test_pair_ar_with_fd_skips_q5_when_q4_skips():
    mock_ar, mock_fd, result = _run_with_mocks(ar_emits=False, pair=True)
    mock_ar.assert_called_once()
    mock_fd.assert_not_called()
    assert result == SettleQuestionResult(ar_emitted=False, fd_emitted=False)


def test_pair_ar_with_fd_runs_q5_when_q4_emits():
    mock_ar, mock_fd, result = _run_with_mocks(ar_emits=True, pair=True)
    mock_ar.assert_called_once()
    mock_fd.assert_called_once()
    assert result == SettleQuestionResult(ar_emitted=True, fd_emitted=True)


def test_unpaired_fd_runs_even_when_q4_skips():
    mock_ar, mock_fd, result = _run_with_mocks(ar_emits=False, pair=False)
    mock_ar.assert_called_once()
    mock_fd.assert_called_once()
    assert result == SettleQuestionResult(ar_emitted=False, fd_emitted=True)


def test_build_settle_ar_candidates_recent_first_deduped():
    s0 = SettleSnapshot(
        rgb=np.zeros((4, 4, 3), dtype=np.uint8),
        ee=np.zeros(3),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.zeros(3),
        uv=np.zeros(2),
        gripper_closed=True,
    )
    s1 = SettleSnapshot(
        rgb=np.ones((4, 4, 3), dtype=np.uint8),
        ee=np.ones(3),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.ones(3),
        uv=np.ones(2),
        gripper_closed=True,
    )
    cur = SettleSnapshot(
        rgb=np.full((4, 4, 3), 2, dtype=np.uint8),
        ee=np.full(3, 2.0),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.full(3, 2.0),
        uv=np.full(2, 2.0),
        gripper_closed=True,
    )
    hist = [("post_grasp", s0), ("grasping", s1), ("grasping", s1)]
    cands = build_settle_ar_candidates(cur, hist, max_candidates=4)
    assert [c.phase for c in cands] == ["grasping", "post_grasp"]
    assert [c.gap for c in cands] == [1, 2]


def test_build_settle_ar_candidates_skips_gripper_change():
    open_snap = SettleSnapshot(
        rgb=np.zeros((4, 4, 3), dtype=np.uint8),
        ee=np.zeros(3),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.zeros(3),
        uv=np.zeros(2),
        gripper_closed=False,
    )
    closed_snap = SettleSnapshot(
        rgb=np.ones((4, 4, 3), dtype=np.uint8),
        ee=np.ones(3),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.ones(3),
        uv=np.ones(2),
        gripper_closed=True,
    )
    cur = SettleSnapshot(
        rgb=np.full((4, 4, 3), 2, dtype=np.uint8),
        ee=np.full(3, 2.0),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.full(3, 2.0),
        uv=np.full(2, 2.0),
        gripper_closed=True,
    )
    hist = [("pre_grasp", open_snap), ("grasping", closed_snap)]
    cands = build_settle_ar_candidates(cur, hist, max_candidates=4)
    assert [c.phase for c in cands] == ["grasping"]
    assert [c.gap for c in cands] == [1]


def test_build_ar_backfill_pairs_skips_gripper_change():
    open_snap = SettleSnapshot(
        rgb=np.zeros((4, 4, 3), dtype=np.uint8),
        ee=np.zeros(3),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.zeros(3),
        uv=np.zeros(2),
        gripper_closed=False,
    )
    closed_snap = SettleSnapshot(
        rgb=np.ones((4, 4, 3), dtype=np.uint8),
        ee=np.ones(3),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.ones(3),
        uv=np.ones(2),
        gripper_closed=True,
    )
    cur = SettleSnapshot(
        rgb=np.full((4, 4, 3), 2, dtype=np.uint8),
        ee=np.full(3, 2.0),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.full(3, 2.0),
        uv=np.full(2, 2.0),
        gripper_closed=True,
    )
    hist = [("pre_grasp", open_snap), ("grasping", closed_snap)]
    pairs = build_ar_backfill_pairs(hist, cur, set(), after_phase_label="settle_2")
    assert all(p.before.snap.gripper_closed == p.after.gripper_closed for p in pairs)
    assert not any(p.before.phase == "pre_grasp" and p.after is cur for p in pairs)


def test_run_ar_from_snaps_skips_gripper_change():
    before = SettleSnapshot(
        rgb=np.zeros((4, 4, 3), dtype=np.uint8),
        ee=np.zeros(3),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.zeros(3),
        uv=np.zeros(2),
        gripper_closed=False,
    )
    after = SettleSnapshot(
        rgb=np.ones((4, 4, 3), dtype=np.uint8),
        ee=np.ones(3),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.ones(3),
        uv=np.ones(2),
        gripper_closed=True,
    )
    with patch(
        "benchmark.pipeline.questions.action_recognition.run_action_recognition_question",
    ) as mock_ar:
        ok = run_ar_from_snaps(
            MagicMock(),
            before,
            after,
            move_phase="grasping",
            step_idx=0,
        )
    assert ok is False
    mock_ar.assert_not_called()


def test_build_ar_backfill_pairs_includes_cross_history():
    snaps = []
    for i in range(3):
        snaps.append(
            SettleSnapshot(
                rgb=np.full((4, 4, 3), i, dtype=np.uint8),
                ee=np.full(3, float(i)),
                ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
                tip=np.full(3, float(i)),
                uv=np.full(2, float(i)),
            )
        )
    hist = [("s0", snaps[0]), ("s1", snaps[1])]
    cur = snaps[2]
    settle_pairs = build_ar_backfill_pairs(hist, cur, set(), after_phase_label="settle_2")
    assert settle_pairs[0].after is cur
    assert settle_pairs[0].before.phase == "s1"
    assert not any(p.after is snaps[1] and p.before.phase == "s0" for p in settle_pairs)

    all_pairs = build_ar_backfill_pairs(
        hist, cur, set(), after_phase_label="settle_2", include_cross_history=True,
    )
    assert any(p.after is snaps[1] and p.before.phase == "s0" for p in all_pairs)


def test_try_backfill_ar_for_settle_emits_once():
    pipeline = MagicMock()
    before = SettleSnapshot(
        rgb=np.zeros((4, 4, 3), dtype=np.uint8),
        ee=np.zeros(3),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.zeros(3),
        uv=np.zeros(2),
    )
    mid = SettleSnapshot(
        rgb=np.ones((4, 4, 3), dtype=np.uint8),
        ee=np.ones(3),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.ones(3),
        uv=np.ones(2),
    )
    hist = [("s0", before), ("s1", mid)]
    cur = SettleSnapshot(
        rgb=np.full((4, 4, 3), 2, dtype=np.uint8),
        ee=np.full(3, 2.0),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.full(3, 2.0),
        uv=np.full(2, 2.0),
    )
    with patch(
        "benchmark.pipeline.schedule.at_settle.run_ar_from_snaps",
        side_effect=[False, True],
    ) as mock_run:
        ok = try_backfill_ar_for_settle(
            pipeline,
            after_snap=cur,
            snap_history=hist,
            step_idx=1,
            phase="settle_1",
        )
    assert ok is True
    assert mock_run.call_count == 2


def test_build_settle_ar_candidates_prefers_previous_settle():
    s0 = SettleSnapshot(
        rgb=np.zeros((4, 4, 3), dtype=np.uint8),
        ee=np.zeros(3),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.zeros(3),
        uv=np.zeros(2),
        gripper_closed=True,
    )
    s1 = SettleSnapshot(
        rgb=np.ones((4, 4, 3), dtype=np.uint8),
        ee=np.ones(3),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.ones(3),
        uv=np.ones(2),
        gripper_closed=True,
    )
    cur = SettleSnapshot(
        rgb=np.full((4, 4, 3), 2, dtype=np.uint8),
        ee=np.full(3, 2.0),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.full(3, 2.0),
        uv=np.full(2, 2.0),
        gripper_closed=True,
    )
    hist = [
        ("closed_loop_settle_0", s0),
        ("closed_loop_settle_1", s1),
    ]
    cands = build_settle_ar_candidates(cur, hist, max_candidates=4, step_idx=2)
    assert cands[0].phase == "closed_loop_settle_1"
    assert cands[0].snap is s1


def test_build_settle_ar_candidates_skips_used_before_ids():
    s0 = SettleSnapshot(
        rgb=np.zeros((4, 4, 3), dtype=np.uint8),
        ee=np.zeros(3),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.zeros(3),
        uv=np.zeros(2),
        gripper_closed=True,
    )
    s1 = SettleSnapshot(
        rgb=np.ones((4, 4, 3), dtype=np.uint8),
        ee=np.ones(3),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.ones(3),
        uv=np.ones(2),
        gripper_closed=True,
    )
    cur = SettleSnapshot(
        rgb=np.full((4, 4, 3), 2, dtype=np.uint8),
        ee=np.full(3, 2.0),
        ee_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        tip=np.full(3, 2.0),
        uv=np.full(2, 2.0),
        gripper_closed=True,
    )
    hist = [("closed_loop_settle_0", s0), ("grasping", s1)]
    used = {id(s0)}
    cands = build_settle_ar_candidates(cur, hist, max_candidates=4, used_before_ids=used)
    assert all(id(c.snap) != id(s0) for c in cands)
    assert cands[0].phase == "grasping"
