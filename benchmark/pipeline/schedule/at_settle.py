"""
Question scheduling at kinematic settle nodes (robot stopped, stable frame).

Questions here depend only on the CURRENT scene state, so they can fire at
any settle node between IK moves:
  Q2  spatial_relation    (where is the object relative to the robot?)
  Q3  point_labeling      (which pixels are on the object?)
  Q4  action_recognition  (what motion just happened? needs before/after frames)
  Q5  forward_dynamics    (predict physics from current state)
  Q7  task_completion     (in progress / complete success / complete failure)

NOT here — see schedule/post_episode.py:
  Q6  temporal_ordering   — needs the full episode frame sequence
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import numpy as np


@dataclass
class SettleSnapshot:
    """RGB + EEF pose + EE-offset tip + pixel anchor captured at one sim instant."""

    rgb: np.ndarray
    ee: np.ndarray
    ee_quat: np.ndarray
    tip: np.ndarray
    uv: np.ndarray
    anchor_label: str = "Zp"
    robot_mask_frac: float = 0.0
    object_visible: bool = True
    robot_mask: Optional[np.ndarray] = None
    # True = fingers closed, False = open; used to avoid Q4 pairs across grasp/release.
    gripper_closed: Optional[bool] = None


@dataclass
class ArBeforeCandidate:
    """One before-frame entry in the settle-level Q4 candidate pool."""

    phase: str
    snap: SettleSnapshot
    gap: int = 1


@dataclass
class ArBackfillPair:
    """One before→after snapshot pair for Q4 backfill."""

    before: ArBeforeCandidate
    after: SettleSnapshot
    after_phase: str


@dataclass
class SettleQuestionResult:
    """Which floating question families actually emitted at one settle."""

    ar_emitted: bool = False
    fd_emitted: bool = False


@dataclass
class FloatingAtSettleContext:
    """One settle node after motion has stopped."""

    step_idx: int = 0
    phase: str = "settle"
    rgb_before: Optional[np.ndarray] = None
    ee_before: Optional[np.ndarray] = None
    tip_before: Optional[np.ndarray] = None
    uv_before: Optional[np.ndarray] = None   # gripper anchor pixel at before time
    ee_quat_before: Optional[np.ndarray] = None
    robot_mask_frac_before: Optional[float] = None
    object_visible_before: Optional[bool] = None
    robot_mask_before: Optional[np.ndarray] = None
    # Gap-2 fallback: snapshot from the settle node *before* rgb_before
    rgb_before_prev: Optional[np.ndarray] = None
    ee_before_prev: Optional[np.ndarray] = None
    tip_before_prev: Optional[np.ndarray] = None
    uv_before_prev: Optional[np.ndarray] = None
    ee_quat_before_prev: Optional[np.ndarray] = None
    robot_mask_frac_before_prev: Optional[float] = None
    object_visible_before_prev: Optional[bool] = None
    robot_mask_before_prev: Optional[np.ndarray] = None
    task_description: str = ""
    # Which families to emit (caller may override per phase)
    spatial: bool = True
    point_labeling: bool = True
    action_recognition: bool = True
    forward_dynamics: bool = True
    forward_dynamics_only_first: bool = True
    # When True and both Q4/Q5 are enabled, emit Q5 only if Q4 actually fired.
    pair_ar_with_fd: bool = False
    point_labeling_while_holding: bool = True
    # Q7 task completion (on whenever floating Q2–Q5 run)
    task_completion: bool = True
    task_completion_gt: str = "in_progress"  # "in_progress" / "complete_success" / "complete_failure"
    # Save Q4 debug panels (3-panel: before+dot / after+dot / before+arrows)
    action_recognition_debug: bool = False
    # Current settle snapshot (rgb/ee/tip/uv already synced); avoids re-read in Q4.
    after_snap: Optional[SettleSnapshot] = None
    # Optional Q4 phase labels for gap-1 / gap-2 before frames (e.g. grasping, post_grasp).
    phase_before: Optional[str] = None
    phase_before_prev: Optional[str] = None
    # Ordered before-frame pool (recent → older). Each valid pair may emit Q4.
    before_candidates: List[ArBeforeCandidate] = field(default_factory=list)


def _gripper_states_compatible(
    before: SettleSnapshot,
    after: SettleSnapshot,
) -> bool:
    """Reject Q4 pairs that span a gripper open/close change."""
    b = before.gripper_closed
    a = after.gripper_closed
    if b is None or a is None:
        return True
    return b == a


def build_settle_ar_candidates(
    cur_snap: SettleSnapshot,
    snap_history: List[Tuple[str, SettleSnapshot]],
    *,
    max_candidates: int = 8,
    step_idx: Optional[int] = None,
    used_before_ids: Optional[set[int]] = None,
) -> List[ArBeforeCandidate]:
    """Build deduped before→current settle Q4 pairs, most-recent history first."""
    used_before = used_before_ids or set()
    seen: set[int] = set()
    out: List[ArBeforeCandidate] = []
    cur_id = id(cur_snap)

    def _append(phase: str, snap: SettleSnapshot, gap: int) -> bool:
        sid = id(snap)
        if sid == cur_id or sid in seen or sid in used_before:
            return False
        if not _gripper_states_compatible(snap, cur_snap):
            return False
        seen.add(sid)
        out.append(ArBeforeCandidate(phase=phase, snap=snap, gap=gap))
        return True

    # Prefer the immediately previous closed-loop settle (1:1 with per-step Q5).
    if step_idx is not None and int(step_idx) > 0:
        prev_label = f"closed_loop_settle_{int(step_idx) - 1}"
        for phase, snap in reversed(snap_history):
            if phase == prev_label:
                _append(phase, snap, 1)
                break

    for phase, snap in reversed(snap_history):
        if len(out) >= max(1, int(max_candidates)):
            break
        _append(phase, snap, len(out) + 1)
    return out


def _ar_pair_key(before: SettleSnapshot, after: SettleSnapshot) -> Tuple[int, int]:
    return (id(before), id(after))


def build_ar_backfill_pairs(
    snap_history: List[Tuple[str, SettleSnapshot]],
    after_snap: SettleSnapshot,
    used_pairs: set[Tuple[int, int]],
    *,
    after_phase_label: str = "backfill_settle",
    used_before_ids: Optional[set[int]] = None,
    include_cross_history: bool = False,
) -> List[ArBackfillPair]:
    """
    Extra before→after pairs when settle Q4 failed but Q5 ran.

    Default (settle backfill): historical before → current after only, so Q4
    matches the same moment as Q5 at that settle.

    Episode backfill may set ``include_cross_history=True`` for unused
    chronological pairs anywhere in the episode.
    """
    out: List[ArBackfillPair] = []
    seen: set[Tuple[int, int]] = set()
    used_before = used_before_ids or set()
    hist = list(snap_history)
    n = len(hist)
    cur_id = id(after_snap)

    for i in range(n - 1, -1, -1):
        phase_b, snap_b = hist[i]
        key = _ar_pair_key(snap_b, after_snap)
        if key[0] == cur_id or key in used_pairs or key in seen:
            continue
        if id(snap_b) in used_before:
            continue
        if not _gripper_states_compatible(snap_b, after_snap):
            continue
        seen.add(key)
        out.append(
            ArBackfillPair(
                before=ArBeforeCandidate(phase=phase_b, snap=snap_b, gap=n - i),
                after=after_snap,
                after_phase=after_phase_label,
            )
        )

    if not include_cross_history:
        return out

    cross: List[Tuple[int, ArBackfillPair]] = []
    for j in range(n - 1, 0, -1):
        phase_a, snap_a = hist[j]
        for i in range(j - 1, -1, -1):
            phase_b, snap_b = hist[i]
            key = _ar_pair_key(snap_b, snap_a)
            if key in used_pairs or key in seen:
                continue
            if id(snap_b) in used_before:
                continue
            if not _gripper_states_compatible(snap_b, snap_a):
                continue
            seen.add(key)
            cross.append(
                (
                    j,
                    ArBackfillPair(
                        before=ArBeforeCandidate(phase=phase_b, snap=snap_b, gap=j - i),
                        after=snap_a,
                        after_phase=phase_a,
                    ),
                )
            )
    cross.sort(key=lambda item: (item[1].before.gap, -item[0]))
    out.extend(pair for _, pair in cross)
    return out


def build_episode_ar_backfill_pairs(
    snap_history: List[Tuple[str, SettleSnapshot]],
    used_pairs: set[Tuple[int, int]],
    *,
    used_before_ids: Optional[set[int]] = None,
) -> List[ArBackfillPair]:
    """All unused chronological pairs in snap history (recent + short gap first)."""
    used_before = used_before_ids or set()
    hist = list(snap_history)
    pairs: List[Tuple[int, ArBackfillPair]] = []
    seen: set[Tuple[int, int]] = set()
    for j in range(len(hist) - 1, 0, -1):
        phase_a, snap_a = hist[j]
        for i in range(j - 1, -1, -1):
            phase_b, snap_b = hist[i]
            key = _ar_pair_key(snap_b, snap_a)
            if key in used_pairs or key in seen:
                continue
            if id(snap_b) in used_before:
                continue
            if not _gripper_states_compatible(snap_b, snap_a):
                continue
            seen.add(key)
            pairs.append(
                (
                    j,
                    ArBackfillPair(
                        before=ArBeforeCandidate(phase=phase_b, snap=snap_b, gap=j - i),
                        after=snap_a,
                        after_phase=phase_a,
                    ),
                )
            )
    pairs.sort(key=lambda item: (item[1].before.gap, -item[0]))
    return [pair for _, pair in pairs]


def _register_ar_pair(
    used_pairs: Optional[set[Tuple[int, int]]],
    before: SettleSnapshot,
    after: SettleSnapshot,
    used_before_ids: Optional[set[int]] = None,
) -> None:
    if used_pairs is not None:
        used_pairs.add(_ar_pair_key(before, after))
    if used_before_ids is not None:
        used_before_ids.add(id(before))


def try_backfill_ar_for_settle(
    pipeline: Any,
    *,
    after_snap: SettleSnapshot,
    snap_history: List[Tuple[str, SettleSnapshot]],
    step_idx: int,
    phase: str = "backfill_settle",
    used_pairs: Optional[set[Tuple[int, int]]] = None,
    used_before_ids: Optional[set[int]] = None,
    debug: bool = False,
) -> bool:
    """Emit one Q4 from extended snapshot pairs when settle Q4 failed but Q5 ran."""
    for pair in build_ar_backfill_pairs(
        snap_history,
        after_snap,
        used_pairs or set(),
        after_phase_label=phase,
        used_before_ids=used_before_ids,
        include_cross_history=False,
    ):
        if run_ar_from_snaps(
            pipeline,
            pair.before.snap,
            pair.after,
            move_phase=f"backfill_{pair.before.phase}_to_{pair.after_phase}",
            step_idx=step_idx,
            pair_gap_substeps=pair.before.gap,
            debug=debug,
            quiet=True,
        ):
            _register_ar_pair(used_pairs, pair.before.snap, pair.after, used_before_ids)
            print(
                f"    [INFO] Q4 backfill at step {step_idx}: "
                f"{pair.before.phase} -> {pair.after_phase} (gap={pair.before.gap})",
                flush=True,
            )
            return True
    return False


def try_backfill_ar_episode(
    pipeline: Any,
    snap_history: List[Tuple[str, SettleSnapshot]],
    deficit: int,
    *,
    used_pairs: Optional[set[Tuple[int, int]]] = None,
    used_before_ids: Optional[set[int]] = None,
    debug: bool = False,
) -> int:
    """Emit up to ``deficit`` extra Q4 questions from unused history pairs."""
    if deficit <= 0:
        return 0
    emitted = 0
    for pair in build_episode_ar_backfill_pairs(
        snap_history,
        used_pairs or set(),
        used_before_ids=used_before_ids,
    ):
        if emitted >= deficit:
            break
        if run_ar_from_snaps(
            pipeline,
            pair.before.snap,
            pair.after,
            move_phase=f"backfill_{pair.before.phase}_to_{pair.after_phase}",
            step_idx=9000 + emitted,
            pair_gap_substeps=pair.before.gap,
            debug=debug,
            quiet=True,
        ):
            _register_ar_pair(used_pairs, pair.before.snap, pair.after, used_before_ids)
            emitted += 1
            print(
                f"    [INFO] Q4 episode backfill #{emitted}: "
                f"{pair.before.phase} -> {pair.after_phase} (gap={pair.before.gap})",
                flush=True,
            )
    return emitted


def _legacy_before_candidates(
    ctx: FloatingAtSettleContext,
    phase: str,
) -> List[ArBeforeCandidate]:
    """Fallback when caller passes rgb_before / rgb_before_prev instead of a pool."""
    out: List[ArBeforeCandidate] = []

    def _one(
        rgb: Optional[np.ndarray],
        ee: Optional[np.ndarray],
        tip: Optional[np.ndarray],
        uv: Optional[np.ndarray],
        ee_quat: Optional[np.ndarray],
        robot_mask_frac: Optional[float],
        object_visible: Optional[bool],
        robot_mask: Optional[np.ndarray],
        phase_label: Optional[str],
        gap: int,
    ) -> None:
        if rgb is None:
            return
        ee_arr = np.asarray(ee if ee is not None else np.zeros(3), dtype=np.float64).reshape(3)
        quat_arr = np.asarray(
            ee_quat if ee_quat is not None else np.array([1.0, 0.0, 0.0, 0.0]),
            dtype=np.float64,
        ).reshape(4)
        tip_arr = np.asarray(tip if tip is not None else ee_arr, dtype=np.float64).reshape(3)
        uv_arr = np.asarray(uv if uv is not None else np.zeros(2), dtype=np.float64).reshape(2)
        out.append(
            ArBeforeCandidate(
                phase=phase_label or phase,
                snap=SettleSnapshot(
                    rgb=rgb,
                    ee=ee_arr,
                    ee_quat=quat_arr,
                    tip=tip_arr,
                    uv=uv_arr,
                    robot_mask_frac=float(robot_mask_frac or 0.0),
                    object_visible=bool(object_visible if object_visible is not None else True),
                    robot_mask=robot_mask,
                ),
                gap=gap,
            )
        )

    _one(
        ctx.rgb_before,
        ctx.ee_before,
        ctx.tip_before,
        ctx.uv_before,
        ctx.ee_quat_before,
        ctx.robot_mask_frac_before,
        ctx.object_visible_before,
        ctx.robot_mask_before,
        ctx.phase_before,
        1,
    )
    _one(
        ctx.rgb_before_prev,
        ctx.ee_before_prev,
        ctx.tip_before_prev,
        ctx.uv_before_prev,
        ctx.ee_quat_before_prev,
        ctx.robot_mask_frac_before_prev,
        ctx.object_visible_before_prev,
        ctx.robot_mask_before_prev,
        ctx.phase_before_prev,
        2,
    )
    return out


def _resolve_before_candidates(ctx: FloatingAtSettleContext, phase: str) -> List[ArBeforeCandidate]:
    if ctx.before_candidates:
        return list(ctx.before_candidates)
    return _legacy_before_candidates(ctx, phase)


def _is_holding(pipeline: Any, object_com_initial: Optional[np.ndarray] = None) -> bool:
    from benchmark.pipeline.execution.holding import verifier_holding

    return verifier_holding(pipeline, object_com_initial=object_com_initial)


def run_floating_at_settle(
    pipeline: Any,
    ctx: FloatingAtSettleContext,
    *,
    scene: Any = None,
    task_config: Optional[dict] = None,
    task_key: str = "",
    point_labeling_rng: Optional[np.random.Generator] = None,
    forward_dynamics_rng: Optional[np.random.Generator] = None,
    used_ar_pair_ids: Optional[set[Tuple[int, int]]] = None,
    used_ar_before_ids: Optional[set[int]] = None,
) -> SettleQuestionResult:
    """
    Run floating question families on a **stable** frame (never inside IK substeps).

    ``scene`` / ``task_config`` / ``task_key`` fall back to attributes on ``pipeline``:
    ``settle_scene``, ``settle_task_config``, ``settle_task_key``.
    """
    scene = scene if scene is not None else getattr(pipeline, "settle_scene", None)
    task_config = task_config if task_config is not None else getattr(pipeline, "settle_task_config", None)
    task_key = task_key or getattr(pipeline, "settle_task_key", "") or "unknown"
    phase = ctx.phase or f"settle_{ctx.step_idx}"

    print(f"    [FLOAT settle] phase={phase} step={ctx.step_idx}")

    import time as _time

    # --- Action recognition: try every before-frame in the candidate pool ---
    ar_emitted = False
    ar_freq = max(1, int(getattr(pipeline, "action_recognition_frequency", 1)))
    run_ar_this_settle = ctx.action_recognition and (int(ctx.step_idx) % ar_freq == 0)
    if run_ar_this_settle:
        candidates = _resolve_before_candidates(ctx, phase)
        if candidates:
            _t0 = _time.perf_counter()
            try:
                after_snap = ctx.after_snap
                if after_snap is None:
                    after_snap = capture_settle_snapshot(pipeline)
                if after_snap is None:
                    raise RuntimeError("Q4 after snapshot failed")
                for cand in candidates:
                    if id(cand.snap) in (used_ar_before_ids or set()):
                        continue
                    if run_ar_from_snaps(
                        pipeline,
                        cand.snap,
                        after_snap,
                        move_phase=cand.phase or ctx.phase or phase,
                        step_idx=ctx.step_idx,
                        pair_gap_substeps=cand.gap,
                        debug=ctx.action_recognition_debug,
                        quiet=True,
                    ):
                        _register_ar_pair(
                            used_ar_pair_ids, cand.snap, after_snap, used_ar_before_ids,
                        )
                        ar_emitted = True
                        break
            except Exception as e:  # noqa: BLE001
                print(f"    [WARN] settle action recognition: {e}")
            print(f"    [PHASE_TIME]   action_recognition(Q4)={_time.perf_counter()-_t0:.2f}s", flush=True)

    # --- Spatial relation (6-way MCQ) ---
    if ctx.spatial and scene is not None:
        _t0 = _time.perf_counter()
        try:
            from benchmark.pipeline.questions.spatial_relation import run_spatial_relation_question

            run_spatial_relation_question(pipeline, scene, phase=phase)
        except Exception as e:  # noqa: BLE001
            print(f"    [WARN] settle spatial relation: {e}")
        print(f"    [PHASE_TIME]   spatial(Q2)={_time.perf_counter()-_t0:.2f}s", flush=True)

    # --- Point labeling (segmentation GT) ---
    if ctx.point_labeling and task_config is not None:
        _t0 = _time.perf_counter()
        try:
            from benchmark.pipeline.questions.point_labeling import run_point_labeling_question

            rng = point_labeling_rng or np.random.default_rng(43 + int(ctx.step_idx))
            run_point_labeling_question(
                pipeline, task_config, task_key, rng, num_on=3, num_off=3,
            )
        except Exception as e:  # noqa: BLE001
            print(f"    [WARN] settle point labeling: {e}")
        print(f"    [PHASE_TIME]   point_labeling(Q3)={_time.perf_counter()-_t0:.2f}s", flush=True)

    # --- Forward dynamics (counterfactual EE nudges; snapshot restore) ---
    fd_emitted = False
    if ctx.forward_dynamics:
        run_fd = (not ctx.forward_dynamics_only_first) or ctx.step_idx == 0
        if ctx.pair_ar_with_fd and ctx.action_recognition:
            run_fd = run_fd and run_ar_this_settle and ar_emitted
        if run_fd:
            fd_emitted = True
            _t0 = _time.perf_counter()
            try:
                from benchmark.pipeline.questions.forward_dynamics.question import run_batched_forward_dynamics

                rng = forward_dynamics_rng or np.random.default_rng(46 + int(ctx.step_idx))
                run_batched_forward_dynamics(
                    pipeline,
                    rng=rng,
                    task_description=ctx.task_description or getattr(
                        pipeline, "forward_dynamics_task_description", ""
                    ),
                )
            except Exception as e:  # noqa: BLE001
                print(f"    [WARN] settle forward dynamics: {e}")
            print(f"    [PHASE_TIME]   forward_dynamics(Q5)={_time.perf_counter()-_t0:.2f}s", flush=True)
        elif ctx.pair_ar_with_fd and ctx.action_recognition and run_ar_this_settle and not ar_emitted:
            print("    [INFO] Q5 skipped (paired with Q4; Q4 did not emit)", flush=True)

    # --- Task completion (Q7) ---
    if ctx.task_completion:
        _t0 = _time.perf_counter()
        try:
            from benchmark.pipeline.questions.task_completion import run_task_completion_question

            run_task_completion_question(
                pipeline,
                gt_status=ctx.task_completion_gt,
                task_description=ctx.task_description,
                phase=phase,
                step_idx=ctx.step_idx,
            )
        except Exception as e:  # noqa: BLE001
            print(f"    [WARN] settle task completion: {e}")
        print(f"    [PHASE_TIME]   task_completion(Q7)={_time.perf_counter()-_t0:.2f}s", flush=True)

    return SettleQuestionResult(ar_emitted=ar_emitted, fd_emitted=fd_emitted)


def run_ar_from_snaps(
    pipeline: Any,
    before: SettleSnapshot,
    after: SettleSnapshot,
    *,
    move_phase: str,
    step_idx: int,
    pair_gap_substeps: int = 1,
    debug: bool = False,
    quiet: bool = False,
) -> bool:
    """Run Q4 from two settle snapshots (returns True if emitted)."""
    if not _gripper_states_compatible(before, after):
        if not quiet:
            print(
                f"    [INFO] Q4 skip ({move_phase}): gripper open/close changed between frames",
                flush=True,
            )
        return False
    try:
        from benchmark.pipeline.questions.action_recognition import run_action_recognition_question

        ee_b = np.asarray(before.ee, dtype=np.float64).reshape(-1)[:3]
        return bool(
            run_action_recognition_question(
                pipeline,
                before.rgb,
                after.rgb,
                ee_b,
                after.ee,
                move_phase,
                step_idx,
                pair_gap_substeps=pair_gap_substeps,
                tip_before=before.tip,
                uv_before=before.uv,
                uv_after=after.uv,
                debug=debug,
                ee_quat_before=before.ee_quat,
                ee_quat_after=after.ee_quat,
                robot_mask_frac_before=before.robot_mask_frac,
                object_visible_before=before.object_visible,
                robot_mask_before=before.robot_mask,
                robot_mask_frac_after=after.robot_mask_frac,
                object_visible_after=after.object_visible,
                robot_mask_after=after.robot_mask,
                quiet=quiet,
            )
        )
    except Exception as e:  # noqa: BLE001
        if not quiet:
            print(f"    [WARN] settle action recognition ({move_phase}): {e}")
        return False


def capture_settle_snapshot(
    pipeline: Any,
    rgb: Optional[np.ndarray] = None,
) -> Optional[SettleSnapshot]:
    """RGB + EEF + fingertip pad + uv at one sim instant."""
    try:
        from benchmark.pipeline.questions.action_recognition import (
            _get_fingertip_world,
            _gripper_tip_from_ee,
            _mask_visibility_stats,
            _project_to_pixel,
        )
        from benchmark.pipeline.execution.holding import gripper_is_closed
        from benchmark.pipeline.sim_render_sync import flush_settle_camera

        manip = getattr(pipeline, "manip", None)
        if manip is not None:
            flush_settle_camera(manip)

        cam = pipeline.get_camera_data()
        frame = (
            np.array(rgb, copy=True)
            if rgb is not None
            else np.array(cam["rgb"], copy=True)
        )
        ee_pos, ee_quat = pipeline.get_ee_pose()
        ee = np.asarray(ee_pos, dtype=np.float64).reshape(3).copy()
        quat = np.asarray(ee_quat, dtype=np.float64).reshape(4).copy()
        robot_frac, obj_vis, robot_mask = _mask_visibility_stats(pipeline, cam_data=cam)
        tip = _get_fingertip_world(pipeline)
        if tip is None:
            tip = _gripper_tip_from_ee(ee, quat)
        uv = _project_to_pixel(pipeline, tip)
        if uv is None:
            return None
        return SettleSnapshot(
            rgb=frame, ee=ee, ee_quat=quat, tip=tip, uv=uv,
            anchor_label="tip",
            robot_mask_frac=robot_frac, object_visible=obj_vis,
            robot_mask=robot_mask,
            gripper_closed=bool(gripper_is_closed(pipeline)),
        )
    except Exception:
        return None


def capture_pre_move_snapshot(
    pipeline: Any,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """RGB + EE + EE-offset tip + uv immediately before an IK segment."""
    snap = capture_settle_snapshot(pipeline)
    if snap is None:
        return None, None, None, None
    return snap.rgb, snap.ee, snap.tip, snap.uv
