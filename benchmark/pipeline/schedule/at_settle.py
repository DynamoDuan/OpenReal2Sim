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


@dataclass
class ArBeforeCandidate:
    """One before-frame entry in the settle-level Q4 candidate pool."""

    phase: str
    snap: SettleSnapshot
    gap: int = 1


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
    action_recognition_axis_experiment: bool = False
    # Current settle snapshot (rgb/ee/tip/uv already synced); avoids re-read in Q4.
    after_snap: Optional[SettleSnapshot] = None
    # Optional Q4 phase labels for gap-1 / gap-2 before frames (e.g. grasping, post_grasp).
    phase_before: Optional[str] = None
    phase_before_prev: Optional[str] = None
    # Ordered before-frame pool (recent → older). Each valid pair may emit Q4.
    before_candidates: List[ArBeforeCandidate] = field(default_factory=list)


def build_settle_ar_candidates(
    cur_snap: SettleSnapshot,
    snap_history: List[Tuple[str, SettleSnapshot]],
    *,
    max_candidates: int = 8,
) -> List[ArBeforeCandidate]:
    """Build deduped before→current settle Q4 pairs, most-recent history first."""
    seen: set[int] = set()
    out: List[ArBeforeCandidate] = []
    cur_id = id(cur_snap)
    for phase, snap in reversed(snap_history):
        sid = id(snap)
        if sid == cur_id or sid in seen:
            continue
        seen.add(sid)
        out.append(ArBeforeCandidate(phase=phase, snap=snap, gap=len(out) + 1))
        if len(out) >= max(1, int(max_candidates)):
            break
    return out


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
) -> bool:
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
    ar_emit_count = 0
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
                print(
                    f"    [INFO] Q4 candidate pool size={len(candidates)} "
                    f"(settle step={ctx.step_idx})",
                    flush=True,
                )
                for cand in candidates:
                    if run_ar_from_snaps(
                        pipeline,
                        cand.snap,
                        after_snap,
                        move_phase=cand.phase,
                        step_idx=ctx.step_idx,
                        pair_gap_substeps=cand.gap,
                        debug=ctx.action_recognition_debug,
                        axis_experiment=ctx.action_recognition_axis_experiment,
                    ):
                        ar_emit_count += 1
                ar_emitted = ar_emit_count > 0
                if ar_emit_count > 1:
                    print(
                        f"    [INFO] Q4 emitted {ar_emit_count}/{len(candidates)} "
                        f"from settle candidate pool",
                        flush=True,
                    )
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
    if ctx.forward_dynamics:
        run_fd = (not ctx.forward_dynamics_only_first) or ctx.step_idx == 0
        if ctx.pair_ar_with_fd and ctx.action_recognition:
            run_fd = run_fd and run_ar_this_settle and ar_emitted
        if run_fd:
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

    return ar_emitted


def run_ar_from_snaps(
    pipeline: Any,
    before: SettleSnapshot,
    after: SettleSnapshot,
    *,
    move_phase: str,
    step_idx: int,
    pair_gap_substeps: int = 1,
    debug: bool = False,
    axis_experiment: bool = False,
) -> bool:
    """Run Q4 from two settle snapshots (returns True if emitted)."""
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
                axis_experiment=axis_experiment,
                robot_mask_frac_before=before.robot_mask_frac,
                object_visible_before=before.object_visible,
                robot_mask_before=before.robot_mask,
                robot_mask_frac_after=after.robot_mask_frac,
                object_visible_after=after.object_visible,
                robot_mask_after=after.robot_mask,
            )
        )
    except Exception as e:  # noqa: BLE001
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
