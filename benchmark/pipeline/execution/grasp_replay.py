"""
Replay pregrasp → grasp → close → lift from task.json reference_trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import numpy as np
import torch
from isaaclab.utils.math import subtract_frame_transforms  # noqa: F401 (used in lift fallback)

from benchmark.pipeline.execution.holding import CONTACT_HOLD_FORCE_N


@dataclass
class GraspFromJsonConfig:
    """Physics settle steps. close_gripper_wait stays higher so finger force has time to build."""

    init_settle_steps: int = 5
    pre_open_wait: int = 5
    post_pregrasp_wait: int = 10
    post_grasp_wait: int = 10
    close_gripper_wait: int = 25
    post_lift_wait: int = 15


def require_grasp_poses(ref_traj: Mapping[str, Any]) -> tuple[list, list]:
    """Return (pregrasp_pose, grasp_pose) or raise ValueError."""
    pre = ref_traj.get("pregrasp_pose")
    grasp = ref_traj.get("grasp_pose")
    if pre is None or len(pre) != 7:
        raise ValueError("reference_trajectory[0].pregrasp_pose missing or invalid (need 7)")
    if grasp is None or len(grasp) != 7:
        raise ValueError("reference_trajectory[0].grasp_pose missing or invalid (need 7)")
    return list(pre), list(grasp)


def execute_grasp_from_task_json(
    manip,
    ref_traj: Mapping[str, Any],
    lift_height: Optional[float] = None,
    cfg: Optional[GraspFromJsonConfig] = None,
    pipeline: Optional[Any] = None,
) -> tuple[bool, "np.ndarray"]:
    """
    Execute pregrasp → grasp → close → lift using poses stored in task.json.

    Returns (holding: bool, obj_baseline_pos: np.ndarray).
    Success is dual fingertip↔object contact above ``CONTACT_HOLD_FORCE_N``,
    not z-lift alone (shelf / low-lift grasps still count when contact is strong).
    USD geometry encodes real-world position; object is never repositioned.
    """
    cfg = cfg or GraspFromJsonConfig()
    pregrasp_pose, grasp_pose = require_grasp_poses(ref_traj)
    if lift_height is None:
        lift_height = 0.05
    lift_height = float(lift_height)

    B = manip.num_envs
    device = manip.sim.device

    robot_pose = ref_traj.get("robot_pose")
    if robot_pose is not None and len(robot_pose) == 7:
        manip.set_robot_pose(
            torch.tensor(robot_pose, dtype=torch.float32, device=device)
        )

    def to_world_tensor(pose7: list):
        pos_local = torch.tensor(pose7[:3], dtype=torch.float32, device=device)
        quat = torch.tensor(pose7[3:7], dtype=torch.float32, device=device)
        env_orig = manip.scene.env_origins.to(device)
        pos_w = env_orig + pos_local.unsqueeze(0)
        q_w = quat.unsqueeze(0).expand(B, -1)
        return pos_w, q_w

    manip.reset()
    print("[INFO] grasp-from-json: preserving USD-defined object layout")
    # No RGB needed during the whole pre-grasp -> lift sequence; the next
    # consumer (Q1/Q4/post-grasp video frame) renders explicitly after this
    # block exits. The final ``post_lift_wait`` is kept *outside* the suppress
    # block so we still get a fresh frame for the post-grasp checks.
    with manip.render_off():
        for _ in range(int(cfg.init_settle_steps)):
            manip.step()
        manip.clear_data()
        obj_pos = manip.object_prim.data.root_com_pos_w[0, :3].detach().cpu().numpy()
        print(f"[INFO] grasp-from-json: object world pos after init ({cfg.init_settle_steps} settle steps): {obj_pos}")
        obj_baseline = obj_pos.copy()
        # Capture initial quaternion for rotation evaluation (post-episode PDDL verdict)
        if pipeline is not None:
            _data = manip.object_prim.data
            _q = None
            for _attr in ("root_quat_w", "root_state_w"):
                _v = getattr(_data, _attr, None)
                if _v is None:
                    continue
                _q = _v[:, 3:7].detach().clone() if _attr == "root_state_w" else _v[:, :4].detach().clone()
                break
            pipeline.obj_initial_quat = _q

        print(f"[INFO] grasp-from-json: pre-open wait {cfg.pre_open_wait} substeps...")
        manip.wait(gripper_open=True, steps=int(cfg.pre_open_wait))

    # Move to pregrasp with rendering ON so the camera captures a valid frame.
    pre_p_w, pre_q_w = to_world_tensor(pregrasp_pose)
    print("[INFO] grasp-from-json: moving to pregrasp...")
    _, success = manip.move_to(pre_p_w, pre_q_w, gripper_open=True)
    if torch.any(~success):
        print("[WARN] grasp-from-json: pregrasp move did not fully converge")
    print(f"[INFO] grasp-from-json: post-pregrasp wait {cfg.post_pregrasp_wait} substeps...")
    manip.wait(gripper_open=True, steps=int(cfg.post_pregrasp_wait))
    if pipeline is not None:
        pipeline.capture_temporal_order_frame("pre_grasp")

    with manip.render_off():
        gra_p_w, gra_q_w = to_world_tensor(grasp_pose)
        print("[INFO] grasp-from-json: moving to grasp...")
        _, success = manip.move_to(gra_p_w, gra_q_w, gripper_open=True)
        if torch.any(~success):
            print("[WARN] grasp-from-json: grasp move did not fully converge")
        print(f"[INFO] grasp-from-json: post-grasp approach wait {cfg.post_grasp_wait} substeps...")
        manip.wait(gripper_open=True, steps=int(cfg.post_grasp_wait))

        print(f"[INFO] grasp-from-json: closing gripper ({cfg.close_gripper_wait} substeps)...")
        manip.wait(gripper_open=False, steps=int(cfg.close_gripper_wait))

        obj_z_before = manip.object_prim.data.root_com_pos_w[:, 2].clone()

    if pipeline is not None:
        from benchmark.pipeline.sim_render_sync import sync_after_render_off_block

        sync_after_render_off_block(manip, gripper_open=False)
        pipeline.capture_temporal_order_frame("grasping")
        try:
            from benchmark.pipeline.schedule.at_settle import capture_settle_snapshot

            _grasp_rgb = pipeline.temporal_order_frames.get("grasping")
            _grasp_snap = capture_settle_snapshot(pipeline, rgb=_grasp_rgb)
            if _grasp_snap is not None:
                pipeline.grasping_snap = _grasp_snap
                print("    [INFO] grasping AR seed snapshot captured (step -1)")
        except Exception as _e:  # noqa: BLE001
            print(f"    [WARN] grasping AR snapshot failed: {_e}")

    with manip.render_off():
        print(f"[INFO] grasp-from-json: lifting {lift_height:.3f} m (physics only)...")
        if hasattr(manip, "lift_up"):
            manip.lift_up(height=lift_height, gripper_open=False, steps=8)
        else:
            hand_idx = manip.robot_entity_cfg.body_ids[0]
            ee_w = manip.robot.data.body_state_w[:, hand_idx, 0:7]
            target_p_w = ee_w[:, :3].clone()
            target_p_w[:, 2] += lift_height
            manip.move_to(target_p_w, ee_w[:, 3:7], gripper_open=False)
            manip.wait(gripper_open=False, steps=int(cfg.post_lift_wait))

    # Final post-lift wait WITH render so downstream Q's see a fresh frame.
    print(f"[INFO] grasp-from-json: post-lift hold {cfg.post_lift_wait} substeps...")
    manip.wait(gripper_open=False, steps=int(cfg.post_lift_wait))

    if pipeline is not None:
        from benchmark.pipeline.sim_render_sync import sync_after_render_off_block

        sync_after_render_off_block(manip, gripper_open=False)
        pipeline.capture_temporal_order_frame("post_lift")

    manip.robot.update(dt=manip.sim.get_physics_dt())
    manip.object_prim.update(dt=manip.sim.get_physics_dt())
    obj_z_after = manip.object_prim.data.root_com_pos_w[:, 2]
    lift_delta = (obj_z_after - obj_z_before).mean().item()
    z_lift_ok = lift_delta >= 0.3 * lift_height
    try:
        holding = bool(
            manip.holding_is_success(force_threshold=CONTACT_HOLD_FORCE_N)[0].item()
        )
    except Exception:
        holding = False
    print(
        f"[INFO] grasp-from-json: contact={'SUCCESS' if holding else 'FAIL'} "
        f"(z-lift {lift_delta:.4f} m, threshold {0.3 * lift_height:.4f} m "
        f"→ {'ok' if z_lift_ok else 'low'})"
    )
    return bool(holding), obj_baseline
