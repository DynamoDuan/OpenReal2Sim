#!/usr/bin/env python3
"""
Verify closed-loop planar IK: can EE+COM actually reach a neighbor grid tile?

Runs scene_00129 (default): grasp → record COM offset → wrist CCW → planar
move to each 4-connected neighbor. Reports EE goal error and COM tile before/after.

Usage (issaclab env):
    python benchmark/scripts/verify_closed_loop_tile_ik.py --key scene_00129
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _log(msg: str) -> None:
    try:
        os.write(2, f"[tile_ik] {msg}\n".encode())
    except OSError:
        pass


_log("starting")
from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser("verify_closed_loop_tile_ik")
parser.add_argument("--key", default="scene_00129")
parser.add_argument("--grid-n", type=int, default=10)
parser.add_argument("--wrist-deg", type=float, default=45.0)
parser.add_argument("--max-neighbors", type=int, default=4)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = True

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

import torch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.pipeline.execution.closed_loop import (  # noqa: E402
    _com_ground_uv_in_frame,
    _object_com_ground_pixel,
    _rotate_quat_around_approach,
    _tile_to_gripper_goal_world,
    legal_moves,
    pixel_to_tile,
)
from benchmark.pipeline.execution.grasp_replay import (  # noqa: E402
    GraspFromJsonConfig,
    execute_grasp_from_task_json,
    require_grasp_poses,
)
from benchmark.pipeline.execution.holding import verifier_holding  # noqa: E402
from benchmark.pipeline.pipeline import BenchmarkPipeline  # noqa: E402
from benchmark.pipeline.questions.forward_dynamics.question import (  # noqa: E402
    _object_pose_in_ee_frame,
    _stick_object_to_current_ee,
)
from benchmark.runner.sim_bootstrap import bootstrap_manip_stack  # noqa: E402


def _tile_from_com(pipeline: Any, ground_z: float, w: int, h: int, grid_n: int) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
    uv = _com_ground_uv_in_frame(pipeline, ground_z, w, h)
    if uv is None:
        return None, None
    return pixel_to_tile(uv[0], uv[1], w, h, grid_n), uv


def _ee_world(pipeline: Any) -> np.ndarray:
    p = np.asarray(pipeline.get_ee_pose()[0], dtype=np.float64).reshape(3)
    return p


def _com_world(pipeline: Any) -> np.ndarray:
    return pipeline.object_prim.data.root_com_pos_w[0, :3].detach().cpu().numpy()


def _planar_move(
    pipeline: Any,
    manip: Any,
    goal_world: np.ndarray,
    ee_quat_current: torch.Tensor,
    obj_initial: np.ndarray,
    *,
    tag: str,
    wait_steps: int = 12,
) -> Tuple[bool, float]:
    """Same coupling pattern as closed_loop._move_world (env 0 only)."""
    device = pipeline.sim.device
    goal_t = torch.from_numpy(goal_world.astype(np.float32)).unsqueeze(0).to(device)
    ee_quat_b = ee_quat_current.unsqueeze(0)
    _log(f"MOVE {tag} goal={goal_world[:3]}")

    obj_pos_in_ee = obj_quat_in_ee = None
    if verifier_holding(pipeline, object_com_initial=obj_initial):
        obj_pos_in_ee, obj_quat_in_ee = _object_pose_in_ee_frame(pipeline, manip)

        def _couple_hook(_m, _step, _pos, _quat, _grip):
            _stick_object_to_current_ee(pipeline, manip, obj_pos_in_ee, obj_quat_in_ee)

        manip.set_mid_move_to_ik_hook(_couple_hook)

    ok = True
    try:
        res = manip.move_to(goal_t, ee_quat_b, gripper_open=False)
        if isinstance(res, tuple) and len(res) == 2:
            _, success = res
            ok = bool(success[0])
        for _ in range(max(1, wait_steps)):
            manip.wait(gripper_open=False, steps=1)
    finally:
        manip.clear_mid_move_to_ik_hook()
        if obj_pos_in_ee is not None:
            _stick_object_to_current_ee(pipeline, manip, obj_pos_in_ee, obj_quat_in_ee)

    ee = _ee_world(pipeline)
    err = float(np.linalg.norm(ee - goal_world[:3]))
    return ok, err


def main() -> int:
    key = str(args_cli.key)
    grid_n = int(args_cli.grid_n)

    env, sim, scene, manip, sim_cfgs, _hcfg, task_config = bootstrap_manip_stack(
        key,
        num_envs=1,
        sim_device="cuda:0",
        full_progress=True,
        project_root=PROJECT_ROOT,
    )

    out_dir = PROJECT_ROOT / "benchmark" / "output" / f"{key}_tile_ik_verify"
    out_dir.mkdir(parents=True, exist_ok=True)

    pipeline = BenchmarkPipeline(
        sim=sim,
        scene=scene,
        robot=manip.robot,
        object_prim=manip.object_prim,
        camera=manip.camera,
        sim_cfgs=sim_cfgs,
        vlm_url="http://127.0.0.1:5010",
        output_dir=str(out_dir),
        manip=manip,
    )

    ref_traj = task_config["reference_trajectory"][0]
    require_grasp_poses(ref_traj)
    robot_pose = torch.tensor(ref_traj["robot_pose"], dtype=torch.float32, device=sim.device)
    manip.set_robot_pose(robot_pose)

    lifted, obj_baseline = execute_grasp_from_task_json(
        manip,
        ref_traj,
        lift_height=0.10,
        cfg=GraspFromJsonConfig(),
    )
    if not lifted:
        _log("FAIL: grasp lift failed")
        return 1

    obj_initial = np.asarray(obj_baseline, dtype=np.float64).reshape(3)
    ground_z = float(obj_initial[2])
    pipeline.record_com_offset()

    cam = pipeline.get_camera_data()
    depth = cam["depth"]
    depth_2d = depth.squeeze(-1) if depth.ndim == 3 else depth
    h, w = depth_2d.shape
    rgb_shape = cam["rgb"].shape

    waypoint_answer: Dict[str, Any] = {
        "placement_mode": "ee_com_xy_ground",
        "enable_2d_alignment": True,
    }

    ee_pos, ee_quat = pipeline.get_ee_pose()
    ee_quat_t = torch.tensor(ee_quat, dtype=torch.float32, device=sim.device).reshape(4)

    tile0, uv0 = _tile_from_com(pipeline, ground_z, w, h, grid_n)
    _log(f"post-grasp COM tile={tile0} uv={uv0} ee={_ee_world(pipeline)[:3]} com={_com_world(pipeline)[:3]}")

    # Wrist CCW (matches closed-loop step 0)
    delta = float(args_cli.wrist_deg)
    new_q = _rotate_quat_around_approach(
        ee_quat_t.cpu().numpy().reshape(4), delta
    )
    ee_quat_t = torch.tensor(new_q, dtype=torch.float32, device=sim.device)
    ee_pos_now = _ee_world(pipeline)
    ok_rot, err_rot = _planar_move(
        pipeline, manip, ee_pos_now, ee_quat_t, obj_initial, tag="wrist_CCW", wait_steps=8,
    )
    tile1, uv1 = _tile_from_com(pipeline, ground_z, w, h, grid_n)
    static_off = np.asarray(pipeline.grasp_offset, dtype=np.float64)
    live_off = _ee_world(pipeline) - _com_world(pipeline)
    _log(
        f"post-rotation ik_ok={ok_rot} ee_err={err_rot:.4f}m tile={tile1} uv={uv1} "
        f"static_off={static_off[:3]} live_off={live_off[:3]}"
    )

    if tile1 is None:
        _log("FAIL: COM out of frame after rotation")
        return 1

    neighbors = sorted(legal_moves(tile1, grid_n, 4) - {"stay"})
    neighbors = neighbors[: max(1, int(args_cli.max_neighbors))]

    rows: List[Dict[str, Any]] = []
    cur_tile = tile1
    ee_pos, ee_quat = pipeline.get_ee_pose()
    ee_quat_t = torch.tensor(ee_quat, dtype=torch.float32, device=sim.device).reshape(4)

    for target in neighbors:
        before_tile, before_uv = _tile_from_com(pipeline, ground_z, w, h, grid_n)
        ee_before = _ee_world(pipeline)

        goal = _tile_to_gripper_goal_world(
            pipeline,
            target,
            waypoint_answer,
            grid_n,
            depth_2d,
            rgb_shape,
            ground_z=ground_z,
        )
        carry_z = float(ee_before[2])
        goal[2] = carry_z

        # What static offset would have produced (pre-fix behavior)
        goal_static = goal.copy()
        try:
            from benchmark.pipeline.execution.closed_loop import _pixel_to_ground_world

            col, row = target[0], target[1:]
            from benchmark.pipeline.execution.grid import parse_tile, tile_center_pixel

            c, r = parse_tile(target, grid_n)
            tx, ty = tile_center_pixel(c, r, w, h, grid_n)
            tgt_ground = _pixel_to_ground_world(pipeline, int(tx), int(ty), ground_z)
            goal_static[0] = tgt_ground[0] + float(static_off[0])
            goal_static[1] = tgt_ground[1] + float(static_off[1])
            goal_static[2] = carry_z
        except Exception:
            pass

        ik_ok, ee_err = _planar_move(
            pipeline, manip, goal, ee_quat_t, obj_initial, tag=f"planar_{target}",
        )
        after_tile, after_uv = _tile_from_com(pipeline, ground_z, w, h, grid_n)
        ee_after = _ee_world(pipeline)

        row = {
            "from_tile": before_tile,
            "target_tile": target,
            "after_tile": after_tile,
            "com_hit_target": after_tile == target,
            "ik_ok": ik_ok,
            "ee_err_m": round(ee_err, 4),
            "ee_delta_m": round(float(np.linalg.norm(ee_after - ee_before)), 4),
            "com_uv_before": before_uv,
            "com_uv_after": after_uv,
            "goal_live": goal[:3].tolist(),
            "goal_static": goal_static[:3].tolist(),
            "goal_static_vs_live_m": round(float(np.linalg.norm(goal_static[:2] - goal[:2])), 4),
        }
        rows.append(row)
        _log(
            f"  {before_tile} -> target {target}: ik_ok={ik_ok} ee_err={ee_err:.3f}m "
            f"after_tile={after_tile} hit={after_tile == target} "
            f"static_vs_live_xy={row['goal_static_vs_live_m']:.3f}m"
        )

        # Continue chain from actual COM tile for next neighbor test
        cur_tile = after_tile or cur_tile

    n_hit = sum(1 for r in rows if r["com_hit_target"])
    n_ik = sum(1 for r in rows if r["ik_ok"])
    _log(f"SUMMARY neighbors={len(rows)} ik_ok={n_ik}/{len(rows)} com_on_target={n_hit}/{len(rows)}")

    import json

    report = {
        "key": key,
        "grid_n": grid_n,
        "post_grasp_tile": tile0,
        "post_rotation_tile": tile1,
        "static_offset": static_off.tolist(),
        "live_offset_after_rotation": live_off.tolist(),
        "moves": rows,
        "summary": {
            "ik_ok": n_ik,
            "com_on_target": n_hit,
            "total": len(rows),
        },
    }
    report_path = out_dir / "tile_ik_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    _log(f"wrote {report_path}")

    if n_hit == 0:
        _log("VERDICT: COM does NOT reach target tiles with current IK+geometry")
        return 2
    if n_hit < len(rows):
        _log("VERDICT: partial — some neighbor moves miss COM target tile")
        return 1
    _log("VERDICT: OK — COM reaches all tested neighbor tiles")
    return 0


try:
    rc = main()
except BaseException as exc:
    _log(f"ERROR {type(exc).__name__}: {exc}")
    for line in traceback.format_exc().splitlines():
        _log(line)
    rc = 99
finally:
    simulation_app.close()

sys.exit(rc)
