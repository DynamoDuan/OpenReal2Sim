#!/usr/bin/env python3
"""
Verify rotation Q4 CW/CCW GT using scene camera + measured R_delta.

Usage:
  python benchmark/scripts/verify_rotation_gt.py
  python benchmark/scripts/verify_rotation_gt.py --key scene_00129 --wrist-deg 45
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.pipeline.execution.closed_loop import _rotate_quat_around_approach
from benchmark.pipeline.questions.action_recognition import (
    _approach_axis_world,
    _gripper_tip_from_ee,
    explain_rotation_gt_cw,
    wrist_delta_deg_for_screen_rotation,
)


def _pipeline_from_task(task: dict):
    cam = task["camera_info"]
    pos = np.asarray(cam["camera_position"], dtype=np.float64)
    wxyz = np.asarray(cam["camera_heading_wxyz"], dtype=np.float64)
    R = Rotation.from_quat([wxyz[1], wxyz[2], wxyz[3], wxyz[0]]).as_matrix()

    class _PL:
        def _world_to_camera(self, p_world):
            return R.T @ (np.asarray(p_world, dtype=np.float64) - pos)

    return _PL()


def _grasp_state(task: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    traj = task["reference_trajectory"][0]
    pose = np.asarray(traj["grasp_pose"], dtype=np.float64)
    ee = pose[:3]
    quat = pose[3:7]  # wxyz in task json
    tip = _gripper_tip_from_ee(ee, quat)
    return ee, quat, tip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="scene_00129")
    ap.add_argument("--wrist-deg", type=float, default=45.0)
    args = ap.parse_args()

    task_path = ROOT / "tasks" / args.key / "task.json"
    task = json.loads(task_path.read_text())
    pl = _pipeline_from_task(task)
    ee, q_before, tip = _grasp_state(task)
    approach = _approach_axis_world(q_before)

    print(f"=== Rotation GT verify: {args.key} ===")
    print(f"camera_pos = {task['camera_info']['camera_position']}")
    print(f"grasp ee   = {ee.round(4).tolist()}")
    print(f"approach   = {approach.round(4).tolist()}")

    for label in ("CW", "CCW"):
        screen_cw = label == "CW"
        delta, positive_is_cw = wrist_delta_deg_for_screen_rotation(
            pl, ee, q_before, screen_cw=screen_cw, magnitude_deg=args.wrist_deg,
        )
        q_after = _rotate_quat_around_approach(q_before, delta)
        d = explain_rotation_gt_cw(q_before, q_after, tip, pl)
        print(f"\n--- screen {label} → delta {delta:+.0f}° about approach ---")
        print(f"  world-Z +approach = {'CW' if positive_is_cw else 'CCW'}")
        print(f"  |R_delta|        = {d['rot_deg']:.2f}°")
        print(f"  axis_world       = {d['axis_world']}")
        print(f"  signed about axis= {d['signed_deg']:+.2f}°")
        print(f"  axis_cam         = {d['axis_cam']}")
        print(f"  axis_cam_z       = {d['axis_cam_z']:+.4f}  "
              f"({'into screen' if d['axis_cam_z'] and d['axis_cam_z'] < 0 else 'out of screen'})")
        print(f"  world-Z +axis    = {'CW' if d['positive_is_cw'] else 'CCW'}")
        print(f"  GT (world_z)     = {d['gt_label']}  (gt_cw={d['gt_cw']})")
        cam_cw = None
        if d["axis_cam_z"] is not None:
            cam_cw = d["axis_cam_z"] < 0
            print(f"  camera-axis ref  = {'CW' if cam_cw else 'CCW'}")
        cmd_gt = label == "CW"
        match = d["gt_cw"] == cmd_gt
        print(f"  command label    = {label}  match={match}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
