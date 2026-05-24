"""
Visual smoke test for the contact-based ``holding_is_success``.

Loads scene_00129, replays the pregrasp→grasp→close→lift sequence from
``task.json``, captures the camera RGB at every ``save_interval`` step,
overlays the holding-success state plus per-finger contact force, and
writes ``output/contact_holding_demo.mp4``.

Run inside the issaclab conda env:

    cd /home/peiqiduan/OpenReal2Sim
    /data/peiqiduan/miniconda3/envs/issaclab/bin/python \
        benchmark/tests/test_contact_holding_check.py
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

import numpy as np


def _log(msg: str) -> None:
    """Bypass kit stdout interception; write straight to fd 2 + flush."""
    try:
        os.write(2, f"[demo] {msg}\n".encode())
    except OSError:
        pass


_log("script entry")
from isaaclab.app import AppLauncher
_log("imported AppLauncher")

parser = argparse.ArgumentParser("contact_holding_demo")
parser.add_argument("--key", default="scene_00129")
parser.add_argument("--out", default="benchmark/output/contact_holding_demo.mp4")
parser.add_argument("--lift-height", type=float, default=0.10)
parser.add_argument("--num-envs", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = True
_log("creating AppLauncher…")
app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app
_log("AppLauncher ready")

import torch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
_log(f"PROJECT_ROOT={PROJECT_ROOT}")

_log("importing benchmark.* modules…")
from benchmark.pipeline.execution.grasp_replay import (  # noqa: E402
    GraspFromJsonConfig,
    execute_grasp_from_task_json,
    require_grasp_poses,
)
from benchmark.runner.sim_bootstrap import bootstrap_manip_stack, load_task_config  # noqa: E402
_log("benchmark imports OK")


def main():
    _log("calling bootstrap_manip_stack…")
    env, sim, scene, manip, sim_cfgs, _heuristic_cfg, task_config = bootstrap_manip_stack(
        args_cli.key,
        num_envs=int(args_cli.num_envs),
        sim_device="cuda:0",
        full_progress=True,
        project_root=PROJECT_ROOT,
    )

    # Monkey-patch record_data to also snapshot holding state (per env) for each saved frame.
    holding_log: list[dict] = []
    original_record_data = manip.record_data.__func__  # unbound

    def record_data_with_holding(self, obs, skip_keys=None):
        original_record_data(self, obs, skip_keys=skip_keys)
        if self.task_step_count % self.save_interval != 0:
            return
        left = self.scene["contact_left"].data.net_forces_w   # [B, N, 3]
        right = self.scene["contact_right"].data.net_forces_w
        f_left = torch.norm(left, dim=-1).amax(dim=-1)        # [B]
        f_right = torch.norm(right, dim=-1).amax(dim=-1)      # [B]
        holding = self.holding_is_success()                   # [B] bool
        holding_log.append({
            "holding": holding.detach().cpu().numpy().astype(bool),  # [B]
            "f_left": f_left.detach().cpu().numpy(),                  # [B]
            "f_right": f_right.detach().cpu().numpy(),                # [B]
        })

    import types
    manip.record_data = types.MethodType(record_data_with_holding, manip)

    # Replay the grasp.
    ref_traj = task_config["reference_trajectory"][0]
    require_grasp_poses(ref_traj)
    robot_pose = ref_traj["robot_pose"]
    manip.set_robot_pose(torch.tensor(robot_pose, dtype=torch.float32, device=sim.device))
    lifted, obj_baseline = execute_grasp_from_task_json(
        manip,
        ref_traj,
        lift_height=float(args_cli.lift_height),
        cfg=GraspFromJsonConfig(),
    )
    print(f"[INFO] grasp lifted={lifted}, obj_baseline={obj_baseline}")
    print(f"[INFO] captured {len(holding_log)} annotated frames")

    rgb_frames = manip.save_dict.get("rgb", [])
    print(f"[INFO] rgb buffer length: {len(rgb_frames)}")
    if not rgb_frames:
        print("[ERROR] no RGB frames captured; aborting video write")
        return

    # The very first record_data call may happen before the patched method runs,
    # so align lengths conservatively.
    n = min(len(rgb_frames), len(holding_log))
    rgb_frames = rgb_frames[:n]
    holding_log = holding_log[:n]

    import cv2
    import imageio

    def annotate_env(frame: np.ndarray, holding: bool, f_left: float, f_right: float) -> np.ndarray:
        rgb = np.asarray(frame)
        if rgb.dtype in (np.float32, np.float64):
            rgb = np.clip(rgb, 0.0, 1.0)
            rgb = (rgb * 255.0).astype(np.uint8)
        rgb = np.ascontiguousarray(rgb[..., :3])
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        color = (0, 200, 0) if holding else (0, 0, 220)
        label = "HOLDING" if holding else "no contact"
        cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 28), (0, 0, 0), thickness=-1)
        cv2.putText(
            bgr,
            f"{label}  L={f_left:5.2f}N  R={f_right:5.2f}N",
            (6, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    B = int(args_cli.num_envs)
    annotated = []
    for frame_arr, info in zip(rgb_frames, holding_log):
        # frame_arr is [B,H,W,3]; pull each env, annotate, and tile.
        rgb_batch = frame_arr
        if hasattr(rgb_batch, "cpu"):
            rgb_batch = rgb_batch.cpu().numpy()
        rgb_batch = np.asarray(rgb_batch)
        env_imgs = [
            annotate_env(
                rgb_batch[b],
                bool(info["holding"][b]),
                float(info["f_left"][b]),
                float(info["f_right"][b]),
            )
            for b in range(B)
        ]
        tiled = np.concatenate(env_imgs, axis=1) if B > 1 else env_imgs[0]
        annotated.append(tiled)

    out_path = Path(args_cli.out)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fps = 30.0
    imageio.mimsave(str(out_path), annotated, fps=fps)
    n_hold_any = sum(1 for h in holding_log if h["holding"].any())
    n_hold_all = sum(1 for h in holding_log if h["holding"].all())
    print(
        f"[INFO] wrote {out_path}  ({len(annotated)} frames, B={B}, "
        f"any-env-holding={n_hold_any}, all-env-holding={n_hold_all})"
    )


try:
    _log("entering main()")
    main()
    _log("main() returned")
except BaseException as exc:
    _log(f"main raised: {type(exc).__name__}: {exc}")
    for line in traceback.format_exc().splitlines():
        _log(line)
    raise
finally:
    _log("closing simulation_app")
    simulation_app.close()
    _log("done")
