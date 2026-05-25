"""
Simulator bootstrap for benchmark tasks.

Builds the full Isaac Lab stack (task.json → init_scene → make_env →
env.reset() → HeuristicManipulation → robot pose → manip.reset) and returns
handles needed by task runners.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import torch

_project_root = Path(__file__).resolve().parents[2]


def get_project_root() -> Path:
    return _project_root


def load_task_config(key: str, project_root: Optional[Path] = None) -> dict:
    """Load task config from ok_task (or fallback paths when OK_TASK_ONLY=0)."""
    import os

    root = project_root or _project_root
    ok_task_dir = Path(os.environ.get("OK_TASK_DIR", str(root / "ok_task")))
    ok_only = os.environ.get("OK_TASK_ONLY", "1").strip().lower() not in ("0", "false", "no")
    if ok_only:
        candidates = [
            ok_task_dir / key / "task.json",
            ok_task_dir / key / "task_config.json",
        ]
    else:
        candidates = [
            ok_task_dir / key / "task.json",
            root / "tasks" / key / "task.json",
            ok_task_dir / key / "task_config.json",
            root / "tasks" / key / "task_config.json",
            root / "outputs" / key / "task_config.json",
        ]
    for path in candidates:
        if path.exists():
            with open(path) as f:
                cfg = json.load(f)
            print(f"    ✓ Loaded task config from {path}")
            return cfg
    raise FileNotFoundError(f"Task config not found for key={key}")


def bootstrap_manip_stack(
    key: str,
    *,
    num_envs: int,
    sim_device: str,
    full_progress: bool = False,
    project_root: Optional[Path] = None,
):
    """
    Shared Isaac stack for benchmark tasks:
      task.json → init_scene_from_scene_dict → make_env →
      env.reset() → HeuristicManipulation → robot pose → manip.reset.

    Returns:
        (env, sim, scene, manip, sim_cfgs, heuristic_cfg, task_config)
    """
    root = project_root or _project_root

    from benchmark.sim_env.envs.running_cfg import get_heuristic_config
    from benchmark.sim_env.sim_env_factory_demo import init_scene_from_scene_dict, make_env
    from benchmark.sim_env.sim_heuristic_manip import HeuristicManipulation
    from benchmark.sim_env.sim_utils_demo.demo_sim_utils import load_task_json_sim_parameters

    if full_progress:
        print("\n[1] Importing environment modules...", flush=True)
        print("    ✓ Imports successful", flush=True)
        print("\n[2] Loading config...", flush=True)

    heuristic_cfg = get_heuristic_config(key)
    sim_cfgs = load_task_json_sim_parameters(root, key)

    if full_progress:
        print("    ✓ Config loaded from task.json", flush=True)
    else:
        print(
            f"[LAUNCHER 2] benchmark/sim_env: task.json → init_scene_from_scene_dict → "
            f"make_env (num_envs={num_envs})",
            flush=True,
        )

    init_scene_from_scene_dict(
        sim_cfgs["scene_cfg"],
        cfgs=sim_cfgs,
        use_ground_plane=False,
    )
    env, _ = make_env(
        cfgs=sim_cfgs,
        num_envs=num_envs,
        device=sim_device,
        bg_simplify=False,
        decimation=int(sim_cfgs.get("decimation", 3)),
        physics_freq=int(sim_cfgs.get("physics_freq", 100)),
        skip_init_scene_from_dict=True,
    )
    env.reset()
    sim, scene = env.sim, env.scene

    try:
        import carb
        carb.settings.get_settings().set_bool("/isaaclab/render/active_viewport", True)
    except Exception:
        pass

    if full_progress:
        print("    ✓ Simulator ready (MDP env.reset applied)", flush=True)
    else:
        print("    [LAUNCHER 2] env.reset() — scene + managers to episode defaults", flush=True)

    # Route the HDF5 episode cache to /tmp because the workspace's `h5py/` dir
    # has perms `drwxr-sr-x root:junsookim` (legacy root-Docker write); our
    # --user $UID:$GID container can't mkdir inside it.
    import os as _os
    _h5_root = _os.environ.get("OPENREAL2SIM_H5_DIR", "/tmp/openreal2sim_h5")
    manip = HeuristicManipulation(
        sim,
        scene,
        sim_cfgs=sim_cfgs,
        args=argparse.Namespace(headless=True),
        out_dir=Path("output"),
        img_folder=key,
        data_dir=Path(_h5_root) / key,
        num_trials=heuristic_cfg.num_trials,
        grasp_num=heuristic_cfg.grasp_num,
        robot=heuristic_cfg.robot,
        goal_offset=heuristic_cfg.goal_offset,
        save_interval=sim_cfgs.get("save_interval", 10),
        decimation=sim_cfgs.get("decimation", 3),
        grasps_use=heuristic_cfg.grasps_use,
        grasp_delta=heuristic_cfg.grasp_delta,
    )

    min_lift_height = 0.18
    try:
        manip.goal_offset[2] = float(max(float(manip.goal_offset[2]), min_lift_height))
        if full_progress:
            print(f"    ✓ Lift height set to: {manip.goal_offset[2]:.3f}m")
    except Exception:
        pass

    if full_progress:
        print("\n[2.4] Loading robot pose from task config...")

    try:
        task_config = load_task_config(key, root)
    except FileNotFoundError:
        task_config = None

    robot_pose_list = None
    if task_config is not None:
        # Some task.json files set ``reference_trajectory: null`` explicitly,
        # so ``in`` would be True and ``len(None)`` would crash. Use truthiness
        # via ``.get(...) or []`` to handle both missing and null.
        ref_traj = task_config.get("reference_trajectory") or []
        robot_block = task_config.get("robot") or {}
        if len(ref_traj) > 0 and isinstance(ref_traj[0], dict):
            robot_pose_list = ref_traj[0].get("robot_pose")
        elif isinstance(robot_block, dict) and "robot_cfg" in robot_block:
            robot_pose_list = (robot_block.get("robot_cfg") or {}).get("robot_pose")
        elif isinstance(robot_block, dict) and "initial_pose" in robot_block:
            robot_pose_list = robot_block.get("initial_pose")

    if robot_pose_list is None:
        if full_progress:
            print("    [WARN] Robot pose not found in task config, using sim_cfgs default")
        robot_pose_list = sim_cfgs["robot_cfg"]["robot_pose"]

    robot_pose = torch.tensor(robot_pose_list, dtype=torch.float32, device=sim.device)
    if full_progress:
        print(f"    ✓ Robot pose set to: {robot_pose[:3].cpu().numpy()}")

    manip.set_robot_pose(robot_pose)
    manip.reset()

    return env, sim, scene, manip, sim_cfgs, heuristic_cfg, task_config
