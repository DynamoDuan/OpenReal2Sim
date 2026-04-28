#!/usr/bin/env python3
"""Debug helper for inspecting Isaac Lab scene entities."""

from __future__ import annotations

import sys
from pathlib import Path

# Add paths
project_root = Path("/home/peiqiduan/OpenReal2Sim")
demo_dir = project_root / "openreal2sim" / "simulation" / "isaaclab" / "demo"
sys.path.insert(0, str(demo_dir))
sys.path.insert(0, str(project_root / "third_party" / "IsaacLab" / "source" / "isaaclab"))
sys.path.insert(0, str(project_root))

from isaaclab.app import AppLauncher
import argparse

def debug_object_detection():
    """Print scene.available_entities details."""
    print("Inspecting scene entities ...")

    from benchmark.sim_env.envs.running_cfg import get_heuristic_config
    from benchmark.sim_env.sim_env_factory_demo import make_env
    from benchmark.sim_env.sim_utils_demo.demo_sim_utils import load_sim_parameters

    heuristic_cfg = get_heuristic_config("video_00210")
    sim_cfgs = load_sim_parameters(project_root, "video_00210")
    sim_cfgs["scene_cfg"] = sim_cfgs.get("scene", {})

    env, _ = make_env(cfgs=sim_cfgs, num_envs=1, device="cuda:0")
    scene = env.scene

    print(f"\nScene type: {type(scene)}")
    print(f"Has available_entities: {hasattr(scene, 'available_entities')}")

    if hasattr(scene, 'available_entities'):
        print(f"\navailable_entities type: {type(scene.available_entities)}")
        print(f"available_entities value: {scene.available_entities}")

        try:
            entity_list = list(scene.available_entities)
            print(f"\nAs list: {entity_list}")

            print(f"\n'object_00' present: {'object_00' in entity_list}")
            print(f"'object_00'.startswith('object'): {'object_00'.startswith('object')}")

        except Exception as e:
            print(f"List conversion failed: {e}")

    print(f"\nSupports __getitem__: {hasattr(scene, '__getitem__')}")
    if hasattr(scene, '__getitem__'):
        try:
            obj = scene['object_00']
            print(f"scene['object_00']: {obj}")
        except Exception as e:
            print(f"scene['object_00'] failed: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", default=True)
    args = parser.parse_args()

    app_launcher = AppLauncher(headless=args.headless)
    simulation_app = app_launcher.app

    try:
        debug_object_detection()
    finally:
        simulation_app.close()
