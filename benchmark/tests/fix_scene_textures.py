"""Apply the task_construct texture mechanism to a scene's task dir.

Copies the source ``textures/`` sidecar into ``tasks/<key>/textures/`` and
rewrites each USD's absolute/docker texture path to a relative ``./textures/<name>``
form (via task_construct._fix_usd_texture_paths_inplace), making the task dir
self-contained.

Usage:
    python benchmark/tests/fix_scene_textures.py --key scene_00150
"""
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--key", required=True)
parser.add_argument("--repo", default=".")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import shutil
from pathlib import Path
from benchmark.sim_env.envs.task_construct import _fix_usd_texture_paths_inplace

repo = Path(args.repo).resolve()
key = args.key
task_dir = repo / "tasks" / key
src_tex = repo / "outputs" / key / "simulation" / "textures"
dst_tex = task_dir / "textures"

print(f"[fix] task_dir = {task_dir}")
print(f"[fix] src textures = {src_tex} (files: {sorted(p.name for p in src_tex.glob('*')) if src_tex.is_dir() else 'NONE'})")

if src_tex.is_dir() and any(src_tex.iterdir()):
    dst_tex.mkdir(parents=True, exist_ok=True)
    shutil.copytree(str(src_tex), str(dst_tex), dirs_exist_ok=True)
    print(f"[fix] copied textures -> {dst_tex} ({sorted(p.name for p in dst_tex.glob('*'))})")
else:
    print("[fix] WARNING: no source textures to copy")

usds = sorted(p for p in task_dir.glob("*.usd"))
for usd in usds:
    _fix_usd_texture_paths_inplace(usd)
    print(f"[fix] rewrote texture paths in {usd.name}")

simulation_app.close()
