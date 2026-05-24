"""Run ONLY the point-labeling question (Q3) in isolation.

Loads a scene, warms up the render so the manipulated object is visible on the
table (pre-grasp, not occluded by the gripper), then runs Q3 several times and
saves each annotated image. No grasp / closed-loop, so the object stays visible
and Q3 produces real on-object cases (not "none").

Usage:
  python benchmark/tests/run_q3_only.py --key scene_00129 --n 5
"""
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--key", default="scene_00129")
parser.add_argument("--n", type=int, default=5)
parser.add_argument("--vlm-url", default="http://localhost:5000")
parser.add_argument("--warmup", type=int, default=8)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import shutil
import numpy as np
import torch

from benchmark.runner.sim_bootstrap import bootstrap_manip_stack, get_project_root
from benchmark.pipeline.pipeline import BenchmarkPipeline
from benchmark.pipeline.questions.point_labeling import run_point_labeling_question

root = get_project_root()
key = args.key

env, sim, scene, manip, sim_cfgs, _hcfg, task_config = bootstrap_manip_stack(
    key, num_envs=1, sim_device="cuda:0", project_root=root,
)

out_dir = root / "benchmark" / "output" / f"{key}_q3only"
out_dir.mkdir(parents=True, exist_ok=True)

pipeline = BenchmarkPipeline(
    sim=sim, scene=scene, robot=manip.robot, object_prim=manip.object_prim,
    camera=manip.camera, sim_cfgs=sim_cfgs, vlm_url=args.vlm_url,
    output_dir=str(out_dir), manip=manip,
)
pipeline.settle_task_config = task_config
pipeline.settle_task_key = key

# Warm up RTX + segmentation render (object on the table, gripper settles up).
for _ in range(int(args.warmup)):
    manip.step()

annotated = out_dir / "point_labeling_annotated.png"
results = []
for i in range(int(args.n)):
    rng = np.random.default_rng(100 + i)
    ok = run_point_labeling_question(pipeline, task_config, key, rng)
    results.append(ok)
    if annotated.exists():
        shutil.copy(str(annotated), str(out_dir / f"q3_{i}.png"))

print(f"\n[run_q3_only] {key}: ran {len(results)} Q3 instances, saved q3_0..{len(results)-1}.png in {out_dir}")
simulation_app.close()
