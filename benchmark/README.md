# Benchmark System — Unified Pipeline

## Layout

```
benchmark/
├── sim_env/                    # Infrastructure (copied from demo/)
│   ├── envs/                   # Environment configs
│   ├── sim_utils_demo/         # Utilities
│   ├── sim_base_demo.py        # Base simulator class
│   ├── sim_env_factory_demo.py # Environment factory
│   └── sim_heuristic_manip.py  # Manipulation (follow_object_goals skipped)
│
├── pipeline/                   # Core pipeline
│   ├── benchmark_pipeline.py   # BenchmarkPipeline class
│   └── questions/              # Question implementations
│
├── utils/                      # Utilities
│   └── vlm_client.py           # VLM client
│
├── configs/                    # Config files
├── output/                     # Run outputs (gitignored)
└── run_benchmark.py            # Entry script
```

## Core class: `BenchmarkPipeline`

```python
pipeline = BenchmarkPipeline(
    sim=sim,
    scene=scene,
    robot=robot,
    object_prim=object_prim,
    camera=camera,
    sim_cfgs=sim_cfgs,
    vlm_url="http://localhost:5000",
    output_dir="output"
)
```

### Capabilities

- `reset()` — reset simulator
- `get_ee_pose()` — end-effector pose
- `get_object_pose()` — object pose
- `get_camera_data()` — RGB, depth, segmask
- `grasp_object(idx)` — execute grasp
- `lift_object(height)` — lift object
- `execute_placement(answer)` — execute placement

### Main VLM questions (v2: main line + floating questions)

See registrations in `pipeline/question_registry.py`.

| Id | Description | Entry |
|----|-------------|-------|
| Main | Two-round VLM pick-place (grid + desktop/object keypoints) | `ask_q4_waypoint` + `execute_placement` |
| Q1 | Grasp multiple-choice (query only, no execution) | `ask_q1_grasp_selection`; or `test_q1_generator.py` |
| Q5 | Which annotated points lie on the object mask | `q5_task_helpers.run_floating_q5_mask_points` (inside `run_benchmark`) |
| Q6 | EE motion between frames (t−Δ, t), choices A–D; Δ is substeps, not adjacent frames | `q6_two_frame_action.py`; `set_post_apply_actions_hook` |
| Q7 | One frame per pipeline segment → shuffled A–E panels → pick correct temporal order | `q7_temporal_action_order.py`; `temporal_order_vqa_enabled` |
| Q8 | Same five panels as Q7 shuffled A–E → which frame is **closest to completion** (`post_place`) | `q8_nearest_to_completion.py` |
| SimplePosition | Six-way relative pose (camera frame) | `pipeline/questions/simple_position_vqa.py` (embedded in main flow) |

Removed for maintenance: legacy **Q2** (MOKA two-object waypoint), **Q3** (two-frame joint classification); kept only in old backup dirs.

### Verdicts (True / False)

- **Main task** (place left/right per instruction): `output/<key>/pddl_direction_verdict.json` → `pddl_success_for_instruction` (four predicates on world +X plus conjunction with instruction). Summary: `episode_verdict.json` in the same folder.
- **Q1 / SimplePosition / Q5**: compare sim/segmentation ground truth vs VLM in `question_history`; **not** PDDL goals unless you extend `domain`/`problems`.

### Embedded in main flow (no separate float toggle)

1. **Q1** (before grasp): GT from task `grasp_pose` + `camera_info`; distractors: outside object same orientation as ref, inside object rotated, near edge opposite orientation. See `q1_task_helpers.py`.
2. **SimplePosition** (before Q4): one random relative-position QA.
3. **Q5** (before Q4): multi-point-on-mask question; see `q5_task_helpers.py`.
4. **Q6** (placement): same hook as above. Two images shown to VLM are **(t−Δ, t)** separated by **`q6_pair_gap_substeps`** `apply_actions` substeps (default 12), **not** consecutive frames. Interval controlled by **`q6_two_frame_ik_interval`** (default 12); `0` disables. Increase `q6_pair_gap_substeps` for larger motion / clearer question.
5. **Q7** (single five-way over full pick-place): frames — pre-grasp, post-lift, **after arriving at goal**, **stable before gripper opens**, **final steady**; no mid-trajectory substeps (avoids empty crops). `q7_temporal_action_order.py`.
6. **Q8** (“closest to complete”): same five frames as Q7; ground truth **`post_place`**. `q8_nearest_to_completion.py`.

## Usage

```bash
# Full pipeline: Q1 → grasp → SimplePosition → Q5 → two waypoint rounds → place → PDDL verdict
#
# Multi-GPU: expose a single GPU as cuda:0 (e.g. physical GPU 7):
CUDA_VISIBLE_DEVICES=7 python run_benchmark.py --task simple_pick_place --key video_00210 --device cuda:0
```

Using `--device cuda:7` without `CUDA_VISIBLE_DEVICES` can mismatch CuRobo/Warp vs Isaac; not recommended.

```bash
# Grasp-selection test only
python run_benchmark.py --task grasp_only --key video_00100
```

## Status

**Done**

- Infrastructure copied under `benchmark/sim_env/`
- `BenchmarkPipeline` implemented
- `VLMClient` implemented
- Entry script `run_benchmark.py`
- `sim_heuristic_manip.py`: `follow_object_goals` skipped

**In testing**

- Full end-to-end run (Isaac Sim startup ~90s)

## Relation to the original codebase

- Behavior of legacy `run_q4_waypoint.py` is available via `BenchmarkPipeline`.
- All question types share one pipeline instance.
- Programmatic API: call the method for the question you need.
