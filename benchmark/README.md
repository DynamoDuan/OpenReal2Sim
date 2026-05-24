# OpenReal2Sim Benchmark

Pick-and-place evaluation pipeline: Isaac Lab simulation + VLM (Q1–Q7).

## Quick start

```bash
conda activate issaclab
cd /home/peiqiduan/OpenReal2Sim/benchmark
python run_benchmark.py --key video_00210 --vlm-url http://localhost:5000
```

With a YAML config (recommended for repeated runs):

```bash
python run_benchmark.py --config configs/example.yaml
```

---

## Layout

```
benchmark/
├── run_benchmark.py          # entry point
├── configs/
│   └── example.yaml          # all knobs with defaults
│
├── runner/
│   ├── sim_bootstrap.py      # Isaac Lab env init (shared)
│   └── tasks/
│       └── simple_pick_place.py   # full episode orchestration
│
├── pipeline/
│   ├── pipeline.py           # BenchmarkPipeline class
│   ├── camera_mixin.py       ┐
│   ├── vlm_mixin.py          ├ BenchmarkPipeline internals
│   ├── visualizer_mixin.py   ┘
│   ├── placement_mixin.py    ┘
│   │
│   ├── execution/            # physical robot execution
│   │   ├── grasp_replay.py   # task.json grasp trajectory replay
│   │   ├── closed_loop.py    # closed-loop VLM placement
│   │   └── grid.py           # 10×10 tile grid utilities
│   │
│   ├── schedule/             # WHEN to ask questions
│   │   ├── at_settle.py      # Q2–Q5: at settle nodes only
│   │   └── post_episode.py   # Q6–Q7: after placement completes
│   │
│   └── questions/            # HOW each question is asked
│       ├── grasp.py              # Q1
│       ├── spatial_relation.py   # Q2
│       ├── point_labeling.py     # Q3
│       ├── action_recognition.py # Q4
│       ├── forward_dynamics/     # Q5
│       ├── temporal_ordering.py  # Q6
│       ├── completion_proximity.py # Q7
│       └── direction_verdict.py  # PDDL geometric scoring (not a VLM Q)
│
├── sim_env/                  # Isaac Lab environment wrappers
└── tests/
    ├── test_questions.py        # unit tests (no GPU)
    └── run_integration_test.sh  # full episode test (needs issaclab + GPU)
```

---

## Question taxonomy

| Q  | Name | When | Enabled by |
|----|------|------|-----------|
| Q1 | Grasp MCQ | pre-physics, once | always |
| Q2 | Spatial relation | settle nodes only | always |
| Q3 | Point labeling | settle nodes only | always |
| Q4 | Action recognition | settle nodes only | `--action-recognition` |
| Q5 | Forward dynamics | settle nodes only | `--forward-dynamics` |
| Q6 | Temporal ordering | post-episode only | always |
| Q7 | Completion proximity | post-episode only | always |

**Settle node** = after each IK move finishes and the robot is stationary.
Q2–Q5 only fire at settle nodes; Q6–Q7 only fire after the full episode.

---

## CLI flags

```
python run_benchmark.py \
  --key video_00210 \
  --vlm-url http://localhost:5000 \
  --placement-mode ee_com_xy_ground \
  --place-direction right \
  --output-tag v1 \
  \
  # Optional question families
  --action-recognition                 # enable Q4
  --action-recognition-frequency 1     # fire Q4 every N settle nodes (default 1)
  --forward-dynamics                   # enable Q5
  \
  # Placement mode
  --closed-loop-placement              # VLM steers each IK step
  --closed-loop-max-steps 8
  --closed-loop-grid-n 10              # 10×10 or 5×5
  --closed-loop-connectivity 4         # 4 or 8
  --floating-at-settle                 # open-loop: Q2–Q5 at settle nodes
  \
  # PDDL verdict margins
  --pddl-margin-initial 0.05
  --pddl-margin-table 0.03
```

---

## Output

Each run writes to `benchmark/output/<key>_<tag>/`:

```
rgb_after_grasp.png
segmask_after_grasp.png
placement_debug_*.png
<key>_results.json           # all Q1–Q7 answers + ground truth
episode_verdict.json         # pass/fail summary
pddl_direction_verdict.json
```

---

## Unit tests (no GPU)

```bash
conda activate issaclab
cd /home/peiqiduan/OpenReal2Sim
pytest benchmark/tests/test_questions.py -v
```

## Integration test (GPU + Isaac Lab)

```bash
bash benchmark/tests/run_integration_test.sh video_00210
```
