# Benchmark readiness

Quick guide to figuring out which of your scenes are usable for VLM QA benchmark
generation, and what to do about the ones that aren't.

## TL;DR

```bash
# 1. See where you stand
python3 scripts/check_vlm_qa_ready.py

# 2. If "needs grasp_pose injection" > 0:
python3 scripts/check_vlm_qa_ready.py --write-lists  # writes vlm_qa_*.txt
python3 scripts/inject_grasp_pose.py --keys-file vlm_qa_runnable.txt

# 3. Recheck
python3 scripts/check_vlm_qa_ready.py
```

## The three readiness tiers

Every scene in `outputs/<id>` falls into one of these:

| tier | what it means | use it for |
|---|---|---|
| **REAL-DEMO** | task.json has a real recorded human trajectory (no `_synthesized` block) | full benchmark — every question type works, ground truth is "what a human actually did" |
| **Q1-RUNNABLE** | task.json is synthesized but has a `grasp_pose` filled in from `grasps/*.npz` | full benchmark — Q1 ground truth is "GraspNet's best pick / human-curated grasp" |
| **RUNNABLE** | task.json exists, robot pose is IK-reachable, all USDs on disk, but `grasp_pose` is still empty | every question except Q1 (Q1 will crash with `reference_trajectory missing in task.json`) |
| not runnable | grasps weak with no human curation, or USDs missing, etc. | nothing — fix the underlying issue first |

In practice we always want at least Q1-RUNNABLE. The injection step is cheap
and deterministic.

## What makes a synthetic task "real" enough?

The benchmark only reads a few fields from `reference_trajectory[0]`:

| consumer | field | comes from in synthetic |
|---|---|---|
| `run_benchmark.py:310` | `robot_pose` | `repatch_robot_poses.py` — computed from scene geometry, picked to be IK-reachable |
| `grasp_question.py:39` (Q1) | `grasp_pose` | `inject_grasp_pose.py` — top-scored grasp in `outputs/<id>/grasps/<oid>_<name>_grasp.npz`, preferring score=10.0 human-curated grasps |
| `randomizer.py:146` (optional) | `pregrasp_pose` | `inject_grasp_pose.py` — `grasp_pose` offset 5 cm along the negative approach axis |
| `randomizer.py:125, 172` (rare) | `object_trajectory` | not filled — only used by replay/randomizer modes, not by the main benchmark flow |

So after `synthesize_task_json.py` + `repatch_robot_poses.py` +
`inject_grasp_pose.py`, a synthetic task has the same fields the benchmark
actually reads as a real-demo task. The remaining difference is *what the
ground truth represents*:

- **Real-demo Q1:** "did the VLM pick the same grasp the human used in the recorded clip?"
- **Synthetic Q1:** "did the VLM pick a grasp close to the highest-scored candidate from GraspNet?"

Both are valid signals; the first is closer to "human-aligned" and the second
is closer to "model-aligned." Pick whichever fits your evaluation goal.

## The fix scripts

All three are idempotent and accept a `--keys-file` of one id per line.

### `synthesize_task_json.py`

Reads `outputs/<id>/simulation/scene.json` and writes a minimal
`tasks/<id>/task.json` with the object list, camera info, background USD path,
and a single `reference_trajectory` row with a default Franka `robot_pose`.
Symlinks `tasks/<id>/background.usd` to the real USD.

Run this for scenes that have a `scene.json` but no `task.json`.

### `repatch_robot_poses.py`

Replaces the default `robot_pose` in `reference_trajectory[0]` with one
computed by `robot_placement_candidates_v2` (port of the sim_utils helper).
The result is a robot base placement where IK actually converges on the
grasp, so Phase-1 doesn't loop until timeout.

Run this on any task.json that came out of `synthesize_task_json.py`.

### `inject_grasp_pose.py` (new in this PR)

Reads the best grasp from `outputs/<id>/grasps/<oid>_<name>_grasp.npz` and
writes it as `reference_trajectory[0].grasp_pose` + `pregrasp_pose`. Prefers
human-curated grasps (score == 10.0 sentinel from `gripper_pose_editor.py`)
over GraspNet's top auto candidate.

Run this on any task.json without a `grasp_pose` if you want Q1 to work.

## When you can't fix it

Two failure modes don't have an automatic fix:

1. **Weak grasps** — auto generator found nothing usable and no one curated a
   grasp in the GUI. Open the scene in `motion/tool/gripper_pose_editor` and
   draw a grasp manually. That writes a score=10.0 sentinel grasp the
   inject script will pick up.

2. **Missing `scene.json`** — the reconstruction pipeline never ran or
   crashed for this scene. Re-run reconstruction; nothing downstream works
   without it.

## What `check_vlm_qa_ready.py` is checking, in plain English

For each `outputs/<id>`:

1. Every object's grasp file has at least one grasp we can trust (auto
   top-score ≥ 0.5 with ≥ 50 candidates, OR a human-curated grasp).
2. `tasks/<id>/task.json` exists and parses as JSON.
3. Every USD path mentioned in the task.json points to a file that actually
   exists on disk (this caught a pile of `/app/outputs/` vs `/app/tasks/`
   path-prefix mistakes — the script handles both).
4. `outputs/<id>/simulation/scene.json` exists.
5. `reference_trajectory[0].grasp_pose` is present and non-empty.

If any of (1)–(4) fails, the scene isn't runnable. If only (5) fails, it's
runnable but Q1 will crash — run the inject script and you're done.
