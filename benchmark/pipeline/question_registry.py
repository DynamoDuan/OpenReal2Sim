"""
Supported benchmark question families.

- Main line: two-round VLM pick / place (``ask_placement_question`` + ``execute_placement``).
- Floating questions interleaved in ``run_simple_pick_place``:
  - ``grasp_question``: grasp MCQ before the physical grasp
  - ``spatial_relation_question``: 6-way relative direction from simulator geometry
  - ``point_labeling_question``: which labeled pixels are on the object mask
  - ``action_recognition_question`` (optional, ``--action-recognition``): two-frame EE motion classifier
    on a fixed substep cadence during ``execute_placement``
  - ``forward_dynamics_question`` (optional, ``--forward-dynamics``): four counterfactual EE nudges
    rendered inline after post-grasp-lift
  - ``temporal_ordering_question``: order five stage frames chronologically (after placement)
  - ``completion_proximity_question``: which of five panels is closest to task completion

Ground truth:
- **Placement** (left/right instruction): ``direction_instruction_verdict`` (PDDL-style
  four predicates on world +X) — this is the canonical success bit for the main task.
- **Grasp / point-labeling / spatial relation**: simulator geometry or task labels, not PDDL.
"""

from __future__ import annotations

from enum import Enum


class QuestionFamily(str, Enum):
    GRASP_SELECTION = "grasp_selection"
    """VLM multiple-choice grasp pose selection (``BenchmarkPipeline.ask_grasp_question``)."""

    SPATIAL_RELATION = "spatial_relation"
    """6-way relative direction in camera frame (``pipeline/questions/simple_position_vqa.py``)."""

    PLACEMENT = "placement"
    """
    Round 1: target tile; round 2: table Q + object P + post tile.
    Implementation: ``BenchmarkPipeline.ask_placement_question`` (+ ``execute_placement``).
    """

    POINT_LABELING = "point_labeling"
    """
    Which labeled pixels are on the manipulated object mask (multi-label).
    ``point_labeling_question.run_point_labeling_question`` in ``run_benchmark``.
    """

    ACTION_RECOGNITION = "action_recognition"
    """
    Image pair (t−gap, t) in ``apply_actions`` substeps during placement ``move_to_ik``.
    Enabled when ``BenchmarkPipeline.action_recognition_flag`` and ``action_recognition_frequency > 0``; gap from
    ``action_recognition_gap_substeps``. See ``action_recognition_question.py``.
    """

    TEMPORAL_ORDERING = "temporal_ordering"
    """
    Five stage RGBs: pre-grasp, post-lift, stable-over-goal, after-putdown before release,
    post-stabilize. Mid frames avoid mid-trajectory motion blur / out-of-FOV empty panels.
    See ``temporal_ordering_question.py``.
    """

    COMPLETION_PROXIMITY = "completion_proximity"
    """
    Five shuffled panels (A–E), same stages as temporal ordering: pre, lift, two mid, post-place.
    Which is closest to "complete". GT = post_place. See ``completion_proximity_question.py``.
    """

    FORWARD_DYNAMICS = "forward_dynamics"
    """
    Snapshot physics, four horizontal EE moves (base ±X/±Y) with object re-coupled during the
    nudge, then optional gripper-open + settle.
    Default ``B=1`` with five envs (env 0 = main, envs 1–4 = Q9 directions); optional
    ``--batched-four-env`` uses four cloned envs for batched IK.
    See ``forward_dynamics_question.py``.
    """

    FINGER_TRAJECTORY = "finger_trajectory"
    """
    Video-based MCQ: four trajectories overlaid on the first frame, one of which is the
    ground-truth thumb-index midpoint path extracted by WiLoR. The VLM must identify
    which trajectory (A-D) is correct.
    Requires a real video input (not simulator RGB). GroundingDINO is used to confirm
    hand presence before running WiLoR per-frame.
    See ``finger_trajectory_question.py``.
    """
