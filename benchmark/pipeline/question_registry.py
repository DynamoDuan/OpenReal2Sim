"""
Supported benchmark question families (v2 layout).

- Main line: two-round VLM pick / place (legacy method name: ``ask_q4_waypoint``).
- Floating: interleaved in ``run_simple_pick_place`` (no CLI flags): Q1 before grasp
  (``q1_task_helpers``), then after function-point sampling: SimplePosition, Q5
  (``q5_task_helpers``), then Q4; **Q6** during ``execute_placement`` moves; **Q7** and **Q8**
  after a successful ``execute_placement`` (Q7: order of 5; Q8: which of 3 is nearest done).

Ground truth:
- **Placement** (left/right instruction): `direction_instruction_verdict` (PDDL-style
  four predicates on world +X) — this is the canonical success bit for the main task.
- **Q1 / Q5 / simple position**: use simulator geometry (or labels), not the PDDL
  problem file, unless you extend the domain.
"""

from __future__ import annotations

from enum import Enum


class QuestionFamily(str, Enum):
    Q1_GRASP = "q1_grasp_selection"
    """VLM multiple-choice grasp selection (``BenchmarkPipeline.ask_q1_...``)."""

    Q5_MASK_POINTS = "q5_point_on_object"
    """
    Which labeled pixels are on the manipulated object mask (multi-label).
    ``q5_task_helpers.run_floating_q5_mask_points`` in ``run_benchmark``.
    """

    SIMPLE_POSITION = "simple_position_vqa"
    """6-way relative direction in camera frame (`pipeline/questions/simple_position_vqa.py`)."""

    MAIN_TWO_ROUND_PICK_PLACE = "main_two_round_pick_place"
    """
    Round 1: target tile; round 2: table Q + object P + post tile.
    Implementation: ``BenchmarkPipeline.ask_q4_waypoint`` (+ ``execute_placement``).
    """

    Q6_TWO_FRAME_ACTION = "q6_two_frame_action"
    """
    Image pair (t−gap, t) in move substeps, not adjacent frames. Hook registration as above.
    See ``q6_two_frame_action.py`` and ``BenchmarkPipeline.q6_pair_gap_substeps``.
    """

    Q7_TEMPORAL_ACTION_ORDER = "q7_temporal_action_order"
    """
    Five stage RGBs: pre-grasp, post-lift, stable-over-goal, after-putdown before release,
    post-stabilize. Mid frames avoid mid-trajectory motion blur / out-of-FOV empty panels.
    See ``q7_temporal_action_order.py``.
    """

    Q8_NEAREST_TO_COMPLETION = "q8_nearest_to_completion"
    """
    Five shuffled panels (A–E), same stages as Q7: pre, lift, two mid placement, post-place.
    Which is closest to "complete". GT = post_place. See ``q8_nearest_to_completion.py``.
    """


# Removed from the active codebase (kept only in old backups):
# - Q2 MOKA two-object waypoint
# - Q3 two-frame “which joint moved”
