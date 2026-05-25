"""
Unit tests for benchmark question modules.
No Isaac Sim or GPU required.

Run locally::

    python3 -m pip install --user pytest numpy opencv-python-headless pillow
    python3 -m pytest benchmark/tests/test_questions.py -v

``-v`` / ``--verbose`` prints one line per test (name and PASSED/FAILED).
For more detail on failures use ``--tb=long``. End-to-end (Isaac + Docker) is not run here;
see ``benchmark/scripts/run_e2e_scene_docker.sh``.
"""
import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

# --- grasp_question ---
from benchmark.pipeline.questions.grasp import (
    _quat_wxyz_to_rotmat,
    ground_truth_from_task,
    object_name_from_task_config,
)

def test_quat_wxyz_to_rotmat_identity():
    R = _quat_wxyz_to_rotmat(np.array([1.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(R, np.eye(3), atol=1e-6)

def test_ground_truth_from_task_missing():
    with pytest.raises(ValueError):
        ground_truth_from_task({})

def test_ground_truth_from_task_ok():
    task = {"reference_trajectory": [{"grasp_pose": [0, 0, 0, 1, 0, 0, 0]}]}
    gt = ground_truth_from_task(task)
    assert "position_3d" in gt
    assert "quat_wxyz" in gt
    assert "approach_angle_2d" in gt

def test_object_name_from_task_config_fallback():
    name = object_name_from_task_config("video_00210", {})
    assert isinstance(name, str) and len(name) > 0


# --- point_labeling_question ---
from benchmark.pipeline.questions.point_labeling import (
    farthest_point_sample,
    parse_point_labels,
)

def test_farthest_point_sample_fewer_than_k():
    pts = np.array([[0, 0], [1, 1], [2, 2]], dtype=np.float32)
    rng = np.random.default_rng(0)
    out = farthest_point_sample(pts, k=10, rng=rng)
    assert len(out) == 3

def test_farthest_point_sample_exact_k():
    pts = np.random.default_rng(42).random((20, 2)).astype(np.float32)
    rng = np.random.default_rng(0)
    out = farthest_point_sample(pts, k=5, rng=rng)
    assert len(out) == 5

def test_parse_point_labels_basic():
    labels = parse_point_labels("A, C", ["A", "B", "C", "D"])
    assert set(labels) == {"A", "C"}

def test_parse_point_labels_none():
    labels = parse_point_labels("none", ["A", "B"])
    assert labels == []


# --- action_recognition_question ---
from benchmark.pipeline.questions.action_recognition import heuristic_gt_label, ACTION_CHOICES

def test_heuristic_gt_label_horizontal():
    ee_b = np.array([0.0, 0.0, 0.5])
    ee_a = np.array([0.1, 0.0, 0.5])
    assert heuristic_gt_label(ee_b, ee_a) == "A"

def test_heuristic_gt_label_vertical():
    ee_b = np.array([0.0, 0.0, 0.5])
    ee_a = np.array([0.0, 0.0, 0.8])
    assert heuristic_gt_label(ee_b, ee_a) == "B"

# --- grid_utils / closed-loop ---
from benchmark.pipeline.execution.grid import (
    clamp_move,
    format_tile,
    legal_moves,
    neighbor_tiles,
    parse_tile,
    pixel_to_tile,
)

def test_neighbor_tiles_center_10():
    n = neighbor_tiles("e5", grid_n=10)
    assert "e5" not in n
    assert "e6" in n
    assert "d5" in n

def test_clamp_move_invalid_snaps():
    move, inv = clamp_move("e5", "a0", grid_n=10)
    assert inv is True
    assert move in legal_moves("e5", 10)

def test_pixel_to_tile_roundtrip():
    t = pixel_to_tile(100, 50, 200, 100, grid_n=10)
    c, r = parse_tile(t, 10)
    assert format_tile(c, r, 10) == t


def test_heuristic_gt_label_static():
    ee_b = np.array([0.0, 0.0, 0.5])
    ee_a = np.array([0.0, 0.0, 0.5])
    assert heuristic_gt_label(ee_b, ee_a) == "C"

def test_action_choices_count():
    assert len(ACTION_CHOICES) == 4


# --- temporal_ordering_question ---
from benchmark.pipeline.questions.temporal_ordering import (
    PANEL_LETTERS,
    _order_string,
    _random_wrong_permutations,
    _select_frames,
    build_shuffled_panels,
)

def test_order_string():
    s = _order_string(["A", "B", "C", "D", "E"])
    assert isinstance(s, str) and len(s) > 0

def test_random_wrong_permutations_count():
    correct = list(PANEL_LETTERS)
    rng = np.random.default_rng(0)
    wrongs = _random_wrong_permutations(correct, rng, n_wrong=3)
    assert len(wrongs) == 3
    for w in wrongs:
        assert w != correct

def test_select_frames_canonical_four_stages():
    rng = np.random.default_rng(0)
    ref = np.full((32, 32, 3), 0, dtype=np.uint8)
    pool = [
        ("pre_grasp", np.full((32, 32, 3), 5, dtype=np.uint8)),
        ("grasping", np.full((32, 32, 3), 10, dtype=np.uint8)),
        ("post_lift", np.full((32, 32, 3), 12, dtype=np.uint8)),
        ("settle_1", np.full((32, 32, 3), 80, dtype=np.uint8)),
        ("terminal", np.full((32, 32, 3), 200, dtype=np.uint8)),
    ]
    selected = _select_frames(pool, ref, rng)
    slots = [s for s, _ in selected]
    assert len(selected) == 4
    assert slots == ["grasping", "post_lift", "settle_1", "terminal"]


def test_select_frames_skips_ref_dupes():
    rng = np.random.default_rng(0)
    ref = np.full((32, 32, 3), 10, dtype=np.uint8)
    pool = [
        ("grasping", np.full((32, 32, 3), 10, dtype=np.uint8)),
        ("post_lift", np.full((32, 32, 3), 50, dtype=np.uint8)),
        ("settle_0", np.full((32, 32, 3), 80, dtype=np.uint8)),
        ("terminal", np.full((32, 32, 3), 120, dtype=np.uint8)),
    ]
    selected = _select_frames(pool, ref, rng)
    slots = [s for s, _ in selected]
    assert "grasping" not in slots
    assert len(selected) == 3

def test_build_shuffled_panels_shape():
    frames = [
        ("pre_grasp", np.zeros((64, 64, 3), dtype=np.uint8)),
        ("settle_0", np.full((64, 64, 3), 40, dtype=np.uint8)),
        ("post_place", np.full((64, 64, 3), 80, dtype=np.uint8)),
    ]
    ref = np.full((64, 64, 3), 128, dtype=np.uint8)
    rng = np.random.default_rng(0)
    vlm_images, letters, composite = build_shuffled_panels(frames, ref, rng)
    assert composite.ndim == 3
    assert len(letters) == 3
    assert len(vlm_images) == 4  # reference + 3 panels


# --- task_completion (Q7 floating at settle) ---
from benchmark.pipeline.questions.task_completion import (
    _is_rotation_task,
    _parse_abc,
    _success_placement_hint,
)
from benchmark.runner.episode_utils import ensure_place_in_task_description, place_goal_screen_phrase

def test_parse_abc_valid():
    assert _parse_abc("Answer: B") == "B"

def test_parse_abc_invalid():
    assert _parse_abc("I don't know") is None

def test_is_rotation_task():
    assert _is_rotation_task("Pick up the pen and rotate counter-clockwise.")
    assert not _is_rotation_task("Place the object to the right.")


def test_place_goal_screen_phrase():
    assert place_goal_screen_phrase("right") == (
        "on the other side of the screen (to the right in the image)"
    )
    assert place_goal_screen_phrase("left") == (
        "on the other side of the screen (to the left in the image)"
    )


def test_ensure_place_in_task_description():
    assert ensure_place_in_task_description(
        "Pick up the pen and rotate counter-clockwise.", place_direction="right"
    ) == (
        "Pick up the pen and rotate counter-clockwise. "
        "Then place it on the ground on the other side of the screen (to the right in the image)."
    )
    assert ensure_place_in_task_description(
        "Pick up the pen and place it on the ground."
    ) == "Pick up the pen and place it on the ground."
    assert ensure_place_in_task_description("Replace the cap", place_direction="right") == (
        "Replace the cap. Then place it on the ground on the other side of the screen (to the right in the image)."
    )


def test_success_placement_hint():
    assert _success_placement_hint(
        "Pick up the pen and rotate counter-clockwise. "
        "Then place it on the ground on the other side of the screen (to the right in the image)."
    ) == "on the other side of the screen (to the right in the image)"
    assert _success_placement_hint("Place the object to the right") == "to the right side"
    assert _success_placement_hint("Pick up the mug") == "on the ground"


# --- forward_dynamics_utils ---
from benchmark.pipeline.questions.forward_dynamics.utils import rgb_is_informative

def test_rgb_is_informative_uniform_false():
    flat = np.full((100, 100, 3), 128, dtype=np.uint8)
    assert rgb_is_informative(flat) == False

def test_rgb_is_informative_noisy_true():
    rng = np.random.default_rng(0)
    noisy = (rng.random((100, 100, 3)) * 255).astype(np.uint8)
    assert rgb_is_informative(noisy) == True

def test_rgb_is_informative_none():
    assert rgb_is_informative(None) == False


# --- episode seed ---
from benchmark.runner.episode_utils import episode_seed, model_seed_salt


def test_model_seed_salt_offsets_per_model():
    assert model_seed_salt(0, 0) == 0
    assert model_seed_salt(0, 5) == 5
    assert model_seed_salt(100, 2) == 102


def test_episode_seed_differs_by_model_salt():
    s0 = episode_seed("scene_00129", model_seed_salt(0, 0))
    s1 = episode_seed("scene_00129", model_seed_salt(0, 1))
    assert s0 != s1
