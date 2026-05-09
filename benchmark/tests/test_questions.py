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
from benchmark.grasp_question import (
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
from benchmark.point_labeling_question import (
    farthest_point_sample,
    parse_q5_multi_labels,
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
    labels = parse_q5_multi_labels("A, C", ["A", "B", "C", "D"])
    assert set(labels) == {"A", "C"}

def test_parse_point_labels_none():
    labels = parse_q5_multi_labels("none", ["A", "B"])
    assert labels == []


# --- action_recognition_question ---
from benchmark.action_recognition_question import heuristic_gt_label, ACTION_CHOICES

def test_heuristic_gt_label_horizontal():
    ee_b = np.array([0.0, 0.0, 0.5])
    ee_a = np.array([0.1, 0.0, 0.5])
    assert heuristic_gt_label(ee_b, ee_a) == "A"

def test_heuristic_gt_label_vertical():
    ee_b = np.array([0.0, 0.0, 0.5])
    ee_a = np.array([0.0, 0.0, 0.8])
    assert heuristic_gt_label(ee_b, ee_a) == "B"

def test_heuristic_gt_label_static():
    ee_b = np.array([0.0, 0.0, 0.5])
    ee_a = np.array([0.0, 0.0, 0.5])
    assert heuristic_gt_label(ee_b, ee_a) == "C"

def test_action_choices_count():
    assert len(ACTION_CHOICES) == 4


# --- temporal_ordering_question ---
from benchmark.temporal_ordering_question import (
    _order_string,
    _random_wrong_permutations,
    build_shuffled_panels,
    SLOT_NAMES,
    PANEL_LETTERS,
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

def test_build_shuffled_panels_shape():
    frames = {s: np.zeros((64, 64, 3), dtype=np.uint8) for s in SLOT_NAMES}
    rng = np.random.default_rng(0)
    composite, letters, correct_s = build_shuffled_panels(frames, rng)
    assert composite.ndim == 3
    assert len(letters) == 5
    assert isinstance(correct_s, str)


# --- completion_proximity_question ---
from benchmark.completion_proximity_question import (
    _parse_a_to_e,
    build_five_panel_composite,
    SLOT_NAMES as CP_SLOT_NAMES,
)

def test_parse_a_to_e_valid():
    assert _parse_a_to_e("The answer is B.") == "B"

def test_parse_a_to_e_invalid():
    assert _parse_a_to_e("I don't know") is None

def test_build_five_panel_composite_shape():
    frames = {s: np.zeros((64, 64, 3), dtype=np.uint8) for s in CP_SLOT_NAMES}
    rng = np.random.default_rng(0)
    composite, gt_letter = build_five_panel_composite(frames, rng)
    assert composite.ndim == 3
    assert gt_letter in list("ABCDE")


# --- forward_dynamics_utils ---
from benchmark.forward_dynamics_utils import rgb_is_informative

def test_rgb_is_informative_uniform_false():
    flat = np.full((100, 100, 3), 128, dtype=np.uint8)
    assert rgb_is_informative(flat) == False

def test_rgb_is_informative_noisy_true():
    rng = np.random.default_rng(0)
    noisy = (rng.random((100, 100, 3)) * 255).astype(np.uint8)
    assert rgb_is_informative(noisy) == True

def test_rgb_is_informative_none():
    assert rgb_is_informative(None) == False
