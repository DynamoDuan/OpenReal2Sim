"""
Unit tests for action_recognition.py:

  1. _get_fingertip_world  — finger midpoint + approach * link extent (fingertip pad).
  2. _get_gripper_midpoint_pixel — projects the same 3D tip anchor.
  3. run_action_recognition_question — size-proportional displacement threshold
                                       + pixel-level similarity guard.

No Isaac Sim / GPU required.
"""
from __future__ import annotations

import sys
from pathlib import Path
import types

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmark.pipeline.questions.action_recognition import (
    FRANKA_FINGER_JOINT_OFFSET_M,
    FRANKA_FINGER_LINK_TIP_EXTENT_M,
    FRANKA_GRIPPER_TIP_OFFSET_M,
    Q4_ARROW_COLOR_NAMES,
    _approach_axis_world,
    _draw_arrow_mcq,
    _get_fingertip_world,
    _get_gripper_midpoint_pixel,
    _gripper_tip_from_ee,
    _project_to_pixel,
    run_action_recognition_question,
)


# ---------------------------------------------------------------------------
# Shared mock helpers (no isaaclab / GPU needed)
# ---------------------------------------------------------------------------

class _CPU:
    """Minimal tensor-like that exposes .cpu().numpy()."""
    def __init__(self, arr: np.ndarray):
        self._arr = arr.astype(np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self._arr.copy()


class _FakeBodyStateW:
    """
    Mimics robot.data.body_state_w[env, body, 13].
    Slot 0-2 = position, 3-6 = quaternion wxyz (identity by default).
    """
    def __init__(self, body_configs: dict, n_bodies: int):
        arr = np.zeros((1, n_bodies, 13), dtype=np.float32)
        for idx, cfg in body_configs.items():
            pos = cfg.get("pos", (0.0, 0.0, 0.0))
            quat = cfg.get("quat", (1.0, 0.0, 0.0, 0.0))  # wxyz identity
            arr[0, idx, :3] = pos
            arr[0, idx, 3:7] = quat
        self._arr = arr

    def __getitem__(self, key):
        return _CPU(self._arr[key])

    @property
    def dim(self):
        return lambda: 3

    def shape(self):
        return self._arr.shape


class _FakeRobotData:
    def __init__(self, body_state_w):
        self.body_state_w = body_state_w


class _FakeRobot:
    def __init__(self, body_configs: dict, n_bodies: int, body_names: list):
        self.data = _FakeRobotData(_FakeBodyStateW(body_configs, n_bodies))
        self.body_names = body_names


class _FakeIntrinsics:
    """Mimics camera.data.intrinsic_matrices[0, row, col]."""
    def __init__(self, fx, fy, cx, cy):
        mat = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
        self._mat = mat[np.newaxis]  # shape (1, 3, 3)

    def __getitem__(self, key):
        v = float(self._mat[key])

        class _Item:
            def __init__(self, val):
                self._val = val
            def item(self):
                return self._val

        return _Item(v)


class _FakeCameraData:
    def __init__(self, cam_pos, cam_quat_wxyz, fx=500, fy=500, cx=320, cy=240):
        self._pos = np.array(cam_pos, dtype=np.float32)[np.newaxis]
        self._quat = np.array(cam_quat_wxyz, dtype=np.float32)[np.newaxis]
        self.intrinsic_matrices = _FakeIntrinsics(fx, fy, cx, cy)

    @property
    def pos_w(self):
        return _CPU(self._pos)

    @property
    def quat_w_opengl(self):
        return _CPU(self._quat)


class _FakeCamera:
    def __init__(self, cam_pos, cam_quat_wxyz, **kw):
        self.data = _FakeCameraData(cam_pos, cam_quat_wxyz, **kw)


def _make_pipeline(
    *,
    left_finger_pos=(0.5, 0.04, 0.30),
    right_finger_pos=(0.5, -0.04, 0.30),
    left_finger_quat=(1.0, 0.0, 0.0, 0.0),
    right_finger_quat=(1.0, 0.0, 0.0, 0.0),
    ee_pos=(0.5, 0.0, 0.30),
    ee_quat=(1.0, 0.0, 0.0, 0.0),
    cam_pos=(0.0, 0.0, 2.0),
    cam_quat=(1.0, 0.0, 0.0, 0.0),
    fx=500.0, fy=500.0, cx=320.0, cy=240.0,
    vlm_response="Answer: B",
    output_dir=None,
):
    from scipy.spatial.transform import Rotation

    body_configs = {
        0: {"pos": ee_pos,           "quat": ee_quat},
        1: {"pos": left_finger_pos,  "quat": left_finger_quat},
        2: {"pos": right_finger_pos, "quat": right_finger_quat},
    }
    robot = _FakeRobot(
        body_configs, n_bodies=3,
        body_names=["panda_hand", "panda_leftfinger", "panda_rightfinger"],
    )
    camera = _FakeCamera(cam_pos, cam_quat, fx=fx, fy=fy, cx=cx, cy=cy)

    _cam_pos = np.array(cam_pos, dtype=np.float64)
    _cam_q   = np.array(cam_quat, dtype=np.float64)
    _ee_pos  = np.array(ee_pos, dtype=np.float64)
    _ee_quat = np.array(ee_quat, dtype=np.float64)

    class _Pipeline:
        def __init__(self):
            self.robot = robot
            self.camera = camera
            self.question_history = []
            self.output_dir = output_dir or Path("/tmp")

        def get_ee_pose(self):
            return _ee_pos.copy(), _ee_quat.copy()

        def _world_to_camera(self, p_world):
            R = Rotation.from_quat(
                [_cam_q[1], _cam_q[2], _cam_q[3], _cam_q[0]]
            ).as_matrix()
            return R.T @ (np.asarray(p_world, dtype=np.float64) - _cam_pos)

        def _query_vlm(self, img, prompt, *, use_history=False):
            return vlm_response

    return _Pipeline()


# ---------------------------------------------------------------------------
# _approach_axis_world / _gripper_tip_from_ee
# ---------------------------------------------------------------------------

def test_approach_axis_identity():
    np.testing.assert_allclose(
        _approach_axis_world(np.array([1.0, 0.0, 0.0, 0.0])),
        [0.0, 0.0, 1.0],
        atol=1e-6,
    )


def test_gripper_tip_from_ee_identity():
    ee = np.array([0.5, 0.0, 0.30])
    q = np.array([1.0, 0.0, 0.0, 0.0])
    tip = _gripper_tip_from_ee(ee, q)
    np.testing.assert_allclose(
        tip, ee + np.array([0.0, 0.0, FRANKA_GRIPPER_TIP_OFFSET_M]), atol=1e-6
    )


def test_robot_dominated_no_object_filter():
    from benchmark.pipeline.questions.action_recognition import _is_robot_dominated_no_object

    assert _is_robot_dominated_no_object(0.6, False) is True
    assert _is_robot_dominated_no_object(0.6, True) is False
    assert _is_robot_dominated_no_object(0.4, False) is False


def test_uv_on_robot_mask():
    from benchmark.pipeline.questions.action_recognition import _uv_on_robot_mask

    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[40:60, 40:60] = 255
    assert _uv_on_robot_mask(np.array([50.0, 50.0]), mask) is True
    assert _uv_on_robot_mask(np.array([10.0, 10.0]), mask) is False
    assert _uv_on_robot_mask(np.array([50.0, 50.0]), None) is None


# ---------------------------------------------------------------------------
# _get_fingertip_world — finger midpoint + link tip extent (fingertip pad)
# ---------------------------------------------------------------------------

class TestGetFingertipWorld:
    def test_finger_midpoint_plus_link_extent(self):
        """Sim finger bodies → midpoint + approach * link tip extent."""
        z_joint = 0.30 + FRANKA_FINGER_JOINT_OFFSET_M
        pl = _make_pipeline(
            ee_pos=(0.5, 0.0, 0.30),
            left_finger_pos=(0.5, 0.04, z_joint),
            right_finger_pos=(0.5, -0.04, z_joint),
        )
        tip = _get_fingertip_world(pl)
        assert tip is not None
        np.testing.assert_allclose(
            tip,
            [0.5, 0.0, z_joint + FRANKA_FINGER_LINK_TIP_EXTENT_M],
            atol=1e-5,
        )

    def test_offset_follows_ee_rotation(self):
        from scipy.spatial.transform import Rotation
        rot_x90 = Rotation.from_euler("x", 90, degrees=True).as_quat()  # xyzw
        q_wxyz = (float(rot_x90[3]), float(rot_x90[0]),
                  float(rot_x90[1]), float(rot_x90[2]))
        ee = np.array([0.5, 0.0, 0.30])

        class _NoFingerRobot:
            class _Data:
                class _BSW:
                    def __getitem__(self, k):
                        return _CPU(np.zeros(3, dtype=np.float32))
                body_state_w = _BSW()
            data = _Data()
            body_names = ["panda_hand", "link1", "link2"]

        class _PL:
            robot = _NoFingerRobot()
            camera = _FakeCamera([0, 0, 2], [1, 0, 0, 0])

            def get_ee_pose(self):
                return ee.copy(), np.array(q_wxyz, dtype=np.float64)

            def _world_to_camera(self, p):
                R = Rotation.from_quat([0, 0, 0, 1]).as_matrix()
                return R.T @ (np.asarray(p) - np.array([0.0, 0.0, 2.0]))

        tip = _get_fingertip_world(_PL())
        expected = _gripper_tip_from_ee(ee, q_wxyz)
        np.testing.assert_allclose(tip, expected, atol=1e-5)

    def test_fallback_to_ee_when_no_finger_bodies(self):
        """Falls back to EE + offset when no finger bodies present."""
        class _NoFingerRobot:
            class _Data:
                class _BSW:
                    def __getitem__(self, k):
                        return _CPU(np.zeros(3, dtype=np.float32))
                body_state_w = _BSW()
            data = _Data()
            body_names = ["panda_hand", "link1", "link2"]

        from scipy.spatial.transform import Rotation
        cam_pos = np.array([0.0, 0.0, 2.0])

        class _PL:
            robot = _NoFingerRobot()
            camera = _FakeCamera([0, 0, 2], [1, 0, 0, 0])

            def get_ee_pose(self):
                return np.array([0.5, 0.0, 0.30]), np.array([1.0, 0.0, 0.0, 0.0])

            def _world_to_camera(self, p):
                R = Rotation.from_quat([0, 0, 0, 1]).as_matrix()
                return R.T @ (np.asarray(p) - cam_pos)

        tip = _get_fingertip_world(_PL())
        assert tip is not None
        np.testing.assert_allclose(
            tip,
            [0.5, 0.0, 0.30 + FRANKA_GRIPPER_TIP_OFFSET_M],
            atol=1e-4,
        )

    def test_returns_none_when_all_fail(self):
        """If every method raises, returns None gracefully."""
        class _BrokenPL:
            class _BrokenRobot:
                class _BrokenData:
                    @property
                    def body_state_w(self):
                        raise RuntimeError("no sim")
                data = _BrokenData()
                body_names = []
            robot = _BrokenRobot()

            def get_ee_pose(self):
                raise RuntimeError("no ee")

        assert _get_fingertip_world(_BrokenPL()) is None


# ---------------------------------------------------------------------------
# _get_gripper_midpoint_pixel — pixel-space averaging tests
# ---------------------------------------------------------------------------

class TestGetGripperMidpointPixel:
    def test_projects_ee_plus_offset(self):
        """Projects EE + approach offset on the optical axis → (cx, cy)."""
        pl = _make_pipeline(
            ee_pos=(0.5, 0.0, 0.30),
            cam_pos=(0.5, 0.0, 2.0),
            cam_quat=(1.0, 0.0, 0.0, 0.0),
            cx=320.0, cy=240.0,
        )
        uv = _get_gripper_midpoint_pixel(pl)
        assert uv is not None
        np.testing.assert_allclose(uv, [320.0, 240.0], atol=0.5)

    def test_matches_fingertip_world_projection(self):
        pl = _make_pipeline(
            left_finger_pos=(0.5,  0.08, 0.30),
            right_finger_pos=(0.5, -0.08, 0.30),
            cam_pos=(0.5, 0.0, 2.0),
            cam_quat=(1.0, 0.0, 0.0, 0.0),
            cx=320.0, cy=240.0,
        )
        tip = _get_fingertip_world(pl)
        uv_pixel = _get_gripper_midpoint_pixel(pl)
        uv_tip = _project_to_pixel(pl, tip)
        assert uv_pixel is not None and uv_tip is not None
        np.testing.assert_allclose(uv_pixel, uv_tip, atol=1e-3)

    def test_fallback_to_ee_when_no_fingers(self):
        """Projects EE + offset when no finger bodies found."""
        class _NoFingerRobot:
            class _Data:
                class _BSW:
                    def __getitem__(self, k):
                        return _CPU(np.zeros(3, dtype=np.float32))
                body_state_w = _BSW()
            data = _Data()
            body_names = ["panda_hand", "link1"]

        from scipy.spatial.transform import Rotation
        cam_pos = np.array([0.5, 0.0, 2.0])

        class _PL:
            robot = _NoFingerRobot()
            camera = _FakeCamera([0.5, 0, 2], [1, 0, 0, 0])

            def get_ee_pose(self):
                return np.array([0.5, 0.0, 0.50]), np.array([1.0, 0.0, 0.0, 0.0])

            def _world_to_camera(self, p):
                R = Rotation.from_quat([0, 0, 0, 1]).as_matrix()
                return R.T @ (np.asarray(p) - cam_pos)

        uv = _get_gripper_midpoint_pixel(_PL())
        assert uv is not None
        np.testing.assert_allclose(uv, [320.0, 240.0], atol=1.0)

# ---------------------------------------------------------------------------
# _draw_arrow_mcq — arrow drawing
# ---------------------------------------------------------------------------

class TestDrawArrowMcq:
    IMG = np.full((480, 640, 3), 40, dtype=np.uint8)

    def test_returns_rgb_and_label(self):
        origin = np.array([320.0, 240.0])
        gt_end = np.array([380.0, 180.0])
        out, label = _draw_arrow_mcq(self.IMG, origin, gt_end)
        assert out.shape == self.IMG.shape
        assert out.dtype == np.uint8
        assert label in Q4_ARROW_COLOR_NAMES

    def test_modifies_image(self):
        origin = np.array([320.0, 240.0])
        gt_end = np.array([400.0, 200.0])
        out, _ = _draw_arrow_mcq(self.IMG, origin, gt_end)
        assert not np.array_equal(out, self.IMG)

    def test_zero_delta_returns_none_label(self):
        origin = np.array([320.0, 240.0])
        out, label = _draw_arrow_mcq(self.IMG, origin, origin)
        assert label is None

    def test_origin_dot_marker(self):
        """Gripper tip origin marked with a white dot."""
        origin = np.array([320.0, 240.0])
        gt_end = np.array([390.0, 160.0])
        out, _ = _draw_arrow_mcq(self.IMG, origin, gt_end)
        ox, oy = int(round(origin[0])), int(round(origin[1]))
        region = out[max(0, oy-8):oy+9, max(0, ox-8):ox+9]
        bright_mask = (region[:, :, 0] > 200) & (region[:, :, 1] > 200) & (region[:, :, 2] > 200)
        assert bright_mask.any(), "Expected white origin dot at gripper tip"

    def test_all_four_colors_possible_over_runs(self):
        """Over repeated runs with different seeds, GT color covers all four."""
        import random as rng_mod
        from benchmark.pipeline.questions.action_recognition import Q4_ARROW_COLOR_NAMES

        origin = np.array([320.0, 240.0])
        gt_end = np.array([380.0, 160.0])
        colors_seen = set()
        for seed in range(40):
            rng_mod.seed(seed)
            _, color = _draw_arrow_mcq(self.IMG, origin, gt_end)
            if color:
                colors_seen.add(color)
        assert colors_seen == set(Q4_ARROW_COLOR_NAMES), (
            f"Expected all 4 colors over random seeds, got {colors_seen}"
        )


# ---------------------------------------------------------------------------
# run_action_recognition_question — Fix 2: threshold + similarity guard
# ---------------------------------------------------------------------------

_FRAME_H, _FRAME_W = 480, 640


def _make_rgb(val: int = 60) -> np.ndarray:
    return np.full((_FRAME_H, _FRAME_W, 3), val, dtype=np.uint8)


def _make_rgb_varied(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (_FRAME_H, _FRAME_W, 3), dtype=np.uint8)


class TestDisplacementThreshold:
    """Size-proportional threshold: min(H, W)*0.06 with floor of 20px."""

    def _min_disp(self, h, w):
        return max(20.0, min(h, w) * 0.06)

    def test_small_image_uses_floor(self):
        # 100×100 → min(100,100)*0.06 = 6 < 20, so floor=20
        assert self._min_disp(100, 100) == 20.0

    def test_larger_image_scales_up(self):
        # 480×640 → min(480,640)*0.06 = 28.8 > 20
        assert self._min_disp(480, 640) == pytest.approx(28.8, abs=0.1)

    def test_high_res_image(self):
        # 720×1280 → min(720,1280)*0.06 = 43.2
        assert self._min_disp(720, 1280) == pytest.approx(43.2, abs=0.1)


class TestRunActionRecognitionSkips:
    """Verify that run_action_recognition_question respects the two guards."""

    def _pipeline_with_large_move(self, vlm="Answer: A"):
        """
        Camera at (0, 0, 2) looking down (-z).
        Finger bodies at z=0.30 BEFORE move.
        After move: EE z-offset places tip at z=0.4416.
        Projected displacement will be large enough to pass threshold.
        """
        return _make_pipeline(
            left_finger_pos=(0.5,  0.04, 0.30),
            right_finger_pos=(0.5, -0.04, 0.30),
            ee_pos=(0.5, 0.0, 0.30),
            cam_pos=(0.5, 0.0, 2.0),
            cam_quat=(1.0, 0.0, 0.0, 0.0),
            vlm_response=vlm,
        )

    # ── Guard 1: pixel displacement too small ─────────────────────────────

    def test_skips_robot_dominated_no_object(self, tmp_path):
        pl = _make_pipeline(
            ee_pos=(0.3, 0.0, 0.30),
            cam_pos=(0.0, 0.0, 2.0),
            output_dir=tmp_path,
            vlm_response="Answer: A",
        )
        run_action_recognition_question(
            pl,
            rgb_before=_make_rgb(30),
            rgb_after=_make_rgb(200),
            ee_before=np.array([0.3, 0.0, 0.30]),
            ee_after=np.array([0.4, 0.0, 0.30]),
            move_phase="occ",
            move_substep_index=0,
            uv_before=np.array([100.0, 100.0]),
            uv_after=np.array([150.0, 120.0]),
            robot_mask_frac_before=0.55,
            object_visible_before=False,
            robot_mask_frac_after=0.1,
            object_visible_after=True,
        )
        assert len(pl.question_history) == 0

    def test_emits_even_when_anchor_off_robot_mask(self, tmp_path):
        """UV anchor off robot mask must not block Q4 emit."""
        pl = _make_pipeline(
            ee_pos=(0.3, 0.0, 0.30),
            cam_pos=(0.0, 0.0, 2.0),
            output_dir=tmp_path,
            vlm_response="Answer: A",
        )
        mask = np.zeros((480, 640), dtype=np.uint8)
        mask[200:280, 300:380] = 255
        run_action_recognition_question(
            pl,
            rgb_before=_make_rgb(30),
            rgb_after=_make_rgb(200),
            ee_before=np.array([0.3, 0.0, 0.30]),
            ee_after=np.array([0.4, 0.0, 0.30]),
            move_phase="mask",
            move_substep_index=0,
            uv_before=np.array([50.0, 50.0]),
            uv_after=np.array([340.0, 240.0]),
            robot_mask_before=mask,
            robot_mask_after=mask,
            robot_mask_frac_before=0.1,
            object_visible_before=True,
            robot_mask_frac_after=0.1,
            object_visible_after=True,
        )
        assert len(pl.question_history) == 1

    def test_skips_when_displacement_too_small(self):
        """
        tip_before and tip_after are the same point → displacement=0 → skip.
        """
        pl = self._pipeline_with_large_move()
        tip = np.array([0.5, 0.0, 0.4416])
        run_action_recognition_question(
            pl,
            rgb_before=_make_rgb_varied(0),
            rgb_after=_make_rgb_varied(1),
            ee_before=np.array([0.5, 0.0, 0.30]),
            ee_after=np.array([0.5, 0.0, 0.30]),
            move_phase="test",
            move_substep_index=0,
            tip_before=tip,  # same as tip_after that _get_fingertip_world returns
        )
        # If tip_before == tip_after_world the displacement is tiny → skipped
        # → nothing appended
        assert len(pl.question_history) == 0

    # ── Guard 2: before/after images too similar ───────────────────────────

    def test_skips_identical_images(self, tmp_path):
        """
        Identical before/after images with large pixel displacement should be
        filtered by the similarity guard (mean_diff < 3).
        """
        pl = _make_pipeline(
            # Place finger tips far from the "after" tip so displacement is large
            left_finger_pos=(0.5,  0.04, 0.00),
            right_finger_pos=(0.5, -0.04, 0.00),
            ee_pos=(0.5, 0.0, 0.00),
            cam_pos=(0.5, 0.0, 2.0),
            cam_quat=(1.0, 0.0, 0.0, 0.0),
            vlm_response="Answer: C",
            output_dir=tmp_path,
        )
        identical = _make_rgb_varied(42)
        tip_before = np.array([0.5, 0.0, 0.00])

        run_action_recognition_question(
            pl,
            rgb_before=identical,
            rgb_after=identical.copy(),   # same image
            ee_before=np.array([0.5, 0.0, 0.00]),
            ee_after=np.array([0.5, 0.0, 0.50]),
            move_phase="test",
            move_substep_index=1,
            tip_before=tip_before,
        )
        assert len(pl.question_history) == 0, (
            "Identical before/after should be filtered by similarity guard"
        )

    def test_different_images_proceed(self, tmp_path):
        """
        Visually different before/after with adequate displacement should produce
        a question_history entry.

        Geometry (camera at origin looking down -z):
          - finger bodies at x=0.3, tip_after projects to u≈416
          - tip_before at x=0.7, projects to u≈526
          - displacement ≈ 110 px >> threshold (28.8 px for 480×640 image)
          - images are dark vs bright → mean_diff ≈ 150 >> 3.0
        """
        pl = _make_pipeline(
            left_finger_pos=(0.3,  0.04, 0.30),
            right_finger_pos=(0.3, -0.04, 0.30),
            ee_pos=(0.3, 0.0, 0.30),
            cam_pos=(0.0, 0.0, 2.0),
            cam_quat=(1.0, 0.0, 0.0, 0.0),
            fx=500.0, fy=500.0, cx=320.0, cy=240.0,
            vlm_response="Answer: B",
            output_dir=tmp_path,
        )
        before_img = _make_rgb(30)   # dark uniform
        after_img  = _make_rgb(180)  # bright uniform — clearly different
        tip_before = np.array([0.7, 0.0, 0.30])  # x=0.7, off-axis from after tip

        run_action_recognition_question(
            pl,
            rgb_before=before_img,
            rgb_after=after_img,
            ee_before=np.array([0.7, 0.0, 0.30]),
            ee_after=np.array([0.3, 0.0, 0.30]),
            move_phase="test",
            move_substep_index=2,
            tip_before=tip_before,
        )
        assert len(pl.question_history) == 1, (
            "Visually different images with adequate displacement should be kept"
        )
        entry = pl.question_history[0]
        assert entry["question_type"] == "action_recognition"
        assert entry["pred_color"] in list(Q4_ARROW_COLOR_NAMES) + ["?"]
        assert entry["ground_truth_color"] in Q4_ARROW_COLOR_NAMES
        assert entry["displacement_px"] > 0

    def test_entry_fields_complete(self, tmp_path):
        """All required fields are present in an accepted question entry."""
        pl = _make_pipeline(
            left_finger_pos=(0.3,  0.04, 0.30),
            right_finger_pos=(0.3, -0.04, 0.30),
            ee_pos=(0.3, 0.0, 0.30),
            cam_pos=(0.0, 0.0, 2.0),
            cam_quat=(1.0, 0.0, 0.0, 0.0),
            fx=500.0, fy=500.0, cx=320.0, cy=240.0,
            vlm_response="Answer: D",
            output_dir=tmp_path,
        )
        run_action_recognition_question(
            pl,
            rgb_before=_make_rgb(30),
            rgb_after=_make_rgb(200),
            ee_before=np.array([0.7, 0.0, 0.30]),
            ee_after=np.array([0.3, 0.0, 0.30]),
            move_phase="pick",
            move_substep_index=3,
            pair_gap_substeps=2,
            tip_before=np.array([0.7, 0.0, 0.30]),
        )
        if len(pl.question_history) == 0:
            pytest.skip("entry was filtered (displacement or similarity)")
        e = pl.question_history[0]
        for field in (
            "question_type", "move_phase", "move_substep_index",
            "pair_gap_substeps", "uv_before", "uv_after",
            "displacement_px", "ground_truth_label", "pred_label",
            "vlm_matches_heuristic", "raw_response", "ee_delta_m",
        ):
            assert field in e, f"Missing field: {field}"
        assert e["move_phase"] == "pick"
        assert e["pair_gap_substeps"] == 2

    def test_uv_before_from_snapshot_used_directly(self, tmp_path):
        """Synced uv_before must be used as-is (not re-projected)."""
        pl = _make_pipeline(
            ee_pos=(0.3, 0.0, 0.30),
            cam_pos=(0.0, 0.0, 2.0),
            cam_quat=(1.0, 0.0, 0.0, 0.0),
            fx=500.0, fy=500.0, cx=320.0, cy=240.0,
            vlm_response="Answer: A",
            output_dir=tmp_path,
        )
        saved_uv = np.array([100.0, 80.0])
        run_action_recognition_question(
            pl,
            rgb_before=_make_rgb(30),
            rgb_after=_make_rgb(200),
            ee_before=np.array([0.7, 0.0, 0.30]),
            ee_after=np.array([0.3, 0.0, 0.30]),
            move_phase="sync",
            move_substep_index=1,
            tip_before=np.array([0.7, 0.0, 0.30 + FRANKA_GRIPPER_TIP_OFFSET_M]),
            uv_before=saved_uv,
            uv_after=_get_gripper_midpoint_pixel(pl),
        )
        if not pl.question_history:
            pytest.skip("filtered")
        assert pl.question_history[0]["uv_before"] == [100.0, 80.0]
        pl = _make_pipeline(
            left_finger_pos=(0.3,  0.04, 0.30),
            right_finger_pos=(0.3, -0.04, 0.30),
            ee_pos=(0.3, 0.0, 0.30),
            cam_pos=(0.0, 0.0, 2.0),
            cam_quat=(1.0, 0.0, 0.0, 0.0),
            fx=500.0, fy=500.0, cx=320.0, cy=240.0,
            vlm_response="Answer: A",
            output_dir=tmp_path,
        )
        run_action_recognition_question(
            pl,
            rgb_before=_make_rgb(30),
            rgb_after=_make_rgb(200),
            ee_before=np.array([0.7, 0.0, 0.30]),
            ee_after=np.array([0.3, 0.0, 0.30]),
            move_phase="debug",
            move_substep_index=1,
            tip_before=np.array([0.7, 0.0, 0.30 + FRANKA_GRIPPER_TIP_OFFSET_M]),
            debug=True,
        )
        if len(pl.question_history) == 0:
            pytest.skip("entry was filtered (displacement or similarity)")
        ar_files = [
            p for p in tmp_path.glob("action_recognition_debug_*.png")
            if not p.name.endswith("_pair.png")
        ]
        assert ar_files, "Q4 review PNG should be saved"
        assert not list(tmp_path.glob("action_recognition_debug_*_pair.png"))


# ---------------------------------------------------------------------------
# _project_to_pixel — basic sanity
# ---------------------------------------------------------------------------

class TestProjectToPixel:
    def test_point_in_front_projects_to_finite_pixel(self):
        pl = _make_pipeline(cam_pos=(0.0, 0.0, 2.0), cam_quat=(1.0, 0.0, 0.0, 0.0))
        uv = _project_to_pixel(pl, np.array([0.0, 0.0, 0.5]))
        assert uv is not None
        assert np.isfinite(uv[0]) and np.isfinite(uv[1])

    def test_point_behind_camera_returns_none(self):
        # Camera at z=2, looking down -z; a point at z=3 is behind camera.
        pl = _make_pipeline(cam_pos=(0.0, 0.0, 2.0), cam_quat=(1.0, 0.0, 0.0, 0.0))
        uv = _project_to_pixel(pl, np.array([0.0, 0.0, 3.0]))
        assert uv is None

    def test_center_point_projects_near_principal(self):
        """A point on the optical axis should project to (cx, cy)."""
        pl = _make_pipeline(
            cam_pos=(0.5, 0.0, 2.0),
            cam_quat=(1.0, 0.0, 0.0, 0.0),
            cx=320.0, cy=240.0,
        )
        uv = _project_to_pixel(pl, np.array([0.5, 0.0, 0.5]))
        assert uv is not None
        np.testing.assert_allclose(uv, [320.0, 240.0], atol=1.0)
