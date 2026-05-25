"""
Tests for the rotation MCQ (Q4) drawing and CW/CCW determination.

No Isaac Sim / GPU required.  Saves annotated PNGs to /tmp for visual inspection.
Run with:  pytest benchmark/tests/test_rotation_mcq.py -v
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmark.pipeline.questions.action_recognition import (
    _approach_axis_world,
    _ROTATION_ARC_SWEEP_DEG,
    _build_rotation_arc_pts,
    _gt_cw_on_screen_from_quats,
    explain_rotation_gt_cw,
    _draw_rotation_mcq,
    _gt_cw_camera_frame,
    _parse_task_rotation_command,
    _rotation_mcq_allowed,
    _resolve_gt_cw_from_command,
    _rotation_delta_signed_deg,
    wrist_delta_deg_for_screen_rotation,
    Q4_ARROW_COLOR_NAMES,
)

# ---------------------------------------------------------------------------
# Mock pipeline (same pattern as test_action_recognition.py)
# ---------------------------------------------------------------------------

class _FakeIntrinsics:
    def __init__(self, fx, fy, cx, cy):
        mat = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
        self._mat = mat[np.newaxis]

    def __getitem__(self, key):
        v = float(self._mat[key])
        class _Item:
            def __init__(self, val): self._val = val
            def item(self): return self._val
        return _Item(v)


class _FakeCameraData:
    def __init__(self, cam_pos, fx=500, fy=500, cx=320, cy=240):
        self.intrinsic_matrices = _FakeIntrinsics(fx, fy, cx, cy)


class _FakeCamera:
    def __init__(self, cam_pos, fx=500, fy=500, cx=320, cy=240):
        self.data = _FakeCameraData(cam_pos, fx, fy, cx, cy)


def _make_pipeline(cam_pos, cam_quat_wxyz, ee_pos, ee_quat_wxyz=(1,0,0,0),
                   fx=500, fy=500, cx=320, cy=240):
    """Mock pipeline with working _world_to_camera."""
    _cp = np.array(cam_pos, dtype=np.float64)
    _cq = np.array(cam_quat_wxyz, dtype=np.float64)
    _R  = Rotation.from_quat([_cq[1], _cq[2], _cq[3], _cq[0]]).as_matrix()

    class _PL:
        camera = _FakeCamera(cam_pos, fx, fy, cx, cy)

        def _world_to_camera(self, p_world):
            return _R.T @ (np.asarray(p_world, dtype=np.float64) - _cp)

    return _PL()


# ---------------------------------------------------------------------------
# _gt_cw_camera_frame
# ---------------------------------------------------------------------------

class TestGtCwCameraFrame:
    """Verify camera-frame CW/CCW detection is correct for known setups."""

    def test_topdown_world_z_up_is_ccw(self):
        """Top-down camera (looks down -z). Rotation axis = world +Z → CCW in image."""
        pl = _make_pipeline(
            cam_pos=(0, 0, 2), cam_quat_wxyz=(1, 0, 0, 0),
            ee_pos=(0, 0, 0)
        )
        # axis_world = +Z; in camera frame → axis_cam[2] > 0 → CCW (False)
        gt_cw = _gt_cw_camera_frame(np.array([0, 0, 1.0]), np.array([0, 0, 0]), pl)
        assert gt_cw is False, f"Expected CCW (False), got {gt_cw}"

    def test_topdown_world_z_down_is_cw(self):
        """Top-down camera. Rotation axis = world -Z → CW in image."""
        pl = _make_pipeline(
            cam_pos=(0, 0, 2), cam_quat_wxyz=(1, 0, 0, 0),
            ee_pos=(0, 0, 0)
        )
        gt_cw = _gt_cw_camera_frame(np.array([0, 0, -1.0]), np.array([0, 0, 0]), pl)
        assert gt_cw is True, f"Expected CW (True), got {gt_cw}"

    def test_side_camera_axis_into_screen(self):
        """
        Camera at (2,0,0) looking toward -X (world origin).
        R_y(+90°) maps camera +Z_cam → world +X, so camera looks along world -X.
        Rotation axis = world +X points toward the camera → axis_cam[2] > 0 → CCW.
        """
        # R_y(+90°): camera +Z_cam → world +X, i.e. camera looks along world -X ✓
        q_side = Rotation.from_euler("y", 90, degrees=True).as_quat()  # xyzw
        cam_quat_wxyz = (q_side[3], q_side[0], q_side[1], q_side[2])
        pl = _make_pipeline(
            cam_pos=(2, 0, 0), cam_quat_wxyz=cam_quat_wxyz,
            ee_pos=(0, 0, 0)
        )
        # axis_world = +X; p1_cam - p0_cam = (0, 0, +0.1) → axis_cam[2] > 0 → CCW
        gt_cw = _gt_cw_camera_frame(np.array([1, 0, 0.0]), np.array([0, 0, 0]), pl)
        assert gt_cw is False, f"Side camera +X axis should be CCW, got {gt_cw}"

        # Opposite axis: -X points away from camera → CW
        gt_cw_neg = _gt_cw_camera_frame(np.array([-1, 0, 0.0]), np.array([0, 0, 0]), pl)
        assert gt_cw_neg is True, f"Side camera -X axis should be CW, got {gt_cw_neg}"

    def test_agrees_with_world_z_heuristic_for_topdown(self):
        """For top-down camera, camera-frame method must agree with world-Z heuristic."""
        pl = _make_pipeline(
            cam_pos=(0, 0, 2), cam_quat_wxyz=(1, 0, 0, 0),
            ee_pos=(0.5, 0, 0.3)
        )
        for axis_z in [0.7, -0.7, 0.3, -0.9]:
            axis = np.array([0.2, 0.1, axis_z])
            axis /= np.linalg.norm(axis)
            cam_cw = _gt_cw_camera_frame(axis, np.array([0.5, 0, 0.3]), pl)
            world_z_cw = float(axis[2]) < 0
            assert cam_cw == world_z_cw, (
                f"Top-down: axis[2]={axis[2]:.3f}: camera-frame={cam_cw}, "
                f"world-Z heuristic={world_z_cw}"
            )

    def test_returns_none_on_broken_pipeline(self):
        class _Broken:
            def _world_to_camera(self, p):
                raise RuntimeError("no camera")
        result = _gt_cw_camera_frame(np.array([0, 0, 1.0]), np.array([0, 0, 0]), _Broken())
        assert result is None


# ---------------------------------------------------------------------------
# _rotation_delta_signed_deg — now returns 3-tuple
# ---------------------------------------------------------------------------

class TestRotationDeltaSignedDeg:
    def _quat_z_rot(self, deg: float) -> np.ndarray:
        """quaternion wxyz for rotation deg° around world Z."""
        r = Rotation.from_euler("z", deg, degrees=True).as_quat()  # xyzw
        return np.array([r[3], r[0], r[1], r[2]])

    def test_returns_three_tuple(self):
        q_b = self._quat_z_rot(0)
        q_a = self._quat_z_rot(30)
        result = _rotation_delta_signed_deg(q_b, q_a)
        assert len(result) == 3, f"Expected 3-tuple, got {len(result)}-tuple"

    def test_below_threshold_returns_none_axis(self):
        q_b = self._quat_z_rot(0)
        q_a = self._quat_z_rot(2)   # below 8° threshold
        ang, cw, axis = _rotation_delta_signed_deg(q_b, q_a)
        assert cw is None
        assert axis is None

    def test_axis_world_is_unit_z_for_z_rotation(self):
        q_b = self._quat_z_rot(0)
        q_a = self._quat_z_rot(45)
        ang, cw, axis = _rotation_delta_signed_deg(q_b, q_a)
        assert axis is not None
        assert abs(float(np.linalg.norm(axis)) - 1.0) < 1e-5
        # axis should be close to ±Z
        assert abs(axis[2]) > 0.95, f"Expected axis near Z, got {axis}"

    def test_angle_magnitude_correct(self):
        q_b = self._quat_z_rot(0)
        q_a = self._quat_z_rot(30)
        ang, cw, axis = _rotation_delta_signed_deg(q_b, q_a)
        assert abs(ang - 30.0) < 0.5

    def test_axis_sign_consistent_with_cw_fallback(self):
        """gt_cw_fallback must equal axis[2] < 0."""
        q_b = self._quat_z_rot(0)
        for deg in (20, 45, 90):
            _, cw, axis = _rotation_delta_signed_deg(q_b, self._quat_z_rot(deg))
            if cw is not None and axis is not None:
                assert cw == (float(axis[2]) < 0), (
                    f"deg={deg}: cw={cw} but axis[2]={axis[2]:.4f}"
                )


# ---------------------------------------------------------------------------
# Command-based CW/CCW resolution
# ---------------------------------------------------------------------------

class TestRotationCommandResolution:
    def test_parse_task_ccw(self):
        assert _parse_task_rotation_command("Pick up the pen and rotate counter-clockwise.") is False

    def test_parse_task_cw(self):
        assert _parse_task_rotation_command("Rotate clockwise 45 degrees") is True

    def test_resolve_from_move_phase(self):
        pl = MagicMock()
        pl.question_history = []
        pl.last_wrist_rotation_decision = None
        assert _resolve_gt_cw_from_command(pl, "wrist_CCW_s0") is False
        assert _resolve_gt_cw_from_command(pl, "wrist_CW_s1") is True

    def test_resolve_from_last_wrist_decision(self):
        pl = MagicMock()
        pl.question_history = []
        pl.last_wrist_rotation_decision = "CCW"
        assert _resolve_gt_cw_from_command(pl, "closed_loop_settle_0") is False

    def test_gt_cw_from_delta_uses_world_z_and_axis(self):
        """+45° about world +Z is CCW under world-Z heuristic."""
        ee_pos = np.array([0.5, 0.0, 0.30])
        q_b = np.array([1.0, 0.0, 0.0, 0.0])
        q_xyzw = Rotation.from_euler("z", 45, degrees=True).as_quat()
        q_a = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
        pl = _make_pipeline(
            cam_pos=(0.5, 0.0, 2.0), cam_quat_wxyz=(1, 0, 0, 0),
            ee_pos=ee_pos, ee_quat_wxyz=q_b,
            fx=500, fy=500, cx=320, cy=240,
        )
        gt, src = _gt_cw_on_screen_from_quats(q_b, q_a, ee_pos, pl)
        assert src == "world_z"
        assert gt is False

    def test_scene_00129_synthetic_ccw_wrist(self):
        """task.json grasp pose + CCW(-45°): world-Z GT = CCW."""
        import json
        from pathlib import Path

        from benchmark.pipeline.execution.closed_loop import _rotate_quat_around_approach

        root = Path(__file__).resolve().parents[2]
        task = json.loads((root / "tasks" / "scene_00129" / "task.json").read_text())
        cam = task["camera_info"]
        pos = np.asarray(cam["camera_position"], dtype=np.float64)
        wxyz = np.asarray(cam["camera_heading_wxyz"], dtype=np.float64)
        R = Rotation.from_quat([wxyz[1], wxyz[2], wxyz[3], wxyz[0]]).as_matrix()

        class _PL:
            def _world_to_camera(self, p_world):
                return R.T @ (np.asarray(p_world, dtype=np.float64) - pos)

        pl = _PL()
        grasp = np.asarray(task["reference_trajectory"][0]["grasp_pose"], dtype=np.float64)
        ee, q_b = grasp[:3], grasp[3:7]
        tip = ee + _approach_axis_world(q_b) * 0.1053
        q_a = _rotate_quat_around_approach(q_b, -45.0)

        d = explain_rotation_gt_cw(q_b, q_a, tip, pl)
        assert d["skip_reason"] is None
        assert d["gt_label"] == "CCW"
        assert d["gt_cw"] is False

    def test_wrist_delta_matches_screen_ccw_scene_00129(self):
        """World-Z delta for CCW should match -45° on scene_00129 grasp pose."""
        import json
        from pathlib import Path

        from benchmark.pipeline.execution.closed_loop import _rotate_quat_around_approach

        root = Path(__file__).resolve().parents[2]
        task = json.loads((root / "tasks" / "scene_00129" / "task.json").read_text())
        cam = task["camera_info"]
        pos = np.asarray(cam["camera_position"], dtype=np.float64)
        wxyz = np.asarray(cam["camera_heading_wxyz"], dtype=np.float64)
        R = Rotation.from_quat([wxyz[1], wxyz[2], wxyz[3], wxyz[0]]).as_matrix()

        class _PL:
            def _world_to_camera(self, p_world):
                return R.T @ (np.asarray(p_world, dtype=np.float64) - pos)

        pl = _PL()
        grasp = np.asarray(task["reference_trajectory"][0]["grasp_pose"], dtype=np.float64)
        ee, q_b = grasp[:3], grasp[3:7]
        tip = ee + _approach_axis_world(q_b) * 0.1053

        delta, positive_is_cw = wrist_delta_deg_for_screen_rotation(
            pl, ee, q_b, screen_cw=False, magnitude_deg=45.0,
        )
        assert positive_is_cw is True
        assert delta == -45.0
        q_a = _rotate_quat_around_approach(q_b, delta)
        d = explain_rotation_gt_cw(q_b, q_a, tip, pl)
        assert d["gt_label"] == "CCW"

        delta_cw, _ = wrist_delta_deg_for_screen_rotation(
            pl, ee, q_b, screen_cw=True, magnitude_deg=45.0,
        )
        assert delta_cw == 45.0
        d_cw = explain_rotation_gt_cw(
            q_b, _rotate_quat_around_approach(q_b, delta_cw), tip, pl,
        )
        assert d_cw["gt_label"] == "CW"


# ---------------------------------------------------------------------------
# _build_rotation_arc_pts — arc geometry
# ---------------------------------------------------------------------------

class TestBuildRotationArcPts:
    """Verify arc points lie on expected curve and span correct sweep."""

    def test_2d_fallback_returns_correct_shape(self):
        pts = _build_rotation_arc_pts(320, 240, 60, True, None, None, None)
        assert pts.ndim == 2
        assert pts.shape[1] == 2

    def test_2d_fallback_spans_radius(self):
        pts = _build_rotation_arc_pts(320, 240, 60, True, None, None, None)
        center = np.array([320, 240])
        dists = np.linalg.norm(pts.astype(float) - center, axis=1)
        np.testing.assert_allclose(dists, 60, atol=3)

    def test_2d_cw_starts_on_right_side(self):
        """CW 2-D fallback starts on the right side of the fingertip (not top)."""
        pts = _build_rotation_arc_pts(320, 240, 60, True, None, None, None)
        start = pts[0]
        assert int(start[0]) > 320, "CW arc should start to the right of cx"
        assert int(start[1]) < 240, "CW arc should start above cy in image coords"

    def test_2d_cw_and_ccw_do_not_overlap(self):
        """CW (right) and CCW (left) 60° arcs should stay on opposite sides."""
        cw = _build_rotation_arc_pts(320, 240, 60, True, None, None, None)
        ccw = _build_rotation_arc_pts(320, 240, 60, False, None, None, None)
        assert int(cw[0, 0]) > 320
        assert int(ccw[0, 0]) < 320

    def test_2d_arc_sweep_is_60_degrees(self):
        pts = _build_rotation_arc_pts(320, 240, 60, True, None, None, None)
        center = np.array([320.0, 240.0])
        v0 = pts[0].astype(float) - center
        v1 = pts[-1].astype(float) - center
        v0 /= np.linalg.norm(v0)
        v1 /= np.linalg.norm(v1)
        cos_angle = float(np.clip(np.dot(v0, v1), -1.0, 1.0))
        sweep = float(np.degrees(np.arccos(cos_angle)))
        np.testing.assert_allclose(sweep, _ROTATION_ARC_SWEEP_DEG, atol=3.0)

    def test_3d_projection_with_topdown_camera(self):
        """Top-down camera: 3D arc should project to near-circular points in image."""
        ee_pos = np.array([0.5, 0.0, 0.30])
        ee_quat = np.array([1.0, 0.0, 0.0, 0.0])  # identity: approach axis = +Z
        pl = _make_pipeline(
            cam_pos=(0.5, 0.0, 2.0), cam_quat_wxyz=(1, 0, 0, 0),
            ee_pos=ee_pos, ee_quat_wxyz=ee_quat,
            fx=500, fy=500, cx=320, cy=240
        )
        pts = _build_rotation_arc_pts(320, 240, 60, True, pl, ee_pos, ee_quat)
        assert len(pts) >= 2, "3D arc must return at least 2 points"
        # All points should be in image bounds
        assert np.all(pts[:, 0] >= 0) and np.all(pts[:, 0] < 640)
        assert np.all(pts[:, 1] >= 0) and np.all(pts[:, 1] < 480)

    def test_3d_arc_winding_matches_label(self):
        """cw_pts sweeps clockwise on screen; ccw_pts counter-clockwise."""
        ee_pos = np.array([0.5, 0.0, 0.30])
        ee_quat = np.array([1.0, 0.0, 0.0, 0.0])
        pl = _make_pipeline(
            cam_pos=(0.5, 0.0, 2.0), cam_quat_wxyz=(1, 0, 0, 0),
            ee_pos=ee_pos, ee_quat_wxyz=ee_quat,
            fx=500, fy=500, cx=320, cy=240,
        )
        center = np.array([320.0, 240.0])

        def _wind(pts):
            s = 0.0
            for i in range(len(pts) - 1):
                v0 = pts[i].astype(float) - center
                v1 = pts[i + 1].astype(float) - center
                s += v0[0] * v1[1] - v0[1] * v0[0]
            return s

        cw_pts = _build_rotation_arc_pts(320, 240, 60, True, pl, ee_pos, ee_quat)
        ccw_pts = _build_rotation_arc_pts(320, 240, 60, False, pl, ee_pos, ee_quat)
        assert _wind(cw_pts) > 0
        assert _wind(ccw_pts) < 0

    def test_3d_cw_and_ccw_arcs_are_different(self):
        """CW and CCW arcs must differ (opposite sweep directions)."""
        ee_pos = np.array([0.5, 0.0, 0.30])
        ee_quat = np.array([1.0, 0.0, 0.0, 0.0])
        pl = _make_pipeline(
            cam_pos=(0.5, 0.0, 2.0), cam_quat_wxyz=(1, 0, 0, 0),
            ee_pos=ee_pos, ee_quat_wxyz=ee_quat,
            fx=500, fy=500, cx=320, cy=240
        )
        cw_pts  = _build_rotation_arc_pts(320, 240, 60, True,  pl, ee_pos, ee_quat)
        ccw_pts = _build_rotation_arc_pts(320, 240, 60, False, pl, ee_pos, ee_quat)
        # CW arc endpoint x should be ≠ CCW endpoint x
        assert not np.allclose(cw_pts[-1], ccw_pts[-1], atol=5), (
            "CW and CCW arcs should end at different positions"
        )


# ---------------------------------------------------------------------------
# _draw_rotation_mcq — visual output tests
# ---------------------------------------------------------------------------

FAKE_IMG = np.full((480, 640, 3), 80, dtype=np.uint8)


class TestDrawRotationMcq:
    def test_returns_rgb_and_gt_color(self):
        img, color = _draw_rotation_mcq(FAKE_IMG, np.array([320.0, 240.0]), True)
        assert img.shape == FAKE_IMG.shape
        assert img.dtype == np.uint8
        assert color in Q4_ARROW_COLOR_NAMES

    def test_modifies_image(self):
        img, _ = _draw_rotation_mcq(FAKE_IMG, np.array([320.0, 240.0]), True)
        assert not np.array_equal(img, FAKE_IMG)

    def test_all_four_colors_possible(self):
        colors = set()
        for seed in range(40):
            random.seed(seed)
            _, color = _draw_rotation_mcq(FAKE_IMG, np.array([320.0, 240.0]), True)
            if color:
                colors.add(color)
        assert colors == set(Q4_ARROW_COLOR_NAMES)

    def test_center_dot_is_white(self):
        img, _ = _draw_rotation_mcq(FAKE_IMG, np.array([320.0, 240.0]), True)
        region = img[232:249, 312:329]
        bright = (region[:, :, 0] > 200) & (region[:, :, 1] > 200) & (region[:, :, 2] > 200)
        assert bright.any(), "Expected white center dot"

    def test_pure_rotation_with_3d_pipeline(self):
        """Pure rotation mode with a real mock pipeline (no translation)."""
        ee_pos = np.array([0.5, 0.0, 0.30])
        ee_quat = np.array([1.0, 0.0, 0.0, 0.0])
        pl = _make_pipeline(
            cam_pos=(0.5, 0.0, 2.0), cam_quat_wxyz=(1, 0, 0, 0),
            ee_pos=ee_pos, ee_quat_wxyz=ee_quat,
            fx=500, fy=500, cx=320, cy=240
        )
        img, color = _draw_rotation_mcq(
            FAKE_IMG, np.array([320.0, 240.0]), True,
            pipeline=pl, ee_pos_world=ee_pos, ee_quat_wxyz=ee_quat,
        )
        assert color in Q4_ARROW_COLOR_NAMES
        assert img.shape == FAKE_IMG.shape


# ---------------------------------------------------------------------------
# translation vs rotation MCQ selection
# ---------------------------------------------------------------------------

class TestRotationMcqAllowed:
    class _TaskPipeline:
        def __init__(self, task_desc: str):
            self.forward_dynamics_task_description = task_desc
            self.question_history = []

    def test_grid_move_placement_task_forbidden(self):
        pl = self._TaskPipeline("Pick up the power adapter and place it to the left.")
        assert not _rotation_mcq_allowed(
            pl, "backfill_closed_loop_move_0_to_closed_loop_move_1"
        )

    def test_wrist_phase_allowed_without_rotate_in_task(self):
        pl = self._TaskPipeline("Pick up the power adapter and place it to the left.")
        assert _rotation_mcq_allowed(pl, "backfill_grasping_to_wrist_CCW_s0")

    def test_rotate_in_task_allowed(self):
        pl = self._TaskPipeline("Pick up the pen and rotate counter-clockwise.")
        assert _rotation_mcq_allowed(pl, "closed_loop_settle_1")


# ---------------------------------------------------------------------------
# Visual output — save annotated images to /tmp for human inspection
# ---------------------------------------------------------------------------

def test_save_visual_outputs(tmp_path):
    """
    Save CW and CCW rotation MCQ images to /tmp/rotation_mcq_*.png so that
    a human can visually verify arcs and arrow directions.
    """
    out_dir = Path("/tmp/rotation_mcq_visual")
    out_dir.mkdir(exist_ok=True)

    # Simulate a realistic scene: camera slightly above and angled
    ee_pos = np.array([0.5, 0.0, 0.30])
    ee_quat = np.array([1.0, 0.0, 0.0, 0.0])  # gripper facing down

    # Top-down camera
    pl_topdown = _make_pipeline(
        cam_pos=(0.5, 0.0, 2.0), cam_quat_wxyz=(1, 0, 0, 0),
        ee_pos=ee_pos, ee_quat_wxyz=ee_quat,
        fx=500, fy=500, cx=320, cy=240
    )

    # Angled camera (45° tilt around X)
    q_tilt = Rotation.from_euler("x", -45, degrees=True).as_quat()
    pl_angled = _make_pipeline(
        cam_pos=(0.5, -1.0, 1.5),
        cam_quat_wxyz=(q_tilt[3], q_tilt[0], q_tilt[1], q_tilt[2]),
        ee_pos=ee_pos, ee_quat_wxyz=ee_quat,
        fx=500, fy=500, cx=320, cy=240
    )

    base_img = np.full((480, 640, 3), 60, dtype=np.uint8)
    # Draw a light grey table surface hint
    cv2.rectangle(base_img, (0, 300), (640, 480), (100, 100, 100), -1)

    for tag, pl, gt_cw in [
        ("topdown_CW",  pl_topdown, True),
        ("topdown_CCW", pl_topdown, False),
        ("angled_CW",   pl_angled,  True),
        ("angled_CCW",  pl_angled,  False),
    ]:
        random.seed(42)
        img, color = _draw_rotation_mcq(
            base_img.copy(), np.array([320.0, 240.0]), gt_cw,
            pipeline=pl, ee_pos_world=ee_pos, ee_quat_wxyz=ee_quat,
        )
        # Add label text
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.putText(bgr, f"{tag}  GT={color}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        out_path = out_dir / f"rotation_mcq_{tag}.png"
        cv2.imwrite(str(out_path), bgr)
        print(f"  Saved: {out_path}  GT-color={color}")

    print(f"\nAll visual outputs saved to: {out_dir}")
    print("Check that:")
    print("  - Arcs are VISIBLE (thick colored curves)")
    print("  - CW arc goes clockwise, CCW arc goes counter-clockwise on screen")
    print("  - CW and CCW options are NOT swapped")
