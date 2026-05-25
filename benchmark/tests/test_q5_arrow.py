"""
Unit tests for Q5 arrow drawing:
  - _get_finger_endpoints_world
  - _draw_motion_arrow_on_rgb (fingertip pad anchor, same as Q4)
No Isaac Sim / GPU required.
"""
import sys
import types
from pathlib import Path
import numpy as np
import cv2
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

# ---------------------------------------------------------------------------
# Stub isaaclab so question.py can be imported without the real package.
# ---------------------------------------------------------------------------
def _stub_combine_frame_transforms(p1, q1, p2, q2):
    return p1 + p2, q1

def _stub_subtract_frame_transforms(p1, q1, p2, q2):
    return p2 - p1, q1

_islab = types.ModuleType("isaaclab")
_islab_utils = types.ModuleType("isaaclab.utils")
_islab_math = types.ModuleType("isaaclab.utils.math")
_islab_math.combine_frame_transforms = _stub_combine_frame_transforms
_islab_math.subtract_frame_transforms = _stub_subtract_frame_transforms
_islab_utils.math = _islab_math
_islab.utils = _islab_utils
sys.modules.setdefault("isaaclab", _islab)
sys.modules.setdefault("isaaclab.utils", _islab_utils)
sys.modules.setdefault("isaaclab.utils.math", _islab_math)

from benchmark.pipeline.questions.forward_dynamics.question import (
    _get_finger_endpoints_world,
    _draw_motion_arrow_on_rgb,
    _normalize_arrow_dpx,
    _fd_arrow_min_len_px,
    _fd_arrow_target_len_px,
    DIR_NAMES,
)


# ---------------------------------------------------------------------------
# Mock pipeline helpers
# ---------------------------------------------------------------------------

class _FakeTensorSlice:
    """Wraps a numpy array to expose .detach().cpu().numpy()."""
    def __init__(self, arr: np.ndarray):
        self._arr = arr.copy()
    def __getitem__(self, key):
        return _FakeTensorSlice(self._arr[key])
    def detach(self):
        return self
    def cpu(self):
        return self
    def numpy(self):
        return self._arr.copy()
    def item(self):
        return self._arr.item()


class _FakeBodyStateW:
    """Mimics robot.data.body_state_w indexing [env, body, 13]."""
    def __init__(self, positions: dict, n_bodies: int):
        # positions: {body_idx: (x,y,z)}
        arr = np.zeros((1, n_bodies, 13), dtype=np.float32)
        for idx, pos in positions.items():
            arr[0, idx, :3] = pos
            arr[0, idx, 3] = 1.0  # identity quat w
        self._arr = arr

    def __getitem__(self, key):
        # key = (0, body_idx, slice(0,3))
        result = self._arr[key]
        return _FakeTensorSlice(result)


class _FakeRobotData:
    def __init__(self, body_state_w, root_state_w):
        self.body_state_w = body_state_w
        self.root_state_w = root_state_w


class _FakeRootStateW:
    """Mimics robot.data.root_state_w[0, 3:7] for base_xy_to_world."""
    def __init__(self, quat_wxyz=(1.0, 0.0, 0.0, 0.0)):
        arr = np.zeros((1, 13), dtype=np.float32)
        arr[0, 3:7] = [quat_wxyz[0], quat_wxyz[1], quat_wxyz[2], quat_wxyz[3]]
        self._arr = arr

    def __getitem__(self, key):
        return _FakeTensorSlice(self._arr[key])

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr.copy()


class _FakeIntrinsics:
    """Mimics camera.data.intrinsic_matrices[0]."""
    def __init__(self, fx, fy, cx, cy):
        mat = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
        self._mat = mat[np.newaxis]  # [1, 3, 3]

    def __getitem__(self, key):
        class _Item:
            def __init__(self, v):
                self._v = v
            def item(self):
                return float(self._v)
        return _Item(self._mat[key])


class _FakeCameraData:
    def __init__(self, cam_pos, cam_quat_wxyz, fx, fy, cx, cy):
        self._pos = np.array(cam_pos, dtype=np.float32)[np.newaxis]
        self._quat = np.array(cam_quat_wxyz, dtype=np.float32)[np.newaxis]
        self.intrinsic_matrices = _FakeIntrinsics(fx, fy, cx, cy)

    @property
    def pos_w(self):
        class _Wrap:
            def __init__(self, arr):
                self._arr = arr
            def __getitem__(self, key):
                return _FakeTensorSlice(self._arr[key])
            def cpu(self):
                return self
            def numpy(self):
                return self._arr.copy()
        return _Wrap(self._pos)

    @property
    def quat_w_opengl(self):
        class _Wrap:
            def __init__(self, arr):
                self._arr = arr
            def __getitem__(self, key):
                return _FakeTensorSlice(self._arr[key])
            def cpu(self):
                return self
            def numpy(self):
                return self._arr.copy()
        return _Wrap(self._quat)


class _FakeCamera:
    def __init__(self, cam_pos, cam_quat_wxyz, fx, fy, cx, cy):
        self.data = _FakeCameraData(cam_pos, cam_quat_wxyz, fx, fy, cx, cy)


def _make_pipeline(
    *,
    cam_pos=(0.0, 0.0, 2.0),
    cam_quat_wxyz=(1.0, 0.0, 0.0, 0.0),  # identity = camera looks along world -Z? see below
    fx=500.0, fy=500.0, cx=240.0, cy=240.0,
    robot_base_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
    left_finger_pos=(0.5, 0.04, 0.30 + 0.0584),
    right_finger_pos=(0.5, -0.04, 0.30 + 0.0584),
    ee_pos=(0.5, 0.0, 0.30),
):
    from scipy.spatial.transform import Rotation

    # Body layout: 0=panda_hand, 1=panda_leftfinger, 2=panda_rightfinger
    n_bodies = 3
    body_positions = {
        0: ee_pos,
        1: left_finger_pos,
        2: right_finger_pos,
    }
    body_state_w = _FakeBodyStateW(body_positions, n_bodies)
    root_state_w = _FakeRootStateW(robot_base_quat_wxyz)
    robot_data = _FakeRobotData(body_state_w, root_state_w)

    cam_quat = np.array(cam_quat_wxyz, dtype=np.float64)
    cam_pos_arr = np.array(cam_pos, dtype=np.float64)

    class _FakeRobot:
        data = robot_data
        body_names = ["panda_hand", "panda_leftfinger", "panda_rightfinger"]

    class _FakePipeline:
        robot = _FakeRobot()
        camera = _FakeCamera(cam_pos, cam_quat_wxyz, fx, fy, cx, cy)

        def get_ee_pose(self):
            return np.array(ee_pos, dtype=np.float64), np.array([1,0,0,0], dtype=np.float64)

        def _world_to_camera(self, p_world):
            R = Rotation.from_quat([cam_quat[1], cam_quat[2], cam_quat[3], cam_quat[0]]).as_matrix()
            return R.T @ (np.asarray(p_world, dtype=np.float64) - cam_pos_arr)

    return _FakePipeline()


# ---------------------------------------------------------------------------
# Tests for _get_finger_endpoints_world
# ---------------------------------------------------------------------------

def test_finger_endpoints_returns_both():
    pl = _make_pipeline()
    lp, rp = _get_finger_endpoints_world(pl)
    assert lp is not None and rp is not None
    np.testing.assert_allclose(lp, [0.5, 0.04, 0.30 + 0.0584], atol=1e-5)
    np.testing.assert_allclose(rp, [0.5, -0.04, 0.30 + 0.0584], atol=1e-5)


def test_finger_midpoint_correct():
    pl = _make_pipeline(left_finger_pos=(0.4, 0.05, 0.2), right_finger_pos=(0.6, -0.05, 0.3))
    lp, rp = _get_finger_endpoints_world(pl)
    mid = (lp + rp) / 2.0
    np.testing.assert_allclose(mid, [0.5, 0.0, 0.25], atol=1e-5)


def test_finger_endpoints_missing_body():
    """Falls back gracefully when body names don't contain 'finger'."""
    class _NoFingerRobot:
        class _Data:
            class _BSW:
                def __getitem__(self, k):
                    return _FakeTensorSlice(np.zeros(3))
            body_state_w = _BSW()
            root_state_w = _FakeRootStateW()
        data = _Data()
        body_names = ["panda_hand", "link1", "link2"]

    class _PL:
        robot = _NoFingerRobot()

    lp, rp = _get_finger_endpoints_world(_PL())
    assert lp is None and rp is None


# ---------------------------------------------------------------------------
# Tests for _draw_motion_arrow_on_rgb
# ---------------------------------------------------------------------------

IMG_H, IMG_W = 480, 480


def _blank_rgb(h=IMG_H, w=IMG_W):
    return np.full((h, w, 3), 60, dtype=np.uint8)


def test_draw_arrow_returns_correct_shape():
    pl = _make_pipeline()
    img = _blank_rgb()
    out = _draw_motion_arrow_on_rgb(pl, img, "forward")
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_draw_arrow_modifies_image():
    """Output must differ from input (arrow pixels painted)."""
    pl = _make_pipeline()
    img = _blank_rgb()
    out = _draw_motion_arrow_on_rgb(pl, img, "left")
    assert not np.array_equal(out, img), "Arrow drawing produced no change"


def test_draw_arrow_all_directions():
    pl = _make_pipeline()
    img = _blank_rgb()
    for d in DIR_NAMES:
        out = _draw_motion_arrow_on_rgb(pl, img, d)
        assert out.shape == img.shape
        assert not np.array_equal(out, img), f"No change for direction {d}"


def test_draw_arrow_yellow_anchor_pixels():
    """Arrow anchor + shaft must produce yellow pixels."""
    pl = _make_pipeline()
    img = _blank_rgb()
    out = _draw_motion_arrow_on_rgb(pl, img, "forward")
    yellow_mask = (out[:, :, 0] > 200) & (out[:, :, 1] > 200) & (out[:, :, 2] < 50)
    assert yellow_mask.sum() > 0, "No yellow arrow pixels found"


def test_normalize_arrow_dpx_enforces_minimum():
    target = _fd_arrow_target_len_px(480, 640)
    min_len = _fd_arrow_min_len_px(480, 640, target)
    dpx = _normalize_arrow_dpx(np.array([2.0, 3.0]), target_len=target, min_len=min_len)
    assert float(np.linalg.norm(dpx)) >= min_len - 1e-6


def test_draw_arrow_lengthens_short_goal_px():
    pl = _make_pipeline()
    img = _blank_rgb(480, 640)
    anchor = np.array([320.0, 240.0])
    goal = anchor + np.array([4.0, 3.0])
    out_short = _draw_motion_arrow_on_rgb(
        pl,
        img,
        "forward",
        anchor_px=anchor,
        tip_world=np.array([0.0, 0.0, 0.5]),
        goal_px=goal,
    )
    out_long = _draw_motion_arrow_on_rgb(
        pl,
        img,
        "forward",
        anchor_px=anchor,
        tip_world=np.array([0.0, 0.0, 0.5]),
        goal_px=anchor + np.array([120.0, 0.0]),
    )
    yellow = lambda arr: (arr[:, :, 0] > 200) & (arr[:, :, 1] > 200) & (arr[:, :, 2] < 50)
    assert yellow(out_short).sum() >= yellow(out_long).sum() * 0.25


def test_draw_arrow_fallback_no_fingers():
    """Falls back to EE position without crashing when fingers missing."""
    class _NoFingerRobot:
        class _Data:
            class _BSW:
                def __getitem__(self, k):
                    return _FakeTensorSlice(np.zeros(3))
            body_state_w = _BSW()
            root_state_w = _FakeRootStateW()
        data = _Data()
        body_names = ["panda_hand", "link1", "link2"]

    from scipy.spatial.transform import Rotation
    cam_pos = np.array([0.0, 0.0, 2.0])
    cam_quat = np.array([1.0, 0.0, 0.0, 0.0])

    class _PL:
        robot = _NoFingerRobot()
        camera = _FakeCamera([0,0,2], [1,0,0,0], 500, 500, 240, 240)
        def get_ee_pose(self):
            return np.array([0.5, 0.0, 0.30]), np.array([1,0,0,0])
        def _world_to_camera(self, p):
            R = Rotation.from_quat([0,0,0,1]).as_matrix()
            return R.T @ (np.asarray(p) - cam_pos)

    img = _blank_rgb()
    out = _draw_motion_arrow_on_rgb(_PL(), img, "forward")
    assert out.shape == img.shape
    # Still modifies image (fallback arrow drawn)
    assert not np.array_equal(out, img)


# ---------------------------------------------------------------------------
# Tests for forward_dynamics debug overlay
# ---------------------------------------------------------------------------

def test_env_transfer_projection():
    """Gripper center on env1 clone must project to same ref pixel as env-local motion."""
    from benchmark.pipeline.questions.forward_dynamics.question import (
        _fingertip_pixel_env,
        _point_pixel_on_ref,
        _project_to_pixel_env,
        _transfer_world_point_between_envs,
    )

    origins = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)

    class _Origins:
        def detach(self):
            return self
        def cpu(self):
            return self
        def numpy(self):
            return origins

    class _FakeIntrinsics:
        def __init__(self, arr):
            self._arr = arr
        def __getitem__(self, key):
            return _FakeTensorSlice(self._arr[key])

    class _CamData:
        pos_w = _FakeTensorSlice(np.array([[0.0, 0.0, 1.5], [2.0, 0.0, 1.5]]))
        quat_w_opengl = _FakeTensorSlice(np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]))
        intrinsic_matrices = _FakeIntrinsics(np.array([[[500, 0, 276], [0, 500, 176], [0, 0, 1]],
                                                       [[500, 0, 276], [0, 500, 176], [0, 0, 1]]]))

    class _PL:
        camera = type("C", (), {"data": _CamData()})()
        manip = type("M", (), {"scene": type("S", (), {"env_origins": _Origins()})()})()

    hold = np.array([0.10, 0.0, 0.30])
    moved = np.array([2.25, 0.0, 0.30])  # env1: local +0.15m in +X
    on_ref = _transfer_world_point_between_envs(_PL(), moved, src_env_id=1, dst_env_id=0)
    assert np.allclose(on_ref, np.array([0.25, 0.0, 0.3]))
    hold_px = _project_to_pixel_env(_PL(), hold, 0)
    goal_px = _project_to_pixel_env(_PL(), on_ref, 0)
    via_helper = _point_pixel_on_ref(_PL(), moved, src_env_id=1, ref_env_id=0)
    assert hold_px is not None and goal_px is not None and via_helper is not None
    assert np.allclose(via_helper, goal_px)
    assert goal_px[0] > hold_px[0], "forward motion should move gripper right in image"


def test_fd_debug_panel_shape_and_overlay(tmp_path):
    from benchmark.pipeline.questions.forward_dynamics.debug import (
        build_forward_dynamics_debug_panel,
        save_forward_dynamics_debug,
    )

    ref = _blank_rgb()
    query = ref.copy()
    cv2.line(query, (100, 100), (200, 150), (255, 255, 0), 4)
    gt = ref.copy()
    gt[:, :, 0] = np.clip(gt[:, :, 0].astype(np.int32) + 40, 0, 255).astype(np.uint8)

    out = build_forward_dynamics_debug_panel(
        ref, query, gt, correct_label="red", correct_motion="left",
    )
    thumb_w = max(ref.shape[1], 480)
    thumb_h = max(int(round(thumb_w * ref.shape[0] / float(ref.shape[1]))), 1)
    assert out.shape == (thumb_h, thumb_w * 3, 3)
    assert not np.array_equal(out[:, :thumb_w], out[:, 2 * thumb_w : 3 * thumb_w]), "overlay should differ from ref-only"

    class _PL:
        output_dir = tmp_path
        forward_dynamics_debug = True

    save_forward_dynamics_debug(
        _PL(), seq=0, ref_rgb=ref, query_rgb=query, gt_panel_rgb=gt,
        correct_label="red", correct_motion="left", pred="red", ok=True,
    )
    assert list(tmp_path.glob("forward_dynamics_debug_0000.png"))


def test_save_visual_comparison(tmp_path):
    """Render all 4 directions and save a side-by-side grid image."""
    pl = _make_pipeline()
    panels = []
    for d in DIR_NAMES:
        base = _blank_rgb()
        out = _draw_motion_arrow_on_rgb(pl, base, d)
        label_img = out.copy()
        cv2.putText(
            label_img, d, (8, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2,
        )
        panels.append(label_img)
    row = np.hstack(panels)
    out_path = tmp_path / "q5_arrow_directions.png"
    cv2.imwrite(str(out_path), cv2.cvtColor(row, cv2.COLOR_RGB2BGR))
    print(f"\n  [visual] saved → {out_path}")
    assert out_path.exists()
