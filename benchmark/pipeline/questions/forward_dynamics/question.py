"""
Forward dynamics question: four counterfactual EE motions from a single grasped scene state.

We snapshot state with :meth:`InteractiveScene.get_state` and restore via
:meth:`InteractiveScene.reset_to` (same path Isaac Lab uses for full roll-back: every
articulation + rigid object, plus **joint position/velocity targets**). That avoids the
previous bug where only partial writes left PhysX and PD targets inconsistent, which could
eject the grasped object so the bottom panels showed an empty table / shadow only.

Call ``run_forward_dynamics_question`` on the **current** sim state while the gripper has
live physics contact with the object. The snapshot should reflect a genuinely grasped object
when ``open_gripper_after_move`` is True.

After each small IK move, we **re-apply the manipulated object root pose** so it keeps the
same rigid transform relative to the EE as at snapshot time (the object is not PhysX-welded
to the hand, so otherwise it can slide or sit on the table while the arm moves—making the
four panels look "not picked up"). This is a **visual / counterfactual** coupling for VQA,
not a claim about unconstrained forward dynamics.

Then we apply a short horizontal end-effector offset in **robot base** frame for
each of {forward +X, backward −X, left +Y, right −Y}. **Default:** open the gripper and run a
short physics settle (pick up → nudge → release).

**Distractor panels (the three motions that are not the arrow direction):** after that
direction's own nudge+release sim, we **replace the whole scene state** (articulations except
the robot, rigid objects, deformables) with the **post-release state from the main
(arrow-matched) roll-out**, while **keeping the robot** at the distractor's EE pose. So the
object/table match the main panel's outcome; only the arm differs.

Then we render the camera and ask the VLM with **separate images**:

- Image 1: original frame with a **yellow arrow** (queried motion direction)
- Images 2–5: four candidate outcomes labeled **A–D** (shuffled mapping to the four moves)
- **Question:** which letter matches the view after moving in the arrow direction?

Ground truth is the panel whose motion matches the arrow, not PDDL.

**Four-env batched mode (``scene.num_envs == 4``):** envs **0–3** each run one axis-aligned nudge
in one batched ``move_to_ik_overlay`` so ``step()`` is shared.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import cv2
import numpy as np
import torch
from isaaclab.utils.math import combine_frame_transforms, subtract_frame_transforms
from scipy.spatial.transform import Rotation

from benchmark.pipeline.questions.forward_dynamics.validate import print_q9_validation_report, validate_q9_composite_vs_run_refs
from benchmark.pipeline.questions.forward_dynamics.utils import rgb_is_informative as _rgb_is_informative  # noqa: F401 (re-exported as local alias)

DIR_NAMES: List[str] = ["forward", "backward", "left", "right"]
# Horizontal unit directions in **robot base** frame (+Z is up; motion is in XY).
DIR_BASE_VEC: Dict[str, np.ndarray] = {
    "forward": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "backward": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
    "left": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "right": np.array([0.0, -1.0, 0.0], dtype=np.float64),
}

import math as _math
# 4-direction 45°-offset diagonal set (used by 5-env round-2 retry).
_S2H = 0.5 * _math.sqrt(2)
DIR_NAMES_DIAG: List[str] = ["dir_45", "dir_135", "dir_225", "dir_315"]
DIR_BASE_VEC_DIAG: Dict[str, np.ndarray] = {
    "dir_45":  np.array([ _S2H,  _S2H, 0.0], dtype=np.float64),
    "dir_135": np.array([-_S2H,  _S2H, 0.0], dtype=np.float64),
    "dir_225": np.array([-_S2H, -_S2H, 0.0], dtype=np.float64),
    "dir_315": np.array([ _S2H, -_S2H, 0.0], dtype=np.float64),
}

# Q5 motion arrow styling (image-space; scales with frame size).
_FD_ARROW_LEN_FRAC = 0.14
_FD_ARROW_MIN_LEN_FRAC = 0.08
_FD_ARROW_THICKNESS = 6
_FD_ARROW_TIP_LENGTH = 0.34


def _fd_arrow_target_len_px(h: int, w: int, arrow_len_px: Optional[int] = None) -> float:
    """Nominal arrow length in pixels (long enough to read on typical camera frames)."""
    if arrow_len_px is not None and int(arrow_len_px) > 0:
        return float(arrow_len_px)
    return max(110.0, float(min(h, w)) * _FD_ARROW_LEN_FRAC)


def _fd_arrow_min_len_px(h: int, w: int, target_len: float) -> float:
    return max(56.0, float(min(h, w)) * _FD_ARROW_MIN_LEN_FRAC, target_len * 0.55)


def _normalize_arrow_dpx(
    dpx: np.ndarray,
    *,
    target_len: float,
    min_len: float,
) -> np.ndarray:
    norm = float(np.linalg.norm(dpx))
    if norm < 1e-3:
        return np.array([0.0, min_len], dtype=np.float64)
    if norm < min_len:
        return dpx / norm * min_len
    return dpx


def _draw_fd_highlight_arrow(
    bgr: np.ndarray,
    ox: int,
    oy: int,
    ex: int,
    ey: int,
) -> None:
    """Yellow arrow with dark halo so it stays visible on bright table/object textures."""
    thick = _FD_ARROW_THICKNESS
    tip = _FD_ARROW_TIP_LENGTH
    cv2.arrowedLine(
        bgr, (ox, oy), (ex, ey), (0, 0, 0), thick + 4,
        tipLength=tip, line_type=cv2.LINE_AA,
    )
    cv2.arrowedLine(
        bgr, (ox, oy), (ex, ey), (0, 255, 255), thick,
        tipLength=tip, line_type=cv2.LINE_AA,
    )
    cv2.circle(bgr, (ox, oy), 9, (0, 0, 0), -1, lineType=cv2.LINE_AA)
    cv2.circle(bgr, (ox, oy), 7, (0, 255, 255), -1, lineType=cv2.LINE_AA)


def _letterbox_resize_rgb(
    rgb: np.ndarray,
    out_w: int,
    out_h: int,
    *,
    fill: Tuple[int, int, int] = (28, 28, 32),
) -> np.ndarray:
    """Fit ``rgb`` inside ``out_w``x``out_h`` preserving aspect ratio (no stretch)."""
    from benchmark.pipeline.questions.forward_dynamics.utils import letterbox_resize_rgb  # noqa: PLC0415

    return letterbox_resize_rgb(rgb, out_w, out_h, fill=fill)


def _composite_top_height(rgb: np.ndarray, bottom_w: int, *, min_h: int = 160) -> int:
    from benchmark.pipeline.questions.forward_dynamics.utils import composite_top_height  # noqa: PLC0415

    return composite_top_height(rgb, bottom_w, min_h=min_h)


def _get_fingertip_world_env(pipeline: Any, env_id: int) -> Optional[np.ndarray]:
    """World-frame gripper tip for ``env_id`` (same logic as Q4, per-env bodies)."""
    from benchmark.pipeline.questions.action_recognition import (  # noqa: PLC0415
        FRANKA_FINGER_LINK_TIP_EXTENT_M,
        _approach_axis_world,
        _gripper_tip_from_ee,
    )

    try:
        body_ids = pipeline.manip.robot_entity_cfg.body_ids
        bi = int(body_ids[0])
        es = pipeline.robot.data.body_state_w[int(env_id), bi, 0:7].detach().cpu().numpy()
        ee_pos = es[:3].astype(np.float64)
        ee_quat = es[3:7].astype(np.float64)
        names = [str(n) for n in pipeline.robot.body_names]
        bsw = pipeline.robot.data.body_state_w
        li = next((i for i, n in enumerate(names) if "leftfinger" in n.lower()), None)
        ri = next((i for i, n in enumerate(names) if "rightfinger" in n.lower()), None)
        if li is not None and ri is not None:
            lp = bsw[int(env_id), li, :3].detach().cpu().numpy().astype(np.float64)
            rp = bsw[int(env_id), ri, :3].detach().cpu().numpy().astype(np.float64)
            mid = (lp + rp) * 0.5
            return mid + _approach_axis_world(ee_quat) * FRANKA_FINGER_LINK_TIP_EXTENT_M
        return _gripper_tip_from_ee(ee_pos, ee_quat)
    except Exception:
        return None


def _world_to_camera_env(pipeline: Any, point_world: np.ndarray, env_id: int = 0) -> np.ndarray:
    """World → camera frame using per-env camera extrinsics (not always env 0)."""
    from scipy.spatial.transform import Rotation  # noqa: PLC0415

    e = int(env_id)
    camera_pos = pipeline.camera.data.pos_w[e].detach().cpu().numpy()
    if hasattr(pipeline.camera.data, "quat_w_opengl"):
        camera_quat = pipeline.camera.data.quat_w_opengl[e].detach().cpu().numpy()
    else:
        camera_quat = pipeline.camera.data.quat_w_world[e].detach().cpu().numpy()
    R = Rotation.from_quat([camera_quat[1], camera_quat[2], camera_quat[3], camera_quat[0]]).as_matrix()
    return R.T @ (np.asarray(point_world, dtype=np.float64).reshape(3) - camera_pos)


def _project_to_pixel_env(pipeline: Any, point_world: np.ndarray, env_id: int = 0) -> Optional[np.ndarray]:
    """Project a world point through the camera for ``env_id``."""
    try:
        pc = _world_to_camera_env(pipeline, point_world, env_id)
        if pc[2] >= -1e-3:
            return None
        e = int(env_id)
        fx = pipeline.camera.data.intrinsic_matrices[e, 0, 0].item()
        fy = pipeline.camera.data.intrinsic_matrices[e, 1, 1].item()
        cx = pipeline.camera.data.intrinsic_matrices[e, 0, 2].item()
        cy = pipeline.camera.data.intrinsic_matrices[e, 1, 2].item()
        u = fx * (pc[0] / -pc[2]) + cx
        v = cy - fy * (pc[1] / -pc[2])
        return np.array([u, v], dtype=np.float64)
    except Exception:
        return None


def _transfer_world_point_between_envs(
    pipeline: Any,
    world_pos: np.ndarray,
    src_env_id: int,
    dst_env_id: int = 0,
) -> np.ndarray:
    """Map a world point on ``src_env`` clone to the equivalent point on ``dst_env``."""
    origins = pipeline.manip.scene.env_origins.detach().cpu().numpy()
    local = np.asarray(world_pos, dtype=np.float64).reshape(3) - origins[int(src_env_id)]
    return origins[int(dst_env_id)] + local


def _point_pixel_on_ref(
    pipeline: Any,
    world_pos: np.ndarray,
    src_env_id: int,
    *,
    ref_env_id: int = 0,
) -> Optional[np.ndarray]:
    """Project a world point onto the ref camera, mapping clone env → ref env."""
    on_ref = _transfer_world_point_between_envs(pipeline, world_pos, src_env_id, ref_env_id)
    px = _project_to_pixel_env(pipeline, on_ref, ref_env_id)
    return np.asarray(px, dtype=np.float64).reshape(2) if px is not None else None


def _fingertip_pixel_env(pipeline: Any, env_id: int = 0, *, ref_env_id: int = 0) -> Optional[np.ndarray]:
    """GraspGen TCP pixel on ref camera (finger midpoint + link tip extent)."""
    tip = _get_fingertip_world_env(pipeline, env_id)
    if tip is None:
        return None
    return _point_pixel_on_ref(pipeline, tip, env_id, ref_env_id=ref_env_id)


def _capture_motion_goal_px_map(
    pipeline: Any,
    dir_names: List[str],
    *,
    motion_env_ids: Optional[Dict[str, int]] = None,
    ref_env_id: int = 0,
) -> Dict[str, np.ndarray]:
    """Map direction → ref-camera pixel of post-rollout gripper TCP."""
    out: Dict[str, np.ndarray] = {}
    for dn in dir_names:
        src_env = int((motion_env_ids or {}).get(dn, ref_env_id))
        tip = _get_fingertip_world_env(pipeline, src_env)
        if tip is None:
            continue
        px = _point_pixel_on_ref(pipeline, tip, src_env, ref_env_id=ref_env_id)
        if px is not None:
            out[dn] = px
    return out


def _apply_scene_state_row_to_env(
    scene: Any,
    state: Dict[str, Any],
    *,
    src_row: int,
    dst_row: int = 0,
) -> None:
    """Copy physics state from ``src_row`` into simulation row ``dst_row``.

    Used so camera env 0 can RTX-render another clone's outcome: Isaac Sim often mis-binds
    multi-env render products; reading camera.data[0] after pushing env k's poses onto row 0
    matches the reliable single-camera path.
    """
    device = scene.env_origins.device
    dst_ids = torch.tensor([int(dst_row)], device=device, dtype=torch.long)
    si = int(src_row)
    for _name, articulation in scene.articulations.items():
        ast = state["articulation"][_name]
        articulation.write_root_pose_to_sim(ast["root_pose"][si : si + 1].clone(), env_ids=dst_ids)
        articulation.write_root_velocity_to_sim(ast["root_velocity"][si : si + 1].clone(), env_ids=dst_ids)
        jp = ast["joint_position"][si : si + 1].clone()
        jv = ast["joint_velocity"][si : si + 1].clone()
        articulation.write_joint_state_to_sim(jp, jv, env_ids=dst_ids)
        articulation.set_joint_position_target(jp, env_ids=dst_ids)
        articulation.set_joint_velocity_target(jv, env_ids=dst_ids)
    for _name, dof in scene.deformable_objects.items():
        ast = state["deformable_object"][_name]
        dof.write_nodal_pos_to_sim(ast["nodal_position"][si : si + 1].clone(), env_ids=dst_ids)
        dof.write_nodal_velocity_to_sim(ast["nodal_velocity"][si : si + 1].clone(), env_ids=dst_ids)
    for _name, robj in scene.rigid_objects.items():
        ast = state["rigid_object"][_name]
        robj.write_root_pose_to_sim(ast["root_pose"][si : si + 1].clone(), env_ids=dst_ids)
        robj.write_root_velocity_to_sim(ast["root_velocity"][si : si + 1].clone(), env_ids=dst_ids)


def _weld_object_to_gripper(m: Any) -> Optional[str]:
    """Create a USD FixedJoint welding the object to panda_hand at the current relative pose.

    Returns the joint prim path on success, None on failure.
    Isaac Sim's Surface Gripper uses this same mechanism (FixedJoint) for runtime grasping.
    """
    try:
        import omni.usd  # noqa: PLC0415
        from pxr import Gf, UsdPhysics  # noqa: PLC0415

        stage = omni.usd.get_context().get_stage()

        # Find panda_hand in env_0
        gripper_path: Optional[str] = None
        for prim in stage.Traverse():
            if prim.GetName() == "panda_hand":
                p = str(prim.GetPath())
                if "env_0" in p or "envs" not in p:
                    gripper_path = p
                    break
        if gripper_path is None:
            print("    [WARN] Q5 weld: panda_hand not found in stage", flush=True)
            return None

        # Object prim path from PhysX view (env 0)
        try:
            obj_path = str(m.object_prim.root_physx_view.prim_paths[0])
        except Exception:
            obj_path = None
        if not obj_path:
            print("    [WARN] Q5 weld: object prim path not found", flush=True)
            return None

        # Current world poses from Isaac Lab data buffers
        hand_idx = _ee_hand_body_index(m)
        ee_pos = m.robot.data.body_state_w[0, hand_idx, :3].detach().cpu().numpy().astype(np.float64)
        ee_q_wxyz = m.robot.data.body_state_w[0, hand_idx, 3:7].detach().cpu().numpy().astype(np.float64)
        obj_pos = m.object_prim.data.root_state_w[0, :3].detach().cpu().numpy().astype(np.float64)
        obj_q_wxyz = m.object_prim.data.root_state_w[0, 3:7].detach().cpu().numpy().astype(np.float64)

        # Relative transform: object expressed in panda_hand local frame
        R_ee = Rotation.from_quat([ee_q_wxyz[1], ee_q_wxyz[2], ee_q_wxyz[3], ee_q_wxyz[0]])  # xyzw
        R_obj = Rotation.from_quat([obj_q_wxyz[1], obj_q_wxyz[2], obj_q_wxyz[3], obj_q_wxyz[0]])
        p_rel = R_ee.inv().apply(obj_pos - ee_pos)
        R_rel = R_ee.inv() * R_obj
        q_rel_xyzw = R_rel.as_quat()  # xyzw → Gf.Quatf wants (w, x, y, z)

        # Remove stale joint prim if present
        joint_path = "/World/Q9GraspWeld"
        if stage.GetPrimAtPath(joint_path):
            stage.RemovePrim(joint_path)

        joint = UsdPhysics.FixedJoint.Define(stage, joint_path)
        joint.CreateBody0Rel().SetTargets([gripper_path])
        joint.CreateBody1Rel().SetTargets([obj_path])
        # Frame on body0 (gripper): anchor at object's current world position expressed in gripper frame
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(float(p_rel[0]), float(p_rel[1]), float(p_rel[2])))
        joint.CreateLocalRot0Attr().Set(
            Gf.Quatf(float(q_rel_xyzw[3]), float(q_rel_xyzw[0]), float(q_rel_xyzw[1]), float(q_rel_xyzw[2]))
        )
        # Frame on body1 (object): anchor at object origin
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        dist = float(np.linalg.norm(p_rel))
        print(f"    [INFO] Q5 weld: {gripper_path} ← {obj_path}  rel_dist={dist:.3f}m", flush=True)
        return joint_path

    except Exception as exc:
        import traceback  # noqa: PLC0415
        print(f"    [WARN] Q5 weld create failed: {exc}", flush=True)
        traceback.print_exc()
        return None


def _remove_grasp_weld(joint_path: str) -> None:
    """Remove the USD FixedJoint created by _weld_object_to_gripper."""
    try:
        import omni.usd  # noqa: PLC0415
        stage = omni.usd.get_context().get_stage()
        if stage.GetPrimAtPath(joint_path):
            stage.RemovePrim(joint_path)
    except Exception as exc:
        print(f"    [WARN] Q5 weld remove: {exc}", flush=True)


def _flush_rtx_camera_readback(m: Any) -> None:
    """GPU / Replicator sync before reading camera.data (Q5 roll-outs)."""
    from benchmark.pipeline.sim_render_sync import flush_settle_camera

    flush_settle_camera(m, fabric_steps=4)


def _capture_env0_rgb_synced(pipeline: Any) -> np.ndarray:
    """Read env-0 RGB after a rendered hold + RTX flush (PhysX/camera aligned)."""
    rgb, _, _ = _capture_env0_arrow_frame(pipeline)
    return rgb


def _capture_env0_arrow_frame(
    pipeline: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Atomic env-0 RGB + GraspGen TCP anchor (single sync instant)."""
    from benchmark.pipeline.questions.action_recognition import _get_fingertip_world  # noqa: PLC0415
    from benchmark.pipeline.sim_render_sync import sync_after_render_off_block

    m = pipeline.manip
    if m is not None:
        sync_after_render_off_block(m, gripper_open=False, fabric_steps=4)
    rgb = np.asarray(pipeline.get_camera_data(env_id=0)["rgb"], dtype=np.uint8).copy()
    tip = _get_fingertip_world_env(pipeline, 0)
    if tip is None:
        tip = _get_fingertip_world(pipeline)
    if tip is None:
        raise RuntimeError("gripper tip unavailable")
    anchor_px = _project_to_pixel_env(pipeline, tip, 0)
    if anchor_px is None:
        raise RuntimeError("gripper tip projection failed")
    return (
        rgb,
        np.asarray(anchor_px, dtype=np.float64).reshape(2),
        np.asarray(tip, dtype=np.float64).reshape(3),
    )


def _parse_mcq_abcd(response: str) -> Optional[str]:
    m = re.search(r"Answer:\s*([A-Da-d])", response, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\b([A-Da-d])\b", response)
    if m2 and m2.group(1).upper() in "ABCD":
        return m2.group(1).upper()
    return None


_PANEL_LETTERS: List[str] = ["A", "B", "C", "D"]


def _draw_panel_letter(img: np.ndarray, letter: str) -> None:
    """Small A–D badge on the top-left of a candidate panel."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.85, 2
    (tw, th), baseline = cv2.getTextSize(letter, font, scale, thickness)
    pad = 6
    x0, y0 = 6, 6
    x1 = x0 + tw + 2 * pad
    y1 = y0 + th + baseline + 2 * pad
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)
    cv2.putText(
        img, letter, (x0 + pad, y0 + th + pad),
        font, scale, (255, 255, 255), thickness, cv2.LINE_AA,
    )


def _build_fd_option_panels(
    renders: Dict[str, np.ndarray],
    order: np.ndarray,
    dir_names: List[str],
    correct_di: int,
    panel_w: int,
    panel_h: int,
    *,
    fallback_rgb: Optional[np.ndarray] = None,
) -> Tuple[List[np.ndarray], str]:
    panels: List[np.ndarray] = []
    correct_label = "?"
    for p in range(len(order)):
        di = int(order[p])
        dname = dir_names[di]
        src = renders.get(dname, fallback_rgb) if fallback_rgb is not None else renders[dname]
        sm = _letterbox_resize_rgb(src, panel_w, panel_h)
        letter = _PANEL_LETTERS[p]
        _draw_panel_letter(sm, letter)
        if di == correct_di:
            correct_label = letter
        panels.append(sm)
    return panels, correct_label


def _compose_fd_gallery(
    query_rgb: np.ndarray,
    option_panels: Sequence[np.ndarray],
    *,
    panel_w: int,
    panel_h: int,
) -> np.ndarray:
    """Debug/save layout: reference on the left, 2×2 candidate grid on the right."""
    ref = _letterbox_resize_rgb(query_rgb, panel_w * 2, panel_h * 2)
    if len(option_panels) == 4:
        top = np.hstack(option_panels[:2])
        bot = np.hstack(option_panels[2:4])
        grid = np.vstack([top, bot])
    else:
        grid = np.hstack(option_panels)
    gap = np.full((max(ref.shape[0], grid.shape[0]), 8, 3), 24, dtype=np.uint8)
    h = max(ref.shape[0], grid.shape[0])
    if ref.shape[0] < h:
        pad = np.full((h - ref.shape[0], ref.shape[1], 3), 24, dtype=np.uint8)
        ref = np.vstack([ref, pad])
    if grid.shape[0] < h:
        pad = np.full((h - grid.shape[0], grid.shape[1], 3), 24, dtype=np.uint8)
        grid = np.vstack([grid, pad])
    return np.hstack([ref, gap, grid])


def _build_fd_prompt(task_description: str, *, n_options: int = 4) -> str:
    td = (task_description or "").strip()
    lead = f"**Pick-and-place instruction:** {td}\n\n" if td else ""
    letters = "/".join(_PANEL_LETTERS[:n_options])
    return (
        lead
        + "**Forward dynamics:** From one grasped state, imagine a small horizontal "
        "end-effector motion.\n"
        "Image 1 shows the current scene with a **yellow arrow** for the gripper's next move.\n"
        f"Images 2–{n_options + 1} are candidate outcomes labeled **{letters}**.\n"
        "Each candidate is one possible horizontal move from the same starting state.\n\n"
        f"Which panel ({letters}) shows the view **after** moving in the arrow direction?\n"
        "Your final answer must be on the last line in the format:\nAnswer: <A|B|C|D>\nExample: Answer: B"
    )


def _maybe_save_fd_debug(
    pipeline: Any,
    *,
    seq: int,
    ref_rgb: np.ndarray,
    query_rgb: np.ndarray,
    gt_rgb: np.ndarray,
    correct_label: str,
    correct_name: str,
    panel_w: int,
    panel_h: int,
    pred: Optional[str] = None,
    ok: Optional[bool] = None,
) -> None:
    """Write ref/GT overlay debug PNG when ``pipeline.forward_dynamics_debug`` is set."""
    from benchmark.pipeline.questions.forward_dynamics.debug import save_forward_dynamics_debug  # noqa: PLC0415

    gt_panel = _letterbox_resize_rgb(gt_rgb, panel_w, panel_h).copy()
    _draw_panel_letter(gt_panel, correct_label)
    save_forward_dynamics_debug(
        pipeline,
        seq=seq,
        ref_rgb=ref_rgb,
        query_rgb=query_rgb,
        gt_panel_rgb=gt_panel,
        gt_overlay_rgb=gt_rgb,
        correct_label=correct_label,
        correct_motion=correct_name,
        pred=pred,
        ok=ok,
    )


def _base_xy_to_world(pipeline: Any, v_base: np.ndarray) -> np.ndarray:
    """Map a 3-vector in robot base frame to a unit world-frame direction."""
    q = pipeline.robot.data.root_state_w[0, 3:7].detach().cpu().numpy().astype(np.float64)
    R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    w = R @ np.asarray(v_base, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(w))
    return w / n if n > 1e-9 else w


def _project_world_to_uv(pipeline: Any, p_w: np.ndarray) -> Optional[Tuple[int, int]]:
    p_cam = pipeline._world_to_camera(np.asarray(p_w, dtype=np.float64).reshape(3))
    if p_cam.size < 3 or float(p_cam[2]) >= -1e-3:
        return None
    fx = pipeline.camera.data.intrinsic_matrices[0, 0, 0].item()
    fy = pipeline.camera.data.intrinsic_matrices[0, 1, 1].item()
    cx = pipeline.camera.data.intrinsic_matrices[0, 0, 2].item()
    cy = pipeline.camera.data.intrinsic_matrices[0, 1, 2].item()
    z_abs = abs(float(p_cam[2]))
    u = int(float(p_cam[0]) * fx / z_abs + cx)
    v = int(cy - float(p_cam[1]) * fy / z_abs)
    return u, v


def _get_finger_endpoints_world(pipeline: Any) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """World-frame positions of (left_finger, right_finger); either may be None on failure."""
    try:
        bsw = pipeline.robot.data.body_state_w
        names = [str(n) for n in pipeline.robot.body_names]
        li = next((i for i, n in enumerate(names) if "leftfinger" in n.lower()), None)
        ri = next((i for i, n in enumerate(names) if "rightfinger" in n.lower()), None)
        lp = bsw[0, li, :3].detach().cpu().numpy().astype(np.float64) if li is not None else None
        rp = bsw[0, ri, :3].detach().cpu().numpy().astype(np.float64) if ri is not None else None
        return lp, rp
    except Exception:
        return None, None


def _draw_motion_arrow_on_rgb(
    pipeline: Any,
    rgb: np.ndarray,
    dir_name: str,
    arrow_len_px: int = 0,
    *,
    dir_vec: Optional[np.ndarray] = None,
    anchor_px: Optional[np.ndarray] = None,
    tip_world: Optional[np.ndarray] = None,
    motion_delta_m: Optional[float] = None,
    goal_px: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Draw a yellow arrow on ref: TCP → post-IK TCP on the GT option (ref camera).

    When ``goal_px`` is set, it is the ref-camera pixel of the post-IK GraspGen TCP
    for the selected direction (clone env pose transferred to env0 for projection).
    Otherwise fall back to projecting ``tip_world + d_w * motion_delta_m``.

    Short projected arrows are lengthened to a readable minimum; a dark halo keeps
    the arrow visible on bright backgrounds.
    """
    from benchmark.pipeline.questions.action_recognition import (  # noqa: PLC0415
        _get_fingertip_world,
        _project_to_pixel,
    )
    from benchmark.pipeline.sim_render_sync import sync_after_render_off_block

    img = np.asarray(rgb, dtype=np.uint8).copy()
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    h, w = img.shape[:2]
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    target_len = _fd_arrow_target_len_px(h, w, arrow_len_px if arrow_len_px > 0 else None)
    min_len = _fd_arrow_min_len_px(h, w, target_len)

    if dir_vec is not None:
        base_vec = np.asarray(dir_vec, dtype=np.float64).reshape(3)
    elif dir_name in DIR_BASE_VEC:
        base_vec = DIR_BASE_VEC[dir_name]
    elif dir_name in DIR_BASE_VEC_DIAG:
        base_vec = DIR_BASE_VEC_DIAG[dir_name]
    else:
        base_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    d_w = _base_xy_to_world(pipeline, base_vec)

    if anchor_px is not None and tip_world is not None:
        anchor_arr = np.asarray(anchor_px, dtype=np.float64).reshape(2)
        tip_arr = np.asarray(tip_world, dtype=np.float64).reshape(3)
    else:
        manip = getattr(pipeline, "manip", None)
        if manip is not None:
            sync_after_render_off_block(manip, gripper_open=False, fabric_steps=4)
        try:
            tip_arr = _get_fingertip_world(pipeline)
            if tip_arr is None:
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except Exception:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        anchor_arr = _project_to_pixel(pipeline, tip_arr)
        if anchor_arr is None:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    ox = int(round(float(np.clip(anchor_arr[0], 5, w - 6))))
    oy = int(round(float(np.clip(anchor_arr[1], 5, h - 6))))

    if goal_px is not None:
        dpx = np.asarray(goal_px, dtype=np.float64).reshape(2) - np.array([ox, oy], dtype=np.float64)
        dpx = _normalize_arrow_dpx(dpx, target_len=target_len, min_len=min_len)
    elif motion_delta_m is not None:
        tip_goal = tip_arr + d_w * float(motion_delta_m)
        goal_px_calc = _project_to_pixel(pipeline, tip_goal)
        if goal_px_calc is not None:
            dpx = np.asarray(goal_px_calc, dtype=np.float64).reshape(2) - np.array([ox, oy], dtype=np.float64)
            dpx = _normalize_arrow_dpx(dpx, target_len=target_len, min_len=min_len)
        else:
            dpx = np.array([0.0, min_len], dtype=np.float64)
    else:
        tip_goal = tip_arr + d_w * 0.05
        goal_px_calc = _project_to_pixel(pipeline, tip_goal)
        if goal_px_calc is not None:
            dpx = np.asarray(goal_px_calc, dtype=np.float64).reshape(2) - np.array([ox, oy], dtype=np.float64)
            dpx = _normalize_arrow_dpx(dpx, target_len=target_len, min_len=min_len)
        else:
            dpx = np.array([0.0, min_len], dtype=np.float64)

    ex = int(np.clip(ox + dpx[0], 5, w - 6))
    ey = int(np.clip(oy + dpx[1], 5, h - 6))

    _draw_fd_highlight_arrow(bgr, ox, oy, ex, ey)

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _deep_clone_scene_state(scene_state: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-clone tensor leaves from ``InteractiveScene.get_state``."""
    out: Dict[str, Any] = {}
    for top_key in ("articulation", "rigid_object", "deformable_object"):
        src = scene_state.get(top_key) or {}
        out[top_key] = {
            asset_name: {k: v.clone() for k, v in asset_dict.items()}
            for asset_name, asset_dict in src.items()
        }
    return out


def scene_state_to_cpu(state: Dict[str, Any]) -> Dict[str, Any]:
    """Move every tensor leaf to CPU for cheap RAM storage."""
    out: Dict[str, Any] = {}
    for top_key in ("articulation", "rigid_object", "deformable_object"):
        src = state.get(top_key) or {}
        out[top_key] = {
            asset_name: {
                k: v.detach().cpu().clone()
                for k, v in asset_dict.items()
                if isinstance(v, torch.Tensor)
            }
            for asset_name, asset_dict in src.items()
        }
    return out


def scene_state_to_device(state: Dict[str, Any], device: torch.device | str) -> Dict[str, Any]:
    """Clone ``get_state``-shaped dict tensors onto ``device``."""
    dev = torch.device(device) if isinstance(device, str) else device
    out: Dict[str, Any] = {}
    for top_key in ("articulation", "rigid_object", "deformable_object"):
        src = state.get(top_key) or {}
        out[top_key] = {
            asset_name: {
                k: v.clone().to(dev, non_blocking=False)
                for k, v in asset_dict.items()
                if isinstance(v, torch.Tensor)
            }
            for asset_name, asset_dict in src.items()
        }
    return out


def _zero_velocities_after_reset(scene: Any, env_ids: torch.Tensor) -> None:
    """Zero all linear/angular velocities and joint velocities after scene.reset_to.

    Checkpoints captured mid-motion carry high velocities that destabilise the
    restored state (e.g. objects that were knocked off the table continue flying).
    Zeroing velocities lets the PD controller settle from rest at the saved poses.
    """
    device = scene.env_origins.device
    for _name, art in scene.articulations.items():
        B = int(art.data.joint_vel.shape[0])
        nj = int(art.data.joint_vel.shape[1])
        art.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=device), env_ids=env_ids)
        art.write_joint_state_to_sim(
            art.data.joint_pos[env_ids],
            torch.zeros((len(env_ids), nj), device=device),
            env_ids=env_ids,
        )
    for _name, robj in scene.rigid_objects.items():
        robj.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=device), env_ids=env_ids)


def _restore_to_snap(
    manip: Any,
    snap: Dict[str, Any],
    settle_steps: int = 14,
    *,
    env_ids: Optional[torch.Tensor] = None,
) -> None:
    """Apply ``snap`` via ``scene.reset_to``, zero velocities, reset IK, then settle.

    Velocities are zeroed after reset because checkpoints captured mid-motion can carry
    high joint/object velocities that would destabilise the scene (objects flying off the
    table, arm swinging). Starting from rest at the snapshot poses is the correct
    interpretation for a counterfactual Q5 roll-out.

    When ``env_ids`` is None all envs are reset; otherwise only the specified subset.
    """
    device = manip.sim.device
    if env_ids is None:
        env_ids = torch.arange(int(manip.scene.num_envs), device=device, dtype=torch.long)
    else:
        env_ids = env_ids.to(device=device, dtype=torch.long).flatten()
    manip.scene.reset_to(snap, env_ids=env_ids, is_relative=False)
    _zero_velocities_after_reset(manip.scene, env_ids)
    if hasattr(manip, "diff_ik_controller") and manip.diff_ik_controller is not None:
        manip.diff_ik_controller.reset()

    # Pin rigid objects (excluding background) to their checkpoint poses during settle so
    # that arm-collision forces don't fling them off the table.
    obj_pins: list[tuple[Any, torch.Tensor, torch.Tensor]] = []
    z6 = torch.zeros((len(env_ids), 6), device=manip.sim.device)
    for _name, robj in manip.scene.rigid_objects.items():
        snap_robj = (snap.get("rigid_object") or {}).get(_name)
        if snap_robj is None:
            continue
        rp = snap_robj["root_pose"]
        if rp is None:
            continue
        # Skip the background / floor mesh (it is stationary; no arm collision risk)
        if _name.lower() in ("background", "floor", "table"):
            continue
        rp_dev = rp.to(device=manip.sim.device, non_blocking=False)
        obj_pins.append((robj, rp_dev, z6))

    for _ in range(int(settle_steps)):
        # Re-pin objects every step before the physics tick so contact forces from arm
        # penetration cannot accumulate into displacement.
        for robj, rp_dev, vel_zero in obj_pins:
            robj.write_root_pose_to_sim(rp_dev, env_ids=env_ids)
            robj.write_root_velocity_to_sim(vel_zero, env_ids=env_ids)
            robj.write_data_to_sim()
        manip.step()


def _broadcast_env0_to_clones(manip: Any, settle_steps: int = 2) -> None:
    """Copy env 0's physical configuration to all clone envs with world-origin offsets.

    Each clone sits at a different ``env_origins`` offset. We shift root positions by
    ``(origin_b - origin_0)`` and broadcast joint / velocity rows from env 0, then apply
    via ``scene.reset_to`` to all envs.
    """
    scene = manip.scene
    B = int(scene.num_envs)
    if B <= 1:
        return
    state = scene.get_state(is_relative=False)
    origins = scene.env_origins
    o0 = origins[0:1, :3]

    for top_key in ("articulation", "rigid_object"):
        for _name, dct in (state.get(top_key) or {}).items():
            rp = dct.get("root_pose")
            if not torch.is_tensor(rp):
                continue
            b0 = int(rp.shape[0])
            # Pad rows if this prim spawned fewer instances than B.
            if b0 < B:
                padded = torch.zeros((B, int(rp.shape[1])), device=rp.device, dtype=rp.dtype)
                padded[:b0] = rp
                p0, q0 = rp[0:1, :3], rp[0:1, 3:7]
                for b in range(b0, B):
                    padded[b : b + 1, :3] = p0 - o0 + origins[b : b + 1, :3]
                    padded[b : b + 1, 3:7] = q0
                dct["root_pose"] = padded
                for key in ("root_velocity", "joint_position", "joint_velocity"):
                    jt = dct.get(key)
                    if torch.is_tensor(jt) and int(jt.shape[0]) < B:
                        row0 = jt[0:1].expand(B, *jt.shape[1:]).clone()
                        row0[: int(jt.shape[0])] = jt
                        dct[key] = row0
            elif b0 > B:
                for key in ("root_pose", "root_velocity", "joint_position", "joint_velocity"):
                    if key in dct and torch.is_tensor(dct[key]):
                        dct[key] = dct[key][:B].clone()
            # Broadcast env 0 → clones (shift position, copy orientation + joints).
            cur_rp = dct["root_pose"]
            p0, q0 = cur_rp[0:1, :3].clone(), cur_rp[0:1, 3:7].clone()
            for b in range(1, B):
                cur_rp[b : b + 1, :3] = p0 - o0 + origins[b : b + 1, :3]
                cur_rp[b : b + 1, 3:7] = q0
            for key in ("root_velocity", "joint_position", "joint_velocity"):
                jt = dct.get(key)
                if torch.is_tensor(jt) and int(jt.shape[0]) >= B:
                    for b in range(1, B):
                        jt[b : b + 1] = jt[0:1]

    for _name, dct in (state.get("deformable_object") or {}).items():
        np_ = dct.get("nodal_position")
        if torch.is_tensor(np_) and np_.shape[0] == B and np_.ndim >= 3:
            for b in range(1, B):
                np_[b, :, :3] = np_[0, :, :3] - o0 + origins[b : b + 1, :3]
        nv = dct.get("nodal_velocity")
        if torch.is_tensor(nv) and nv.shape[0] >= B:
            for b in range(1, B):
                nv[b : b + 1] = nv[0:1]

    env_ids = torch.arange(B, device=origins.device, dtype=torch.long)
    scene.reset_to(state, env_ids=env_ids, is_relative=False)
    scene.write_data_to_sim()
    if hasattr(manip.sim, "render"):
        for _ in range(3):
            manip.sim.render()
    for _ in range(int(settle_steps)):
        manip.step()


def _ee_hand_body_index(m: Any) -> int:
    robot = m.robot
    if hasattr(robot, "body_names"):
        body_names = [str(n) for n in robot.body_names]
        if "panda_hand" in body_names:
            return int(body_names.index("panda_hand"))
        for i, name in enumerate(body_names):
            lower = name.lower()
            if "hand" in lower or "ee" in lower:
                return int(i)
    if hasattr(m, "robot_entity_cfg") and getattr(m.robot_entity_cfg, "body_ids", None) is not None:
        return int(m.robot_entity_cfg.body_ids[0])
    return 0


def _get_ee_pose_all_envs(m: Any, hand_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return EE world position ``[B,3]`` and quaternion wxyz ``[B,4]``."""
    ee = m.robot.data.body_state_w[:, hand_idx, :7]
    return ee[:, :3].clone(), ee[:, 3:7].clone()


def _stick_all_envs_object_to_ee(
    pipeline: Any,
    m: Any,
    obj_pos_b: np.ndarray,
    obj_quat_b: np.ndarray,
) -> None:
    """Re-couple the grasped object to the EE in every env instance (batched Q5)."""
    device = m.sim.device
    B = int(min(m.scene.num_envs, m.object_prim.data.root_state_w.shape[0], m.robot.data.body_state_w.shape[0]))
    hand_idx = _ee_hand_body_index(m)
    pee, qee = _get_ee_pose_all_envs(m, hand_idx)
    pee, qee = pee[:B], qee[:B]
    pb = torch.tensor(obj_pos_b, dtype=torch.float32, device=device).view(1, 3).expand(B, -1)
    qb = torch.tensor(obj_quat_b, dtype=torch.float32, device=device).view(1, 4).expand(B, -1)
    pw, qw = combine_frame_transforms(pee, qee, pb, qb)
    pose = torch.cat([pw, qw], dim=1)
    z6 = torch.zeros((B, 6), device=device, dtype=torch.float32)
    env_ids = torch.arange(B, device=device, dtype=torch.long)
    if B != int(m.scene.num_envs):
        print(f"    [WARN] Q5 batched: capped env write B={B} < scene.num_envs={m.scene.num_envs}", flush=True)
    m.object_prim.write_root_pose_to_sim(pose, env_ids=env_ids)
    m.object_prim.write_root_velocity_to_sim(z6, env_ids=env_ids)
    m.object_prim.write_data_to_sim()


def _rollout_q9_batched_four_clone_envs(
    pipeline: Any,
    snap: Dict[str, Any],
    delta_m: float,
    ik_steps: int,
    obj_pos_in_ee: np.ndarray,
    obj_quat_in_ee: np.ndarray,
    *,
    open_gripper_after_move: bool = True,
    post_release_steps: int = 45,
) -> Tuple[Dict[str, np.ndarray], str]:
    """
    Four envs, one batched ``move_to_ik_overlay``: env i runs direction i.
    RGB panels are captured by copying each env's state row onto env 0 and reading camera 0
    (RTX mis-renders per-env annotators under replication; env-0 capture is reliable).
    """
    m = pipeline.manip
    B = int(m.scene.num_envs)
    if B != 4:
        raise RuntimeError(f"_rollout_q9_batched_four_clone_envs requires num_envs==4, got {B}")
    device = m.sim.device

    _restore_to_snap(m, snap, settle_steps=14)

    hand_idx = _ee_hand_body_index(m)
    pos_all, quat_all = _get_ee_pose_all_envs(m, hand_idx)
    tgt_pos = pos_all.clone()
    tgt_quat = quat_all.clone()
    for i, dname in enumerate(DIR_NAMES):
        q = m.robot.data.root_state_w[i, 3:7].detach().cpu().numpy().astype(np.float64)
        rm = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        d_w = (rm @ np.asarray(DIR_BASE_VEC[dname], dtype=np.float64).reshape(3))
        n = float(np.linalg.norm(d_w))
        if n > 1e-9:
            d_w = d_w / n
        ee_p = pos_all[i].detach().cpu().numpy()
        tgt_pos[i] = torch.tensor(ee_p + d_w * float(delta_m), dtype=torch.float32, device=device)

    m.move_to_ik_overlay(tgt_pos, tgt_quat, steps=int(ik_steps), gripper_open=False, record=False)
    for _ in range(8):
        m.step()
    _stick_all_envs_object_to_ee(pipeline, m, obj_pos_in_ee, obj_quat_in_ee)
    for _ in range(8):
        m.step()
    if open_gripper_after_move:
        m.wait(gripper_open=True, steps=int(max(1, post_release_steps)), record=False)

    saved = m.scene.get_state(is_relative=False)
    renders: Dict[str, np.ndarray] = {}
    for i, dname in enumerate(DIR_NAMES):
        _apply_scene_state_row_to_env(m.scene, saved, src_row=i, dst_row=0)
        m.scene.write_data_to_sim()
        _flush_rtx_camera_readback(m)
        renders[dname] = np.asarray(pipeline.get_camera_data(env_id=0)["rgb"], dtype=np.uint8).copy()

    e_all = torch.arange(B, device=device, dtype=torch.long)
    m.scene.reset_to(saved, env_ids=e_all)
    return renders, _scene_robot_articulation_key(m)


def _snapshot_physics(m: Any) -> Dict[str, Any]:
    """Full scene tensor snapshot via Isaac Lab ``scene.get_state``."""
    return _deep_clone_scene_state(m.scene.get_state(is_relative=False))


def _object_pose_in_ee_frame(pipeline: Any, m: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Object root pose expressed in the current EE frame; returns (pos (3,), quat wxyz (4,))."""
    device = m.sim.device
    ee_p, ee_q = pipeline.get_ee_pose()
    o7 = m.object_prim.data.root_state_w[0, :7].detach().to(dtype=torch.float32, device=device)
    pee = torch.as_tensor(np.asarray(ee_p, dtype=np.float32), device=device).view(1, 3)
    qee = torch.as_tensor(np.asarray(ee_q, dtype=np.float32), device=device).view(1, 4)
    pb, qb = subtract_frame_transforms(pee, qee, o7[:3].view(1, 3), o7[3:7].view(1, 4))
    return pb[0].detach().cpu().numpy().copy(), qb[0].detach().cpu().numpy().copy()


def _stick_object_to_current_ee(
    pipeline: Any,
    m: Any,
    obj_pos_b: np.ndarray,
    obj_quat_b: np.ndarray,
) -> None:
    """Set object root world pose so it keeps ``(pos_b, quat_b)`` relative to the current EE."""
    device = m.sim.device
    env_ids = torch.tensor([0], device=device, dtype=torch.long)
    ee_p, ee_q = pipeline.get_ee_pose()
    pee = torch.as_tensor(np.asarray(ee_p, dtype=np.float32), device=device).view(1, 3)
    qee = torch.as_tensor(np.asarray(ee_q, dtype=np.float32), device=device).view(1, 4)
    pb = torch.as_tensor(np.asarray(obj_pos_b, dtype=np.float32), device=device).view(1, 3)
    qb = torch.as_tensor(np.asarray(obj_quat_b, dtype=np.float32), device=device).view(1, 4)
    pw, qw = combine_frame_transforms(pee, qee, pb, qb)
    pose = torch.cat([pw, qw], dim=1)
    m.object_prim.write_root_pose_to_sim(pose, env_ids=env_ids)
    m.object_prim.write_root_velocity_to_sim(torch.zeros((1, 6), device=device), env_ids=env_ids)
    m.object_prim.write_data_to_sim()


def _scene_robot_articulation_key(m: Any) -> str:
    """Name of the robot articulation inside ``scene._articulations``."""
    for name, art in m.scene._articulations.items():
        if art is m.robot:
            return str(name)
    r_prim = getattr(getattr(m.robot, "cfg", None), "prim_path", None)
    if r_prim:
        for name, art in m.scene._articulations.items():
            if getattr(getattr(art, "cfg", None), "prim_path", None) == r_prim:
                return str(name)
    raise RuntimeError(f"Q5: could not resolve robot articulation key; articulations={list(m.scene._articulations)!r}")


def _merge_main_release_robot_from_current(
    main_release: Dict[str, Any],
    cur_release: Dict[str, Any],
    robot_key: str,
) -> Dict[str, Any]:
    """Start from main post-release tensors; overwrite only the robot block from cur_release."""
    out = _deep_clone_scene_state(main_release)
    cur_art = cur_release.get("articulation") or {}
    if robot_key not in cur_art:
        raise KeyError(f"robot_key={robot_key!r} not in cur_release articulations {list(cur_art)!r}")
    out["articulation"][robot_key] = {k: cast(torch.Tensor, v).clone() for k, v in cur_art[robot_key].items()}
    return out


def _rollout_q9_nudge_and_release(
    pipeline: Any,
    snap: Dict[str, Any],
    dir_name: str,
    delta_m: float,
    ik_steps: int,
    *,
    open_gripper_after_move: bool = True,
    post_release_steps: int = 45,
) -> Tuple[np.ndarray, Dict[str, Any], Optional[np.ndarray]]:
    """Restore snap, stick object to EE each IK step, optional release.

    obj_pos_in_ee is computed RIGHT AFTER _restore_to_snap while the object is still
    pinned to its checkpoint position — this is the only moment the relative pose is correct.
    Returns RGB and a deep-cloned ``scene.get_state()`` at end of roll-out.
    """
    m = pipeline.manip
    _restore_to_snap(m, snap)

    # Object is at the pinned checkpoint position here — compute relative pose now.
    obj_pos_in_ee, obj_quat_in_ee = _object_pose_in_ee_frame(pipeline, m)
    ee_p_dbg, _ = pipeline.get_ee_pose()
    obj_w_dbg = m.object_prim.data.root_state_w[0, :3].detach().cpu().numpy()
    print(f"    [DBG] after restore: EE={np.round(ee_p_dbg,3)} obj_world={np.round(obj_w_dbg,3)} obj_in_ee={np.round(obj_pos_in_ee,3)} dist={float(np.linalg.norm(obj_pos_in_ee)):.3f}m", flush=True)

    def _couple_hook(_manip: Any, _step_idx: int, _pos: Any, _quat: Any, _grip: Any) -> None:
        _stick_object_to_current_ee(pipeline, m, obj_pos_in_ee, obj_quat_in_ee)

    ee_p, ee_q = pipeline.get_ee_pose()
    d_w = _base_xy_to_world(pipeline, DIR_BASE_VEC[dir_name])
    target_p = np.asarray(ee_p, dtype=np.float64).reshape(3) + d_w * float(delta_m)
    device = m.sim.device
    pos_t = torch.tensor(target_p, dtype=torch.float32, device=device).view(1, 3)
    quat_t = torch.tensor(np.asarray(ee_q, dtype=np.float64).reshape(4), dtype=torch.float32, device=device).view(1, 4)

    m.set_mid_move_to_ik_hook(_couple_hook)
    try:
        m.move_to_ik_overlay(pos_t, quat_t, steps=int(ik_steps), gripper_open=False, record=False)
    finally:
        m.clear_mid_move_to_ik_hook()

    if open_gripper_after_move:
        m.wait(gripper_open=True, steps=int(max(1, post_release_steps)), record=False)
        _flush_rtx_camera_readback(m)
    else:
        # Gripper stays closed: keep sticking during every RTX-flush step so the
        # object doesn't fall between the last IK hook call and camera readback.
        _stick_object_to_current_ee(pipeline, m, obj_pos_in_ee, obj_quat_in_ee)
        try:
            cam = getattr(m, "camera", None)
            if cam is not None and hasattr(cam, "_is_outdated"):
                cam._is_outdated.fill_(True)
            m.scene.write_data_to_sim()
            for _ in range(4):
                _stick_object_to_current_ee(pipeline, m, obj_pos_in_ee, obj_quat_in_ee)
                m.sim.step()
            _stick_object_to_current_ee(pipeline, m, obj_pos_in_ee, obj_quat_in_ee)
            dt = float(getattr(m, "task_dt", getattr(m, "sim_dt", 0.01)))
            if hasattr(m.scene, "update"):
                try:
                    m.scene.update(dt)
                except Exception:
                    pass
            if cam is not None:
                if hasattr(cam, "update"):
                    cam.update(dt, force_recompute=True)
                try:
                    if str(getattr(getattr(m, "sim", None), "device", "")).startswith("cuda"):
                        torch.cuda.synchronize()
                except Exception:
                    pass
                _ = cam.data
        except Exception:
            _flush_rtx_camera_readback(m)

    obj_w_after = m.object_prim.data.root_state_w[0, :3].detach().cpu().numpy()
    ee_p_after, _ = pipeline.get_ee_pose()
    print(f"    [DBG] after flush:   EE={np.round(ee_p_after,3)} obj_world={np.round(obj_w_after,3)}", flush=True)
    rgb = np.asarray(pipeline.get_camera_data(env_id=0)["rgb"], dtype=np.uint8).copy()
    tip_goal_px = _fingertip_pixel_env(pipeline, 0)
    st = _deep_clone_scene_state(m.scene.get_state(is_relative=False))
    return rgb, st, tip_goal_px


def _render_distractor_panel_with_main_world(
    pipeline: Any,
    snap: Dict[str, Any],
    dir_name: str,
    delta_m: float,
    ik_steps: int,
    main_release_state: Dict[str, Any],
    robot_key: str,
    *,
    open_gripper_after_move: bool = True,
    post_release_steps: int = 45,
    merge_settle_steps: int = 14,
) -> np.ndarray:
    """Run nudge+release for dir_name, then overwrite non-robot scene with main_release_state."""
    m = pipeline.manip
    _, cur_state, _ = _rollout_q9_nudge_and_release(
        pipeline, snap, dir_name, delta_m, ik_steps,
        open_gripper_after_move=open_gripper_after_move, post_release_steps=post_release_steps,
    )
    merged = _merge_main_release_robot_from_current(main_release_state, cur_state, robot_key)
    _restore_to_snap(m, merged, settle_steps=int(merge_settle_steps))
    _flush_rtx_camera_readback(m)
    return np.asarray(pipeline.get_camera_data(env_id=0)["rgb"], dtype=np.uint8).copy()


def _run_forward_dynamics_with_snap(
    pipeline: Any,
    snap: Dict[str, Any],
    rng: np.random.Generator,
    task_description: Optional[str],
    *,
    delta_m: float = 0.15,
    ik_steps: int = 100,
    panel_h: int = 240,
    panel_w: int = 360,
    open_gripper_after_move: bool = True,
    post_release_steps: int = 45,
    align_distractors_to_main_release: bool = True,
    merge_settle_steps: int = 14,
    require_informative_rgb: bool = False,
    extra_log: Optional[Dict[str, Any]] = None,
) -> None:
    """Core Q5 VLM emit given a physics snapshot ``snap`` on the sim device.

    ``pipeline`` must expose: ``manip``, ``robot``, ``camera``, ``get_camera_data``,
    ``get_ee_pose``, ``output_dir``, ``question_history``, ``_query_vlm``,
    ``_world_to_camera`` — typically BenchmarkPipeline.
    """
    m = pipeline.manip
    if m is None:
        return

    if require_informative_rgb and not _rgb_is_informative(pipeline.get_camera_data(env_id=0)["rgb"]):
        print("    [INFO] Q5 forward dynamics: skip (RGB not informative after replay prime)")
        return

    b_env = int(m.scene.num_envs)
    if b_env == 5:
        run_batched_forward_dynamics(
            pipeline, rng, task_description,
            delta_m=delta_m, panel_h=panel_h, panel_w=panel_w,
        )
        return
    if b_env == 4:
        print("    [INFO] Q5 forward dynamics: skip (4-env removed; use num_envs=5)")
        return
    if b_env not in (1,):
        print(f"    [INFO] Q5 forward dynamics: skip (scene.num_envs={b_env}; need 1 or 5)")
        return

    _flush_rtx_camera_readback(m)
    fallback_rgb = np.asarray(pipeline.get_camera_data(env_id=0)["rgb"], dtype=np.uint8).copy()

    correct_di = int(rng.integers(0, 4))
    correct_name = DIR_NAMES[correct_di]

    align_eff = bool(align_distractors_to_main_release)

    main_release_state: Optional[Dict[str, Any]] = None
    robot_key_for_log = ""
    hook = getattr(m, "_post_apply_actions_hook", None)
    try:
        m.clear_post_apply_actions_hook()
        renders: Dict[str, np.ndarray] = {}
        tip_goal_px: Dict[str, np.ndarray] = {}

        robot_key = _scene_robot_articulation_key(m)
        robot_key_for_log = robot_key
        try:
            main_rgb, main_release_state, main_tip_px = _rollout_q9_nudge_and_release(
                pipeline, snap, correct_name, delta_m=delta_m, ik_steps=ik_steps,
                open_gripper_after_move=open_gripper_after_move, post_release_steps=post_release_steps,
            )
            renders[correct_name] = main_rgb
            if main_tip_px is not None:
                tip_goal_px[correct_name] = main_tip_px
        except Exception as e:  # noqa: BLE001
            print(f"    [WARN] Q5 main roll-out '{correct_name}': {e}")
            renders[correct_name] = fallback_rgb.copy()
            main_release_state = None

        for name in DIR_NAMES:
            if name == correct_name:
                continue
            try:
                if align_eff and main_release_state is not None and open_gripper_after_move:
                    renders[name] = _render_distractor_panel_with_main_world(
                        pipeline, snap, name, delta_m=delta_m, ik_steps=ik_steps,
                        main_release_state=main_release_state, robot_key=robot_key,
                        open_gripper_after_move=open_gripper_after_move,
                        post_release_steps=post_release_steps, merge_settle_steps=merge_settle_steps,
                    )
                else:
                    rgb_only, _, px = _rollout_q9_nudge_and_release(
                        pipeline, snap, name, delta_m=delta_m, ik_steps=ik_steps,
                        open_gripper_after_move=open_gripper_after_move, post_release_steps=post_release_steps,
                    )
                    renders[name] = rgb_only
                    if px is not None:
                        tip_goal_px[name] = px
            except Exception as e:  # noqa: BLE001
                print(f"    [WARN] Q5 distractor render '{name}': {e}")
                renders[name] = fallback_rgb.copy()
    finally:
        if hook is not None:
            m.set_post_apply_actions_hook(hook, reset_index=True)

    _restore_to_snap(m, snap)

    if align_eff and open_gripper_after_move and main_release_state is not None:
        print(f"    [INFO] Q5: distractor panels use main post-release world + per-direction robot (robot_key={robot_key_for_log!r})")

    ref_rgb, anchor_px, tip_world = _capture_env0_arrow_frame(pipeline)
    seq = int(getattr(pipeline, "_fd_emit_seq", 0))
    setattr(pipeline, "_fd_emit_seq", seq + 1)
    query_rgb = _draw_motion_arrow_on_rgb(
        pipeline, ref_rgb, correct_name, anchor_px=anchor_px, tip_world=tip_world,
        motion_delta_m=delta_m, goal_px=tip_goal_px.get(correct_name),
    )

    order = rng.permutation(4)
    option_panels, correct_label = _build_fd_option_panels(
        renders, order, DIR_NAMES, correct_di, panel_w, panel_h,
    )
    gallery = _compose_fd_gallery(query_rgb, option_panels, panel_w=panel_w, panel_h=panel_h)
    vlm_images = [query_rgb] + option_panels

    _vd = validate_q9_composite_vs_run_refs(gallery, pipeline.output_dir)
    print_q9_validation_report(_vd)
    if _vd.get("warn"):
        print(
            "    [HINT] Q5 panel validation warning — check forward_dynamics_panels refs.",
            flush=True,
        )

    td = (task_description or "").strip()
    prompt = _build_fd_prompt(td)

    try:
        raw = pipeline._query_vlm(vlm_images, prompt, use_history=False)
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Q5 VLM failed: {e}")
        return

    pred = _parse_mcq_abcd(raw) or "?"
    ok = pred == correct_label
    out_img = pipeline.output_dir / f"forward_dynamics_panels_{seq:04d}.png"
    try:
        from benchmark.pipeline.questions.qa_overlay import stamp_qa
        _fd_ann = stamp_qa(
            gallery, "Which panel matches arrow direction?",
            correct_label + f"({correct_name})", pred, ok=ok,
        )
        cv2.imwrite(str(out_img), cv2.cvtColor(_fd_ann, cv2.COLOR_RGB2BGR))
    except Exception:
        cv2.imwrite(str(out_img), cv2.cvtColor(gallery, cv2.COLOR_RGB2BGR))
    _maybe_save_fd_debug(
        pipeline, seq=seq, ref_rgb=ref_rgb, query_rgb=query_rgb,
        gt_rgb=renders[correct_name], correct_label=correct_label, correct_name=correct_name,
        panel_w=panel_w, panel_h=panel_h, pred=pred, ok=ok,
    )

    entry: Dict[str, Any] = {
        "question_type": "forward_dynamics",
        "emit_index": int(seq),
        "floating": True,
        "task_description": td or None,
        "ground_truth_note": "panel matching EE motion direction indicated by arrow on top frame",
        "correct_motion": correct_name,
        "correct_option": correct_label,
        "pred_option": pred,
        "vlm_matches_gt": ok,
        "delta_m": float(delta_m),
        "open_gripper_after_move": bool(open_gripper_after_move),
        "post_release_steps": int(post_release_steps),
        "align_distractors_to_main_release": bool(align_distractors_to_main_release),
        "merge_settle_steps": int(merge_settle_steps),
        "multi_env_batched": False,
        "scene_num_envs": int(b_env),
        "host_env_not_reset_to": False,
        "raw_response": raw,
        "timestamp": time.time(),
    }
    if extra_log:
        entry.update(extra_log)
    entry["panel_validate"] = {
        k: _vd[k]
        for k in ("refs_checked", "best_ref", "mean_lap_corr", "mean_pearson_corr", "warn", "warn_reason")
        if k in _vd
    }
    pipeline.question_history.append(entry)
    print(f"    [INFO] Q5: motion={correct_name}, VLM={pred} GT={correct_label} -> {'ok' if ok else 'mismatch'}")


def run_forward_dynamics_question(
    pipeline: Any,
    rng: Optional[np.random.Generator] = None,
    task_description: Optional[str] = None,
    *,
    delta_m: float = 0.15,
    ik_steps: int = 100,
    panel_h: int = 240,
    panel_w: int = 360,
    open_gripper_after_move: bool = True,
    post_release_steps: int = 45,
    align_distractors_to_main_release: bool = True,
    merge_settle_steps: int = 14,
) -> None:
    """Emit one floating Q5 VLM question from the current sim state.

    ``num_envs=5`` → ``run_batched_forward_dynamics``; ``num_envs=1`` → serial roll-outs.
    """
    rng = rng or np.random.default_rng()
    m = pipeline.manip
    if m is None:
        print("    [INFO] Q5 forward dynamics: skip (no manip)")
        return
    if not _rgb_is_informative(pipeline.get_camera_data(env_id=0)["rgb"]):
        print("    [INFO] Q5 forward dynamics: skip (current RGB not informative)")
        return
    b_env = int(m.scene.num_envs)
    if b_env == 5:
        run_batched_forward_dynamics(
            pipeline, rng, task_description,
            delta_m=delta_m, panel_h=panel_h, panel_w=panel_w,
        )
        return
    if b_env not in (1,):
        print(f"    [INFO] Q5 forward dynamics: skip (scene.num_envs={b_env}; need 1 or 5)")
        return
    snap = _snapshot_physics(m)
    _run_forward_dynamics_with_snap(
        pipeline, snap, rng, task_description,
        delta_m=delta_m, ik_steps=ik_steps, panel_h=panel_h, panel_w=panel_w,
        open_gripper_after_move=open_gripper_after_move, post_release_steps=post_release_steps,
        align_distractors_to_main_release=align_distractors_to_main_release,
        merge_settle_steps=merge_settle_steps, require_informative_rgb=False, extra_log=None,
    )


def make_forward_dynamics_approach_hook(
    pipeline: Any,
    task_description: Optional[str] = None,
    *,
    n_fires: int = 3,
    ik_steps_est: int = 50,
    ee_dist_threshold: float = 0.20,
) -> Any:
    """Return a ``set_mid_move_to_ik_hook``-compatible callback that fires Q5 inline
    at ``n_fires`` evenly-spaced positions during a CuRobo trajectory.

    Fire positions are computed dynamically from manip._motion_plan_total_steps
    (set by move_to_motion_planning before executing), so the hook works regardless
    of trajectory length.  Falls back to ik_steps_est if T is not available.

    Validity guard: skips if EE-to-object distance exceeds ``ee_dist_threshold``.
    """
    state: Dict[str, Any] = {"fired": 0, "T": None, "fire_set": None}

    def _build_fire_set(T: int) -> None:
        rng = np.random.default_rng()
        lo = max(2, T // 10)
        hi = max(lo + 1, T - 2)
        candidates = list(range(lo, hi))
        chosen = sorted(
            int(x) for x in rng.choice(candidates, size=min(n_fires, len(candidates)), replace=False)
        )
        state["fire_set"] = set(chosen)
        print(f"  [Q5] approach hook: T={T}, will fire at steps {chosen}", flush=True)

    def hook(manip: Any, step_idx: int, pos: Any, quat: Any, grip: Any) -> None:
        if state["fired"] >= n_fires:
            return
        # Lazily compute fire_set once we know T
        if state["fire_set"] is None:
            T = getattr(manip, "_motion_plan_total_steps", None) or ik_steps_est
            _build_fire_set(int(T))
        if step_idx not in state["fire_set"]:
            return
        try:
            body_ids = manip.robot_entity_cfg.body_ids
            ee_p = manip.robot.data.body_state_w[0, body_ids[0], :3]
            obj_p = manip.object_prim.data.root_com_pos_w[0, :3]
            dist = float(torch.norm(obj_p - ee_p).item())
        except Exception:
            dist = 0.0
        if dist > float(ee_dist_threshold):
            print(f"  [Q5] skip step {step_idx}: object {dist:.3f}m from EE", flush=True)
            return
        state["fired"] += 1
        print(f"  [Q5] approach hook firing ({state['fired']}/{n_fires}) at step {step_idx}", flush=True)
        q9_rng = np.random.default_rng()
        m = pipeline.manip
        if m is not None and m.scene.num_envs == 5:
            run_batched_forward_dynamics(pipeline, q9_rng, task_description)
        else:
            run_inline_forward_dynamics(pipeline, q9_rng, task_description)

    return hook


def run_inline_forward_dynamics(
    pipeline: Any,
    rng: Optional[np.random.Generator] = None,
    task_description: Optional[str] = None,
    *,
    delta_m: float = 0.010,
    ik_steps: int = 200,
    panel_h: int = 240,
    panel_w: int = 360,
) -> None:
    """Inline Q5: move arm in 4 directions from live-grasped state, capture, then move back.

    Call right after manip.inference() (post-grasp-lift) while the gripper has live physics
    contact with the object. No checkpoint restore, no sticking — the arm genuinely holds
    the object throughout via contact forces.

    For each direction: move EE by delta_m → flush RTX → capture RGB → move EE back.
    """
    rng = rng or np.random.default_rng()
    m = pipeline.manip
    if m is None:
        print("    [INFO] Q5 inline: skip (no manip)", flush=True)
        return

    # Let contact forces settle before capturing or moving.
    if hasattr(m, "wait"):
        m.wait(gripper_open=False, steps=20)

    _flush_rtx_camera_readback(m)
    if not _rgb_is_informative(pipeline.get_camera_data(env_id=0)["rgb"]):
        print("    [INFO] Q5 inline: skip (current RGB not informative)", flush=True)
        return

    fallback_rgb = np.asarray(pipeline.get_camera_data(env_id=0)["rgb"], dtype=np.uint8).copy()
    ee_orig_p_raw, ee_orig_q_raw = pipeline.get_ee_pose()
    ee_orig_p = np.asarray(ee_orig_p_raw, dtype=np.float64).reshape(3)
    ee_orig_q = np.asarray(ee_orig_q_raw, dtype=np.float64).reshape(4)
    device = m.sim.device
    ee_orig_p_t = torch.tensor(ee_orig_p, dtype=torch.float32, device=device).view(1, 3)
    ee_orig_q_t = torch.tensor(ee_orig_q, dtype=torch.float32, device=device).view(1, 4)

    hook = getattr(m, "_post_apply_actions_hook", None)
    mid_hook = getattr(m, "_mid_move_to_ik_hook", None)
    renders: Dict[str, np.ndarray] = {}
    tip_goal_px: Dict[str, np.ndarray] = {}
    try:
        if hasattr(m, "clear_post_apply_actions_hook"):
            m.clear_post_apply_actions_hook()
        if hasattr(m, "clear_mid_move_to_ik_hook"):
            m.clear_mid_move_to_ik_hook()

        scene = m.scene
        all_env_ids = torch.arange(scene.num_envs, device=device, dtype=torch.long)
        mp_was_enabled = getattr(m, "enable_motion_planning", False)
        for dir_name in DIR_NAMES:
            # Save full scene state so object stays in gripper for each direction.
            snap = scene.get_state()

            d_w = _base_xy_to_world(pipeline, DIR_BASE_VEC[dir_name])
            tgt_p_np = ee_orig_p + d_w * float(delta_m)
            tgt_p_t = torch.tensor(tgt_p_np, dtype=torch.float32, device=device).view(1, 3)

            # Use CuRobo for smooth velocity-limited motion so object stays in gripper.
            m.enable_motion_planning = True
            try:
                m.move_to_motion_planning(tgt_p_t, ee_orig_q_t, gripper_open=False)
            finally:
                m.enable_motion_planning = mp_was_enabled

            if hasattr(m, "wait"):
                m.wait(gripper_open=False, steps=10)
            _flush_rtx_camera_readback(m)
            renders[dir_name] = np.asarray(pipeline.get_camera_data(env_id=0)["rgb"], dtype=np.uint8).copy()
            px = _fingertip_pixel_env(pipeline, 0)
            if px is not None:
                tip_goal_px[dir_name] = px
            print(f"    [Q5] captured {dir_name}", flush=True)

            # Restore scene state — pass explicit env_ids tensor (not slice) to avoid .to() error.
            scene.reset_to(snap, env_ids=all_env_ids)
            m.sim.step()
            m.scene.update(m.sim.get_physics_dt())

    finally:
        if hook is not None and hasattr(m, "set_post_apply_actions_hook"):
            m.set_post_apply_actions_hook(hook, reset_index=True)
        if mid_hook is not None and hasattr(m, "set_mid_move_to_ik_hook"):
            m.set_mid_move_to_ik_hook(mid_hook)

    correct_di = int(rng.integers(0, 4))
    correct_name = DIR_NAMES[correct_di]
    ref_rgb, anchor_px, tip_world = _capture_env0_arrow_frame(pipeline)
    seq = int(getattr(pipeline, "_fd_emit_seq", 0))
    setattr(pipeline, "_fd_emit_seq", seq + 1)
    query_rgb = _draw_motion_arrow_on_rgb(
        pipeline, ref_rgb, correct_name, anchor_px=anchor_px, tip_world=tip_world,
        motion_delta_m=delta_m, goal_px=tip_goal_px.get(correct_name),
    )

    order = rng.permutation(4)
    option_panels, correct_label = _build_fd_option_panels(
        renders, order, DIR_NAMES, correct_di, panel_w, panel_h,
        fallback_rgb=fallback_rgb,
    )
    gallery = _compose_fd_gallery(query_rgb, option_panels, panel_w=panel_w, panel_h=panel_h)
    vlm_images = [query_rgb] + option_panels

    out_img = pipeline.output_dir / f"forward_dynamics_panels_{seq:04d}.png"

    td = (task_description or "").strip()
    prompt = _build_fd_prompt(td)

    try:
        raw = pipeline._query_vlm(vlm_images, prompt, use_history=False)
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Q5 inline VLM failed: {e}", flush=True)
        cv2.imwrite(str(out_img), cv2.cvtColor(gallery, cv2.COLOR_RGB2BGR))
        _maybe_save_fd_debug(
            pipeline, seq=seq, ref_rgb=ref_rgb, query_rgb=query_rgb,
            gt_rgb=renders[correct_name], correct_label=correct_label, correct_name=correct_name,
            panel_w=panel_w, panel_h=panel_h,
        )
        return

    pred = _parse_mcq_abcd(raw) or "?"
    ok = pred == correct_label
    try:
        from benchmark.pipeline.questions.qa_overlay import stamp_qa
        _fd_ann = stamp_qa(
            gallery, "Which panel matches arrow direction?",
            correct_label + f"({correct_name})", pred, ok=ok,
        )
        cv2.imwrite(str(out_img), cv2.cvtColor(_fd_ann, cv2.COLOR_RGB2BGR))
    except Exception:
        cv2.imwrite(str(out_img), cv2.cvtColor(gallery, cv2.COLOR_RGB2BGR))
    _maybe_save_fd_debug(
        pipeline, seq=seq, ref_rgb=ref_rgb, query_rgb=query_rgb,
        gt_rgb=renders[correct_name], correct_label=correct_label, correct_name=correct_name,
        panel_w=panel_w, panel_h=panel_h, pred=pred, ok=ok,
    )
    entry: Dict[str, Any] = {
        "question_type": "forward_dynamics",
        "emit_index": int(seq),
        "floating": True,
        "inline": True,
        "task_description": td or None,
        "ground_truth_note": "panel matching EE motion direction indicated by arrow on top frame",
        "correct_motion": correct_name,
        "correct_option": correct_label,
        "pred_option": pred,
        "vlm_matches_gt": ok,
        "delta_m": float(delta_m),
        "open_gripper_after_move": False,
        "raw_response": raw,
        "timestamp": time.time(),
    }
    pipeline.question_history.append(entry)
    print(
        f"    [INFO] Q5 inline: motion={correct_name}, VLM={pred} GT={correct_label} -> {'ok' if ok else 'mismatch'}",
        flush=True,
    )


def _run_batched_five_env(
    pipeline: Any,
    rng: np.random.Generator,
    task_description: Optional[str],
    *,
    delta_m: float = 0.15,
    settle_steps: int = 5,
    wait_steps: int = 0,
    panel_h: int = 240,
    panel_w: int = 360,
) -> None:
    """5-env batched Q5: env0=hold, envs 1-4=cardinal directions.

    If fewer than 4 panels are informative after round 1, broadcast env0 and
    retry with 45°-rotated diagonal directions (round 2).  All captured panels
    are pooled; the 4 most visually distinct are selected for the MCQ.
    """
    from benchmark.pipeline.questions.forward_dynamics.utils import rgb_is_informative as _inf  # noqa: PLC0415

    m = pipeline.manip
    device = m.sim.device
    robot = m.robot
    obj = m.object_prim
    env_origins = m.scene.env_origins.to(device)

    _flush_rtx_camera_readback(m)
    if not _inf(pipeline.get_camera_data(env_id=0)["rgb"]):
        print("    [INFO] Q5-5env: skip (RGB not informative)", flush=True)
        return

    def _broadcast_and_run(dir_names: List[str], dir_vecs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Broadcast env0 → envs 1-4, run IK in each direction, capture renders."""
        n_dirs = len(dir_names)
        q9_ids = torch.tensor(list(range(1, n_dirs + 1)), device=device, dtype=torch.long)

        jp0 = robot.data.joint_pos[0:1].clone()
        jv0 = robot.data.joint_vel[0:1].clone()
        robot.write_joint_state_to_sim(jp0.expand(n_dirs, -1), jv0.expand(n_dirs, -1), env_ids=q9_ids)
        robot.set_joint_position_target(
            jp0[:, m.robot_entity_cfg.joint_ids].expand(n_dirs, -1),
            joint_ids=m.robot_entity_cfg.joint_ids, env_ids=q9_ids,
        )
        obj_state0 = obj.data.root_state_w[0:1]
        obj_local = obj_state0[:, :3] - env_origins[0:1]
        obj_poses = torch.zeros(n_dirs, 7, device=device, dtype=torch.float32)
        obj_poses[:, :3] = env_origins[q9_ids] + obj_local.expand(n_dirs, -1)
        obj_poses[:, 3:7] = obj_state0[:, 3:7].expand(n_dirs, -1)
        obj.write_root_pose_to_sim(obj_poses, env_ids=q9_ids)
        obj.write_root_com_velocity_to_sim(obj_state0[:, 7:].expand(n_dirs, -1), env_ids=q9_ids)
        m.scene.write_data_to_sim()

        hold_jp = robot.data.joint_pos[0:1].expand(m.scene.num_envs, -1)
        from isaaclab.utils.math import subtract_frame_transforms as _sft  # noqa: PLC0415
        ik_ctrl = m.diff_ik_controller_overlay
        B = m.scene.num_envs
        joint_ids = m.robot_entity_cfg.joint_ids
        body_ids = m.robot_entity_cfg.body_ids
        ee_jacobi_idx = m.ee_jacobi_idx

        ee_pose_w0 = m.robot.data.body_state_w[0, body_ids[0], 0:7]
        ee_local_pos = ee_pose_w0[:3] - env_origins[0]
        ee_goals_pos = (env_origins + ee_local_pos.unsqueeze(0)).clone()
        ee_goals_quat = ee_pose_w0[3:7].unsqueeze(0).expand(B, -1).clone()

        for env_idx, dn in enumerate(dir_names):
            q9_env = env_idx + 1
            q = m.robot.data.root_state_w[q9_env, 3:7].detach().cpu().numpy().astype(np.float64)
            rm = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
            d_w = rm @ np.asarray(dir_vecs[dn], dtype=np.float64).reshape(3)
            n = float(np.linalg.norm(d_w))
            if n > 1e-9:
                d_w = d_w / n
            ee_goals_pos[q9_env] = (
                env_origins[q9_env]
                + ee_local_pos
                + torch.tensor(d_w * float(delta_m), dtype=torch.float32, device=device)
            )

        q9_mask = torch.zeros(B, dtype=torch.bool, device=device)
        q9_mask[1:n_dirs + 1] = True
        hold_arm = hold_jp[:, joint_ids].clone()

        _render_ctx = m.render_off()
        _render_ctx.__enter__()
        try:
            for _ in range(settle_steps):
                m.apply_actions(hold_jp[:, joint_ids], gripper_open=False)
            ik_ctrl.reset()
            for _ in range(80):
                rs_w = m.robot.data.root_state_w[:, 0:7]
                es_w = m.robot.data.body_state_w[:, body_ids[0], 0:7]
                ep_b, eq_b = _sft(rs_w[:, :3], rs_w[:, 3:7], es_w[:, :3], es_w[:, 3:7])
                gp_b, gq_b = _sft(rs_w[:, :3], rs_w[:, 3:7], ee_goals_pos, ee_goals_quat)
                ik_ctrl.set_command(torch.cat([gp_b, gq_b], dim=1))
                jac = m.robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, joint_ids]
                jp_now = m.robot.data.joint_pos[:, joint_ids]
                jd = ik_ctrl.compute(ep_b, eq_b, jac, jp_now)
                delta_j = (jd - jp_now).clamp(-0.02, 0.02)
                full_jp = jp_now + delta_j
                full_jp[0] = hold_arm[0]
                m.apply_actions(full_jp, gripper_open=False)
            if wait_steps > 0:
                m.wait(gripper_open=False, steps=wait_steps)
        finally:
            _render_ctx.__exit__(None, None, None)

        from benchmark.pipeline.sim_render_sync import sync_after_render_off_block

        sync_after_render_off_block(m, gripper_open=False, fabric_steps=4)
        motion_env_ids = {dn: env_idx + 1 for env_idx, dn in enumerate(dir_names)}
        tip_goal_px = _capture_motion_goal_px_map(
            pipeline, dir_names, motion_env_ids=motion_env_ids, ref_env_id=0,
        )
        renders: Dict[str, np.ndarray] = {}
        for env_idx, dn in enumerate(dir_names):
            renders[dn] = np.asarray(
                pipeline.get_camera_data(env_id=env_idx + 1)["rgb"], dtype=np.uint8
            ).copy()

        # Re-sync clones back to env0 state
        jp0_now = robot.data.joint_pos[0:1].clone()
        jv0_now = robot.data.joint_vel[0:1].clone()
        obj_s0 = obj.data.root_state_w[0:1]
        obj_local_now = obj_s0[:, :3] - env_origins[0:1]
        op_now = torch.zeros(n_dirs, 7, device=device, dtype=torch.float32)
        op_now[:, :3] = env_origins[q9_ids] + obj_local_now.expand(n_dirs, -1)
        op_now[:, 3:7] = obj_s0[:, 3:7].expand(n_dirs, -1)
        obj.write_root_pose_to_sim(op_now, env_ids=q9_ids)
        obj.write_root_com_velocity_to_sim(obj_s0[:, 7:].expand(n_dirs, -1), env_ids=q9_ids)
        robot.write_joint_state_to_sim(jp0_now.expand(n_dirs, -1), jv0_now.expand(n_dirs, -1), env_ids=q9_ids)
        m.scene.write_data_to_sim()
        return renders, tip_goal_px

    post_hook = getattr(m, "_post_apply_actions_hook", None)
    mid_hook = getattr(m, "_mid_move_to_ik_hook", None)
    if hasattr(m, "clear_post_apply_actions_hook"):
        m.clear_post_apply_actions_hook()
    if hasattr(m, "clear_mid_move_to_ik_hook"):
        m.clear_mid_move_to_ik_hook()

    tip_goal_px: Dict[str, np.ndarray] = {}
    try:
        renders, tip_goal_px = _broadcast_and_run(DIR_NAMES, DIR_BASE_VEC)
        print(f"    [Q5-5env] round-1 captured {len(renders)} cardinal dirs", flush=True)

        informative_count = sum(1 for v in renders.values() if _inf(v))
        if informative_count < 4:
            print(f"    [Q5-5env] only {informative_count}/4 informative, retrying with 45° diagonals", flush=True)
            renders2, tip_goal_px2 = _broadcast_and_run(DIR_NAMES_DIAG, DIR_BASE_VEC_DIAG)
            renders.update(renders2)
            tip_goal_px.update(tip_goal_px2)
            print(f"    [Q5-5env] round-2 added {len(renders2)} diagonal dirs (pool={len(renders)})", flush=True)
    finally:
        if post_hook is not None and hasattr(m, "set_post_apply_actions_hook"):
            m.set_post_apply_actions_hook(post_hook, reset_index=True)
        if mid_hook is not None and hasattr(m, "set_mid_move_to_ik_hook"):
            m.set_mid_move_to_ik_hook(mid_hook)

    if len(renders) < 2:
        print("    [Q5-5env] too few panels, skipping VLM", flush=True)
        return

    # Pick correct direction (cardinal first, diagonal if not available)
    correct_name = DIR_NAMES[int(rng.integers(0, len(DIR_NAMES)))]
    if correct_name not in renders:
        correct_name = next(iter(renders))

    def _thumb(rgb: np.ndarray) -> np.ndarray:
        return cv2.resize(np.asarray(rgb, dtype=np.float32), (160, 120))

    thumbs = {d: _thumb(v) for d, v in renders.items()}

    # Greedy select 4 most visually distinct, GT always kept
    TARGET = 4
    selected: List[str] = [correct_name]
    candidates = [d for d in renders if d != correct_name]
    while len(selected) < TARGET and candidates:
        best = max(candidates, key=lambda d: min(
            float(np.mean(np.abs(thumbs[d] - thumbs[s]))) for s in selected))
        selected.append(best)
        candidates.remove(best)

    n_opts = len(selected)
    if n_opts < 2:
        print("    [Q5-5env] fewer than 2 distinct panels, skipping VLM", flush=True)
        return

    ref_rgb, anchor_px, tip_world = _capture_env0_arrow_frame(pipeline)
    seq = int(getattr(pipeline, "_fd_emit_seq", 0))
    setattr(pipeline, "_fd_emit_seq", seq + 1)
    query_rgb = _draw_motion_arrow_on_rgb(
        pipeline, ref_rgb, correct_name,
        dir_vec=DIR_BASE_VEC.get(correct_name, DIR_BASE_VEC_DIAG.get(correct_name)),
        anchor_px=anchor_px, tip_world=tip_world,
        motion_delta_m=delta_m, goal_px=tip_goal_px.get(correct_name),
    )

    rng.shuffle(sel_arr := np.array(selected))
    selected_shuffled: List[str] = list(sel_arr)
    option_panels: List[np.ndarray] = []
    correct_label = "?"
    for i, dn in enumerate(selected_shuffled):
        sm = _letterbox_resize_rgb(renders[dn], panel_w, panel_h)
        letter = _PANEL_LETTERS[i]
        _draw_panel_letter(sm, letter)
        if dn == correct_name:
            correct_label = letter
        option_panels.append(sm)

    gallery = _compose_fd_gallery(query_rgb, option_panels, panel_w=panel_w, panel_h=panel_h)
    vlm_images = [query_rgb] + option_panels

    out_img = pipeline.output_dir / f"forward_dynamics_panels_{seq:04d}.png"

    td = (task_description or "").strip()
    prompt = _build_fd_prompt(td, n_options=n_opts)

    try:
        raw = pipeline._query_vlm(vlm_images, prompt, use_history=False)  # noqa: SLF001
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Q5-5env VLM failed: {e}", flush=True)
        cv2.imwrite(str(out_img), cv2.cvtColor(gallery, cv2.COLOR_RGB2BGR))
        _maybe_save_fd_debug(
            pipeline, seq=seq, ref_rgb=ref_rgb, query_rgb=query_rgb,
            gt_rgb=renders[correct_name], correct_label=correct_label, correct_name=correct_name,
            panel_w=panel_w, panel_h=panel_h,
        )
        return

    pred = _parse_mcq_abcd(raw) or "?"
    ok = pred == correct_label
    try:
        from benchmark.pipeline.questions.qa_overlay import stamp_qa
        _fd_ann = stamp_qa(
            gallery, "Which panel matches arrow direction?",
            correct_label + f"({correct_name})", pred, ok=ok,
        )
        cv2.imwrite(str(out_img), cv2.cvtColor(_fd_ann, cv2.COLOR_RGB2BGR))
    except Exception:
        cv2.imwrite(str(out_img), cv2.cvtColor(gallery, cv2.COLOR_RGB2BGR))
    _maybe_save_fd_debug(
        pipeline, seq=seq, ref_rgb=ref_rgb, query_rgb=query_rgb,
        gt_rgb=renders[correct_name], correct_label=correct_label, correct_name=correct_name,
        panel_w=panel_w, panel_h=panel_h, pred=pred, ok=ok,
    )

    entry: Dict[str, Any] = {
        "question_type": "forward_dynamics",
        "emit_index": int(seq),
        "floating": True,
        "batched": True,
        "five_env_mode": True,
        "task_description": td or None,
        "correct_motion": correct_name,
        "correct_option": correct_label,
        "pred_option": pred,
        "vlm_matches_gt": ok,
        "delta_m": float(delta_m),
        "n_dirs_captured": len(renders),
        "n_options": int(n_opts),
        "kept_directions": selected_shuffled,
        "raw_response": raw,
        "timestamp": time.time(),
    }
    pipeline.question_history.append(entry)
    print(
        f"    [INFO] Q5-5env: motion={correct_name} opts={n_opts} VLM={pred} GT={correct_label} -> {'ok' if ok else 'mismatch'}",
        flush=True,
    )


def run_batched_forward_dynamics(
    pipeline: Any,
    rng: Optional[np.random.Generator] = None,
    task_description: Optional[str] = None,
    *,
    delta_m: float = 0.15,
    settle_steps: int = 5,
    wait_steps: int = 0,
    panel_h: int = 240,
    panel_w: int = 360,
) -> None:
    """5-env batched Q5: env 0 holds, envs 1-4 each run one cardinal direction.

    If fewer than 4 panels are informative, retries with diagonal directions.
    """
    rng = rng or np.random.default_rng()
    m = pipeline.manip
    if m is None or m.scene.num_envs != 5:
        print(f"    [INFO] Q5 batched: skip (need num_envs 5, got {getattr(m and m.scene, 'num_envs', None)})", flush=True)
        return

    _run_batched_five_env(pipeline, rng, task_description,
                          delta_m=delta_m, settle_steps=settle_steps,
                          wait_steps=wait_steps, panel_h=panel_h, panel_w=panel_w)

