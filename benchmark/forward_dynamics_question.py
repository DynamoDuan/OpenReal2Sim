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

Then we render the camera and ask the VLM:

- The **top** image is the original frame with a **yellow arrow** (projected from the EE)
  showing the queried instantaneous motion direction.
- The **bottom** row shows four outcomes labeled **A–D** (shuffled mapping to the four moves).
- **Question:** which letter matches the view after moving in the arrow direction?

Ground truth is the panel whose motion matches the arrow, not PDDL.

**Four-env batched mode (``scene.num_envs == 4``):** envs **0–3** each run one axis-aligned nudge
in one batched ``move_to_ik_overlay`` so ``step()`` is shared.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple, cast

import cv2
import numpy as np
import torch
from isaaclab.utils.math import combine_frame_transforms, subtract_frame_transforms
from scipy.spatial.transform import Rotation

from benchmark.forward_dynamics_validate import print_q9_validation_report, validate_q9_composite_vs_run_refs
from benchmark.forward_dynamics_utils import rgb_is_informative as _rgb_is_informative  # noqa: F401 (re-exported as local alias)

DIR_NAMES: List[str] = ["forward", "backward", "left", "right"]
# Horizontal unit directions in **robot base** frame (+Z is up; motion is in XY).
DIR_BASE_VEC: Dict[str, np.ndarray] = {
    "forward": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "backward": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
    "left": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "right": np.array([0.0, -1.0, 0.0], dtype=np.float64),
}


def _letterbox_resize_rgb(
    rgb: np.ndarray,
    out_w: int,
    out_h: int,
    *,
    fill: Tuple[int, int, int] = (28, 28, 32),
) -> np.ndarray:
    """Fit ``rgb`` inside ``out_w``x``out_h`` preserving aspect ratio (no stretch)."""
    img = np.asarray(rgb, dtype=np.uint8)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.shape[-1] == 4:
        img = img[:, :, :3]
    h, w = int(img.shape[0]), int(img.shape[1])
    ow, oh = max(1, int(out_w)), max(1, int(out_h))
    scale = min(ow / float(w), oh / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.full((oh, ow, 3), fill, dtype=np.uint8)
    y0, x0 = (oh - nh) // 2, (ow - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = resized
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
            print("    [WARN] Q9 weld: panda_hand not found in stage", flush=True)
            return None

        # Object prim path from PhysX view (env 0)
        try:
            obj_path = str(m.object_prim.root_physx_view.prim_paths[0])
        except Exception:
            obj_path = None
        if not obj_path:
            print("    [WARN] Q9 weld: object prim path not found", flush=True)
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
        print(f"    [INFO] Q9 weld: {gripper_path} ← {obj_path}  rel_dist={dist:.3f}m", flush=True)
        return joint_path

    except Exception as exc:
        import traceback  # noqa: PLC0415
        print(f"    [WARN] Q9 weld create failed: {exc}", flush=True)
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
        print(f"    [WARN] Q9 weld remove: {exc}", flush=True)


def _flush_rtx_camera_readback(m: Any) -> None:
    """GPU / Replicator sync before reading camera.data.

    sim.step() (not sim.render()) is used because only step() runs the full pipeline:
    physx.simulate → physx.fetch_results → Fabric PhysX→USD sync → _app.update() → RTX.
    sim.render() alone skips the Fabric sync so articulation and rigid-body USD world
    transforms stay stale and dynamic objects appear invisible in RTX output.
    """
    try:
        cam = getattr(m, "camera", None)
        if cam is not None and hasattr(cam, "_is_outdated"):
            cam._is_outdated.fill_(True)  # noqa: SLF001
        m.scene.write_data_to_sim()
        sim = m.sim
        # Use step() (physics + Fabric sync + render) not just render(); 4 steps is enough.
        for _ in range(4):
            if hasattr(sim, "step"):
                sim.step()
            elif hasattr(sim, "render"):
                sim.render()
        dt = float(getattr(m, "task_dt", getattr(m, "sim_dt", 0.01)))
        if hasattr(m, "scene") and hasattr(m.scene, "update"):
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
        pass


def _parse_mcq_abcd(response: str) -> Optional[str]:
    m = re.search(r"Answer:\s*([A-Da-d])", response, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\b([A-Da-d])\b", response)
    if m2 and m2.group(1).upper() in "ABCD":
        return m2.group(1).upper()
    return None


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


def _draw_motion_arrow_on_rgb(
    pipeline: Any,
    rgb: np.ndarray,
    dir_name: str,
    arrow_len_m: float = 0.07,
) -> np.ndarray:
    """Draw a yellow arrow on a copy of ``rgb`` from EE toward EE + dir_world * scale."""
    img = np.asarray(rgb, dtype=np.uint8).copy()
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    h, w = img.shape[:2]
    ee_p, _ = pipeline.get_ee_pose()
    ee_p = np.asarray(ee_p, dtype=np.float64).reshape(3)
    d_w = _base_xy_to_world(pipeline, DIR_BASE_VEC[dir_name])
    uv0 = _project_world_to_uv(pipeline, ee_p)
    uv1 = _project_world_to_uv(pipeline, ee_p + d_w * float(arrow_len_m))
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if uv0 is not None and uv1 is not None:
        u0 = int(np.clip(uv0[0], 0, w - 1))
        v0 = int(np.clip(uv0[1], 0, h - 1))
        u1 = int(np.clip(uv1[0], 0, w - 1))
        v1 = int(np.clip(uv1[1], 0, h - 1))
        cv2.arrowedLine(bgr, (u0, v0), (u1, v1), (0, 255, 255), 4, tipLength=0.25)
    else:
        cv2.putText(bgr, f"arrow:{dir_name}", (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    cv2.putText(bgr, "EE motion (horizontal, base frame)", (12, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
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
    interpretation for a counterfactual Q9 roll-out.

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
    """Re-couple the grasped object to the EE in every env instance (batched Q9)."""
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
        print(f"    [WARN] Q9 batched: capped env write B={B} < scene.num_envs={m.scene.num_envs}", flush=True)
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
    raise RuntimeError(f"Q9: could not resolve robot articulation key; articulations={list(m.scene._articulations)!r}")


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
) -> Tuple[np.ndarray, Dict[str, Any]]:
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
    st = _deep_clone_scene_state(m.scene.get_state(is_relative=False))
    return rgb, st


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
    _, cur_state = _rollout_q9_nudge_and_release(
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
    delta_m: float = 0.055,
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
    """Core Q9 VLM emit given a physics snapshot ``snap`` on the sim device.

    ``pipeline`` must expose: ``manip``, ``robot``, ``camera``, ``get_camera_data``,
    ``get_ee_pose``, ``output_dir``, ``question_history``, ``_query_vlm``,
    ``_world_to_camera`` — typically BenchmarkPipeline.
    """
    m = pipeline.manip
    if m is None:
        return

    if require_informative_rgb and not _rgb_is_informative(pipeline.get_camera_data(env_id=0)["rgb"]):
        print("    [INFO] Q9 forward dynamics: skip (RGB not informative after replay prime)")
        return

    b_env = int(m.scene.num_envs)
    if b_env not in (1, 4):
        print(f"    [INFO] Q9 forward dynamics: skip (scene.num_envs={b_env}; need 1 or 4)")
        return

    _flush_rtx_camera_readback(m)
    ref_rgb = np.asarray(pipeline.get_camera_data(env_id=0)["rgb"], dtype=np.uint8).copy()

    correct_di = int(rng.integers(0, 4))
    correct_name = DIR_NAMES[correct_di]

    use_multi = b_env == 4
    align_eff = bool(align_distractors_to_main_release) and (not use_multi)

    main_release_state: Optional[Dict[str, Any]] = None
    robot_key_for_log = ""
    hook = getattr(m, "_post_apply_actions_hook", None)
    try:
        m.clear_post_apply_actions_hook()
        renders: Dict[str, np.ndarray] = {}

        if use_multi:
            print("    [INFO] Q9: batched four-env roll-outs (env0=forward … env3=right)", flush=True)
            renders, robot_key_for_log = _rollout_q9_batched_four_clone_envs(
                pipeline, snap, delta_m=delta_m, ik_steps=ik_steps,
                obj_pos_in_ee=np.zeros(3), obj_quat_in_ee=np.array([1., 0., 0., 0.]),
                open_gripper_after_move=open_gripper_after_move, post_release_steps=post_release_steps,
            )
        else:
            robot_key = _scene_robot_articulation_key(m)
            robot_key_for_log = robot_key
            try:
                main_rgb, main_release_state = _rollout_q9_nudge_and_release(
                    pipeline, snap, correct_name, delta_m=delta_m, ik_steps=ik_steps,
                    open_gripper_after_move=open_gripper_after_move, post_release_steps=post_release_steps,
                )
                renders[correct_name] = main_rgb
            except Exception as e:  # noqa: BLE001
                print(f"    [WARN] Q9 main roll-out '{correct_name}': {e}")
                renders[correct_name] = ref_rgb.copy()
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
                        rgb_only, _ = _rollout_q9_nudge_and_release(
                            pipeline, snap, name, delta_m=delta_m, ik_steps=ik_steps,
                            open_gripper_after_move=open_gripper_after_move, post_release_steps=post_release_steps,
                        )
                        renders[name] = rgb_only
                except Exception as e:  # noqa: BLE001
                    print(f"    [WARN] Q9 distractor render '{name}': {e}")
                    renders[name] = ref_rgb.copy()
    finally:
        if hook is not None:
            m.set_post_apply_actions_hook(hook, reset_index=True)

    if use_multi:
        try:
            _broadcast_env0_to_clones(m, settle_steps=2)
            print("    [INFO] Q9 exit: clones re-synced from env 0.", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"    [WARN] Q9 exit broadcast failed (env 0 intact): {e}", flush=True)
    else:
        _restore_to_snap(m, snap)

    if align_eff and open_gripper_after_move and main_release_state is not None:
        print(f"    [INFO] Q9: distractor panels use main post-release world + per-direction robot (robot_key={robot_key_for_log!r})")

    seq = int(getattr(pipeline, "_fd_emit_seq", 0))
    setattr(pipeline, "_fd_emit_seq", seq + 1)
    query_rgb = _draw_motion_arrow_on_rgb(pipeline, ref_rgb, correct_name)

    order = rng.permutation(4)
    letters = ["A", "B", "C", "D"]
    row_panels = []
    correct_label = "?"
    for p in range(4):
        di = int(order[p])
        dname = DIR_NAMES[di]
        sm = _letterbox_resize_rgb(renders[dname], panel_w, panel_h)
        lab = letters[p]
        if di == correct_di:
            correct_label = lab
        cv2.putText(sm, f"Panel {lab}", (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 100), 2)
        row_panels.append(sm)
    bottom = np.hstack(row_panels)
    tw = bottom.shape[1]
    th_top = max(int(panel_h * 1.2), 160)
    composite = np.vstack([_letterbox_resize_rgb(query_rgb, tw, th_top), bottom])

    _vd = validate_q9_composite_vs_run_refs(composite, pipeline.output_dir)
    print_q9_validation_report(_vd)
    if _vd.get("warn") and use_multi:
        print(
            "    [HINT] Multi-env RTX panel check failed. Re-run Launcher 2 with --single-env-serial "
            "for correct robot/object in camera RGB.",
            flush=True,
        )

    td = (task_description or "").strip()
    lead = f"**Pick-and-place instruction:** {td}\n\n" if td else ""
    release_note = (
        "Then the gripper **opens** (releases the object) and physics settles briefly before the photo.\n"
        if open_gripper_after_move else ""
    )
    sync_note = (
        "**Panel construction:** For **three** of the four bottom images, the **object and the rest "
        "of the scene** are taken from the **true outcome** of moving in the **arrow** direction and "
        "then releasing. The **robot arm** in those three reflects one of the **other** horizontal "
        "moves. **One** bottom image is the fully self-consistent render for its column's move.\n"
        if align_eff and open_gripper_after_move and main_release_state is not None else ""
    )
    prompt = (
        lead
        + "**Forward dynamics:** From one grasped state, imagine a small **horizontal** "
        "end-effector motion in the robot base XY plane.\n"
        "The **top** image is the current view with a **yellow arrow**: it shows the direction "
        "the gripper will move **next** (forward = +base X, backward = −base X, left = +base Y, "
        "right = −base Y).\n"
        + release_note + sync_note
        + "The **bottom** row has four images **A–D** (left to right). Each column corresponds to "
        "**one** of the four axis-aligned moves from the **same** initial grasped state.\n\n"
        "Which panel (A, B, C, or D) matches the view **after** moving in the arrow direction?\n"
        "Reply with a single letter after the word Answer:\n\nAnswer:"
    )

    try:
        raw = pipeline._query_vlm(composite, prompt)
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Q9 VLM failed: {e}")
        return

    pred = _parse_mcq_abcd(raw) or "?"
    ok = pred == correct_label
    out_img = pipeline.output_dir / f"forward_dynamics_panels_{seq:04d}.png"
    try:
        cv2.imwrite(str(out_img), cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))
    except Exception:
        pass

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
        "multi_env_batched": bool(use_multi),
        "scene_num_envs": int(b_env),
        "host_env_not_reset_to": bool(use_multi),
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
    print(f"    [INFO] Q9: motion={correct_name}, VLM={pred} GT={correct_label} -> {'ok' if ok else 'mismatch'}")


def run_forward_dynamics_question(
    pipeline: Any,
    rng: Optional[np.random.Generator] = None,
    task_description: Optional[str] = None,
    *,
    delta_m: float = 0.055,
    ik_steps: int = 100,
    panel_h: int = 240,
    panel_w: int = 360,
    open_gripper_after_move: bool = True,
    post_release_steps: int = 45,
    align_distractors_to_main_release: bool = True,
    merge_settle_steps: int = 14,
) -> None:
    """Emit one floating Q9 VLM question from the current sim state.

    With ``scene.num_envs == 4`` uses one batched roll-out; with B==1 uses four serial roll-outs.
    """
    rng = rng or np.random.default_rng()
    m = pipeline.manip
    if m is None:
        print("    [INFO] Q9 forward dynamics: skip (no manip)")
        return
    if not _rgb_is_informative(pipeline.get_camera_data(env_id=0)["rgb"]):
        print("    [INFO] Q9 forward dynamics: skip (current RGB not informative)")
        return
    b_env = int(m.scene.num_envs)
    if b_env not in (1, 4):
        print(f"    [INFO] Q9 forward dynamics: skip (scene.num_envs={b_env}; need 1 or 4)")
        return
    if b_env >= 4:
        try:
            _broadcast_env0_to_clones(m, settle_steps=2)
        except Exception as e:  # noqa: BLE001
            print(f"    [WARN] Q9 pre-rollout broadcast failed: {e}", flush=True)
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
    """Return a ``set_mid_move_to_ik_hook``-compatible callback that fires Q9 inline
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
        print(f"  [Q9] approach hook: T={T}, will fire at steps {chosen}", flush=True)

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
            print(f"  [Q9] skip step {step_idx}: object {dist:.3f}m from EE", flush=True)
            return
        state["fired"] += 1
        print(f"  [Q9] approach hook firing ({state['fired']}/{n_fires}) at step {step_idx}", flush=True)
        q9_rng = np.random.default_rng()
        m = pipeline.manip
        if m is not None and m.scene.num_envs >= 5:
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
    """Inline Q9: move arm in 4 directions from live-grasped state, capture, then move back.

    Call right after manip.inference() (post-grasp-lift) while the gripper has live physics
    contact with the object. No checkpoint restore, no sticking — the arm genuinely holds
    the object throughout via contact forces.

    For each direction: move EE by delta_m → flush RTX → capture RGB → move EE back.
    """
    rng = rng or np.random.default_rng()
    m = pipeline.manip
    if m is None:
        print("    [INFO] Q9 inline: skip (no manip)", flush=True)
        return

    # Let contact forces settle before capturing or moving.
    if hasattr(m, "wait"):
        m.wait(gripper_open=False, steps=20)

    _flush_rtx_camera_readback(m)
    if not _rgb_is_informative(pipeline.get_camera_data(env_id=0)["rgb"]):
        print("    [INFO] Q9 inline: skip (current RGB not informative)", flush=True)
        return

    ref_rgb = np.asarray(pipeline.get_camera_data(env_id=0)["rgb"], dtype=np.uint8).copy()
    ee_orig_p_raw, ee_orig_q_raw = pipeline.get_ee_pose()
    ee_orig_p = np.asarray(ee_orig_p_raw, dtype=np.float64).reshape(3)
    ee_orig_q = np.asarray(ee_orig_q_raw, dtype=np.float64).reshape(4)
    device = m.sim.device
    ee_orig_p_t = torch.tensor(ee_orig_p, dtype=torch.float32, device=device).view(1, 3)
    ee_orig_q_t = torch.tensor(ee_orig_q, dtype=torch.float32, device=device).view(1, 4)

    hook = getattr(m, "_post_apply_actions_hook", None)
    mid_hook = getattr(m, "_mid_move_to_ik_hook", None)
    renders: Dict[str, np.ndarray] = {}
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
            print(f"    [Q9] captured {dir_name}", flush=True)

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
    seq = int(getattr(pipeline, "_fd_emit_seq", 0))
    setattr(pipeline, "_fd_emit_seq", seq + 1)
    query_rgb = _draw_motion_arrow_on_rgb(pipeline, ref_rgb, correct_name)

    order = rng.permutation(4)
    letters = ["A", "B", "C", "D"]
    row_panels: List[np.ndarray] = []
    correct_label = "?"
    for p in range(4):
        di = int(order[p])
        dname = DIR_NAMES[di]
        sm = _letterbox_resize_rgb(renders[dname], panel_w, panel_h)
        lab = letters[p]
        if di == correct_di:
            correct_label = lab
        cv2.putText(sm, f"Panel {lab}", (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 100), 2)
        row_panels.append(sm)
    bottom = np.hstack(row_panels)
    tw = bottom.shape[1]
    th_top = max(int(panel_h * 1.2), 160)
    composite = np.vstack([_letterbox_resize_rgb(query_rgb, tw, th_top), bottom])

    out_img = pipeline.output_dir / f"forward_dynamics_panels_{seq:04d}.png"
    try:
        cv2.imwrite(str(out_img), cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))
    except Exception:
        pass

    td = (task_description or "").strip()
    lead = f"**Pick-and-place instruction:** {td}\n\n" if td else ""
    prompt = (
        lead
        + "**Forward dynamics:** From one grasped state, imagine a small **horizontal** "
        "end-effector motion in the robot base XY plane.\n"
        "The **top** image is the current view with a **yellow arrow**: it shows the direction "
        "the gripper will move **next** (forward = +base X, backward = −base X, left = +base Y, "
        "right = −base Y).\n"
        "The **bottom** row has four images **A–D** (left to right). Each column corresponds to "
        "**one** of the four axis-aligned moves from the **same** initial grasped state.\n\n"
        "Which panel (A, B, C, or D) matches the view **after** moving in the arrow direction?\n"
        "Reply with a single letter after the word Answer:\n\nAnswer:"
    )

    try:
        raw = pipeline._query_vlm(composite, prompt)
    except Exception as e:  # noqa: BLE001
        print(f"    [WARN] Q9 inline VLM failed: {e}", flush=True)
        return

    pred = _parse_mcq_abcd(raw) or "?"
    ok = pred == correct_label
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
        f"    [INFO] Q9 inline: motion={correct_name}, VLM={pred} GT={correct_label} -> {'ok' if ok else 'mismatch'}",
        flush=True,
    )


def run_batched_forward_dynamics(
    pipeline: Any,
    rng: Optional[np.random.Generator] = None,
    task_description: Optional[str] = None,
    *,
    delta_m: float = 0.06,
    settle_steps: int = 20,
    wait_steps: int = 10,
    panel_h: int = 240,
    panel_w: int = 360,
) -> None:
    """5-env batched Q9: env 0 holds, envs 1-4 each run one direction via CuRobo + capture.

    Broadcast env 0 state → envs 1-4 via direct tensor writes (no reset_to).
    Settle physics to establish contact forces, then run CuRobo trajectories in parallel.
    """
    rng = rng or np.random.default_rng()
    m = pipeline.manip
    if m is None or m.scene.num_envs < 5:
        print("    [INFO] Q9 batched: skip (need num_envs>=5)", flush=True)
        return

    _flush_rtx_camera_readback(m)
    if not _rgb_is_informative(pipeline.get_camera_data(env_id=0)["rgb"]):
        print("    [INFO] Q9 batched: skip (RGB not informative)", flush=True)
        return

    device = m.sim.device
    q9_env_ids = torch.tensor([1, 2, 3, 4], device=device, dtype=torch.long)

    # --- Broadcast env 0 state → envs 1-4 ---
    robot = m.robot
    obj = m.object_prim

    # Robot: full joint state (all joints including gripper)
    jp0_full = robot.data.joint_pos[0:1].clone()   # [1, all_J]
    jv0_full = robot.data.joint_vel[0:1].clone()   # [1, all_J]
    jp_broadcast = jp0_full.expand(4, -1)
    jv_broadcast = jv0_full.expand(4, -1)
    robot.write_joint_state_to_sim(jp_broadcast, jv_broadcast, env_ids=q9_env_ids)
    robot.set_joint_position_target(
        jp0_full[:, m.robot_entity_cfg.joint_ids].expand(4, -1),
        joint_ids=m.robot_entity_cfg.joint_ids,
        env_ids=q9_env_ids,
    )

    # Object: convert env 0 world pose → env-local pose, then re-express in each q9 env's world frame
    env_origins = m.scene.env_origins.to(device)  # [B, 3]
    obj_state0 = obj.data.root_state_w[0:1]        # [1, 13] world frame
    obj_local_pos = obj_state0[:, :3] - env_origins[0:1]  # [1, 3] offset from env 0 origin
    obj_quat = obj_state0[:, 3:7]                  # [1, 4]
    obj_vel  = obj_state0[:, 7:]                   # [1, 6]
    # Build per-q9-env world poses
    q9_obj_poses = torch.zeros(4, 7, device=device, dtype=torch.float32)
    q9_obj_poses[:, :3] = env_origins[q9_env_ids] + obj_local_pos.expand(4, -1)
    q9_obj_poses[:, 3:7] = obj_quat.expand(4, -1)
    obj.write_root_pose_to_sim(q9_obj_poses, env_ids=q9_env_ids)
    obj.write_root_com_velocity_to_sim(obj_vel.expand(4, -1), env_ids=q9_env_ids)
    m.scene.write_data_to_sim()

    # Hold joint positions for env 0 throughout Q9
    hold_jp_full = robot.data.joint_pos[0:1].expand(m.scene.num_envs, -1)  # [5, all_joints]

    # Settle: let PhysX establish contact forces in cloned envs
    print(f"    [Q9 batched] settling {settle_steps} steps...", flush=True)
    for _ in range(settle_steps):
        m.apply_actions(hold_jp_full[:, m.robot_entity_cfg.joint_ids], gripper_open=False)

    # --- Reference frame for arrow drawing ---
    ref_rgb = np.asarray(pipeline.get_camera_data(env_id=0)["rgb"], dtype=np.uint8).copy()
    ee_orig_p_raw, ee_orig_q_raw = pipeline.get_ee_pose()
    ee_orig_p = np.asarray(ee_orig_p_raw, dtype=np.float64).reshape(3)

    # --- Save/restore hooks ---
    post_hook = getattr(m, "_post_apply_actions_hook", None)
    mid_hook  = getattr(m, "_mid_move_to_ik_hook", None)
    if hasattr(m, "clear_post_apply_actions_hook"):
        m.clear_post_apply_actions_hook()
    if hasattr(m, "clear_mid_move_to_ik_hook"):
        m.clear_mid_move_to_ik_hook()

    # Pre-compute current EE pose (world frame) for goal construction
    from isaaclab.utils.math import subtract_frame_transforms as _sft  # noqa: PLC0415
    ik_ctrl = m.diff_ik_controller_overlay
    B = m.scene.num_envs
    joint_ids = m.robot_entity_cfg.joint_ids
    body_ids = m.robot_entity_cfg.body_ids
    ee_jacobi_idx = m.ee_jacobi_idx

    ee_pose_w0 = m.robot.data.body_state_w[0, body_ids[0], 0:7]  # [7] env 0 world EE pose
    ee_pos_w0  = ee_pose_w0[:3].clone()     # world-frame EE pos for env 0
    ee_quat_w0 = ee_pose_w0[3:7].clone()   # world-frame EE quat (same across envs)

    # EE position relative to env 0's world origin (same local position for all cloned envs)
    env_origins_dev = m.scene.env_origins.to(device)  # [B, 3]
    ee_local_pos = ee_pos_w0 - env_origins_dev[0]     # [3] env-local EE position

    # Per-env hold goals: each env's EE is at (env_origins[env_id] + ee_local_pos)
    ee_goals_world_pos  = (env_origins_dev + ee_local_pos.unsqueeze(0)).clone()  # [B, 3]
    ee_goals_world_quat = ee_quat_w0.unsqueeze(0).expand(B, -1).clone()          # [B, 4]

    ik_steps = 100
    max_delta_rad = 0.005  # clamp per step to prevent velocity impulse

    renders: Dict[str, np.ndarray] = {}
    try:
        for env_idx, dir_name in enumerate(DIR_NAMES):
            q9_env = env_idx + 1  # env 1-4

            d_w = _base_xy_to_world(pipeline, DIR_BASE_VEC[dir_name])
            # Target EE world position for env q9_env:
            # = env q9_env's world origin + (env-local EE pos + delta)
            tgt_p_w = (env_origins_dev[q9_env] + ee_local_pos
                       + torch.tensor(d_w * float(delta_m), dtype=torch.float32, device=device)
                       )  # [3] world-frame EE target for env q9_env

            # Set per-env goal: only env q9_env gets a new target
            ee_goals_world_pos_t = ee_goals_world_pos.clone()
            ee_goals_world_pos_t[q9_env] = tgt_p_w

            # Run clamped DiffIK to move env q9_env toward target; others hold
            hold_arm = hold_jp_full[:, joint_ids].clone()  # [B, J]
            ik_ctrl.reset()
            for step_i in range(ik_steps):
                # Recompute robot-base–relative goal each step (accounts for robot root offset)
                root_state_w = m.robot.data.root_state_w[:, 0:7]  # [B, 7]
                ee_state_w   = m.robot.data.body_state_w[:, body_ids[0], 0:7]  # [B, 7]
                ee_pos_b, ee_quat_b = _sft(
                    root_state_w[:, :3], root_state_w[:, 3:7],
                    ee_state_w[:, :3],  ee_state_w[:, 3:7],
                )
                # Re-express world-frame goal in robot-base frame
                goal_pos_b, goal_quat_b = _sft(
                    root_state_w[:, :3], root_state_w[:, 3:7],
                    ee_goals_world_pos_t, ee_goals_world_quat,
                )
                ee_goals = torch.cat([goal_pos_b, goal_quat_b], dim=1)  # [B, 7]
                ik_ctrl.set_command(ee_goals)

                jacobian = m.robot.root_physx_view.get_jacobians()[
                    :, ee_jacobi_idx, :, joint_ids
                ]
                joint_pos = m.robot.data.joint_pos[:, joint_ids]
                joint_des = ik_ctrl.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)  # [B, J]

                # Clamp delta for env q9_env to prevent impulse; other envs hold
                delta = joint_des - joint_pos
                delta[q9_env] = delta[q9_env].clamp(-max_delta_rad, max_delta_rad)
                full_jp = joint_pos + delta
                for ei in range(B):
                    if ei != q9_env:
                        full_jp[ei] = hold_arm[ei]
                m.apply_actions(full_jp, gripper_open=False)

            print(f"    [Q9 batched] {dir_name}: done {ik_steps} IK steps", flush=True)

            if wait_steps > 0:
                m.wait(gripper_open=False, steps=wait_steps)

            _flush_rtx_camera_readback(m)
            renders[dir_name] = np.asarray(
                pipeline.get_camera_data(env_id=q9_env)["rgb"], dtype=np.uint8
            ).copy()
            print(f"    [Q9 batched] captured {dir_name} (env {q9_env})", flush=True)

            # Reset this env back to cloned state (env-offset-corrected object pose)
            reset_env_id = torch.tensor([q9_env], device=device, dtype=torch.long)
            obj_reset_pose = q9_obj_poses[env_idx:env_idx+1]  # [1, 7] correct world pose for this env
            obj.write_root_pose_to_sim(obj_reset_pose, env_ids=reset_env_id)
            obj.write_root_com_velocity_to_sim(torch.zeros(1, 6, device=device), env_ids=reset_env_id)
            robot.write_joint_state_to_sim(jp0_full, jv0_full, env_ids=reset_env_id)
            m.scene.write_data_to_sim()

    finally:
        if post_hook is not None and hasattr(m, "set_post_apply_actions_hook"):
            m.set_post_apply_actions_hook(post_hook, reset_index=True)
        if mid_hook is not None and hasattr(m, "set_mid_move_to_ik_hook"):
            m.set_mid_move_to_ik_hook(mid_hook)

    if len(renders) < 4:
        print(f"    [Q9 batched] only {len(renders)}/4 dirs captured, skipping VLM", flush=True)
        return

    # --- Build composite + VLM query (same as inline) ---
    correct_di   = int(rng.integers(0, 4))
    correct_name = DIR_NAMES[correct_di]
    seq          = int(getattr(pipeline, "_fd_emit_seq", 0))
    setattr(pipeline, "_fd_emit_seq", seq + 1)
    query_rgb    = _draw_motion_arrow_on_rgb(pipeline, ref_rgb, correct_name)

    order = rng.permutation(4)
    letters = ["A", "B", "C", "D"]
    row_panels: List[np.ndarray] = []
    correct_label = "?"
    for p in range(4):
        di    = int(order[p])
        dname = DIR_NAMES[di]
        sm    = _letterbox_resize_rgb(renders[dname], panel_w, panel_h)
        lab   = letters[p]
        if di == correct_di:
            correct_label = lab
        cv2.putText(sm, f"Panel {lab}", (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 100), 2)
        row_panels.append(sm)
    bottom    = np.hstack(row_panels)
    tw        = bottom.shape[1]
    th_top    = max(int(panel_h * 1.2), 160)
    composite = np.vstack([_letterbox_resize_rgb(query_rgb, tw, th_top), bottom])

    out_img = pipeline.output_dir / f"forward_dynamics_panels_{seq:04d}.png"
    try:
        cv2.imwrite(str(out_img), cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))
    except Exception:
        pass

    td     = (task_description or "").strip()
    lead   = f"**Pick-and-place instruction:** {td}\n\n" if td else ""
    prompt = (
        lead
        + "**Forward dynamics:** From one grasped state, imagine a small **horizontal** "
        "end-effector motion in the robot base XY plane.\n"
        "The **top** image is the current view with a **yellow arrow**: it shows the direction "
        "the gripper will move **next** (forward = +base X, backward = −base X, left = +base Y, "
        "right = −base Y).\n"
        "The **bottom** row has four images **A–D** (left to right). Each column corresponds to "
        "**one** of the four axis-aligned moves from the **same** initial grasped state.\n\n"
        "Which panel (A, B, C, or D) matches the view **after** moving in the arrow direction?\n"
        "Reply with a single letter after the word Answer:\n\nAnswer:"
    )

    try:
        raw = pipeline._query_vlm(composite, prompt)
    except Exception as e:
        print(f"    [WARN] Q9 batched VLM failed: {e}", flush=True)
        return

    pred = _parse_mcq_abcd(raw) or "?"
    ok   = pred == correct_label
    entry: Dict[str, Any] = {
        "question_type": "forward_dynamics",
        "emit_index": int(seq),
        "floating": True,
        "batched": True,
        "task_description": td or None,
        "ground_truth_note": "panel matching EE motion direction indicated by arrow on top frame",
        "correct_motion": correct_name,
        "correct_option": correct_label,
        "pred_option": pred,
        "vlm_matches_gt": ok,
        "delta_m": float(delta_m),
        "raw_response": raw,
        "timestamp": time.time(),
    }
    pipeline.question_history.append(entry)
    print(
        f"    [INFO] Q9 batched: motion={correct_name}, VLM={pred} GT={correct_label} -> {'ok' if ok else 'mismatch'}",
        flush=True,
    )
