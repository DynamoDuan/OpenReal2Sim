"""
Closed-loop placement: settle → VLM (neighbor grid only) → short IK → optional floating VQA.

See plan in project docs / benchmark ``question_registry`` — no VLM calls inside IK substeps.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import torch

from benchmark.pipeline.execution.grid import (
    clamp_move,
    goal_region_tiles,
    legal_moves,
    parse_planner_json_fields,
    parse_tile,
    pixel_to_tile,
    tile_center_pixel,
)
from benchmark.pipeline.execution.holding import verifier_holding as _verifier_holding


@dataclass
class ClosedLoopConfig:
    grid_n: int = 8
    connectivity: int = 4  # 2D grid: 4-neighbor only (no diagonals)
    planar_xy_only: bool = True  # neighbor steps: move in table XY, keep carry height
    max_steps: int = 12
    settle_steps: int = 15
    move_wait_steps: int = 6
    wait_after_putdown_steps: int = 10
    wait_after_release_steps: int = 10
    final_static_steps: int = 10
    release_extra_clearance: float = 0.03
    placement_mode: str = "ee_com_xy_ground"
    place_direction: str = "right"
    min_steps_before_release: int = 2
    task_description: str = ""
    # Floating VQA at each settle (not in IK, not PHASE 2 batch)
    floating_at_settle: bool = True
    spatial_at_settle: bool = True
    point_labeling_at_settle: bool = True
    action_recognition_at_settle: bool = True
    action_recognition_debug: bool = False
    action_recognition_axis_experiment: bool = False
    forward_dynamics_at_settle: bool = True
    forward_dynamics_first_settle_only: bool = False
    task_completion_at_settle: bool = True  # Q7 floating at settle (off only if floating_at_settle=False)
    wrist_rotation: bool = False             # ask VLM whether to rotate wrist each step
    wrist_rotation_deg: float = 45.0         # rotation increment per step (degrees)


def _rotate_quat_around_approach(quat_wxyz: np.ndarray, delta_deg: float) -> np.ndarray:
    """Rotate EE quaternion by delta_deg around its local Z axis (finger extension / approach axis).
    CW when viewed from above = negative delta."""
    from scipy.spatial.transform import Rotation as ScipyR
    w, x, y, z = quat_wxyz
    rot = ScipyR.from_quat([x, y, z, w])
    approach_axis = rot.as_matrix()[:, 2]
    delta_rot = ScipyR.from_rotvec(np.deg2rad(delta_deg) * approach_axis)
    xyzw = (delta_rot * rot).as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float32)


def _parse_rotation_decision(response: str):
    """Return 'CW', 'CCW', or 'no' from VLM JSON response."""
    import json, re
    raw = (response or "").strip()
    if "```" in raw:
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
        raw = re.sub(r"\s*```\s*$", "", raw, flags=re.MULTILINE)
    try:
        v = json.loads(raw).get("rotation", "no")
        if isinstance(v, str):
            v = v.strip().upper()
            if v in ("CW", "CCW"):
                return v
    except Exception:
        pass
    raw_up = raw.upper()
    if "CCW" in raw_up or "COUNTER" in raw_up:
        return "CCW"
    if "CW" in raw_up or "CLOCKWISE" in raw_up:
        return "CW"
    return "no"


def draw_grid_overlay(
    image: np.ndarray,
    grid_n: int = 10,
    current_tile: Optional[str] = None,
    highlight_tiles: Optional[Iterable[str]] = None,
    goal_tiles: Optional[Set[str]] = None,
) -> np.ndarray:
    """Draw N×N grid; highlight current (yellow), legal neighbors (green), goal region (cyan tint)."""
    from benchmark.pipeline.execution.grid import col_row_labels

    h, w = image.shape[:2]
    annotated = image.copy()
    cols, _rows = col_row_labels(grid_n)



    for i in range(1, grid_n):
        x = i * w // grid_n
        cv2.line(annotated, (x, 0), (x, h), (200, 200, 200), 1)
        y = i * h // grid_n
        cv2.line(annotated, (0, y), (w, y), (200, 200, 200), 1)

    # Column labels
    for i in range(0, grid_n):
        x = i * w // grid_n + w // (2 * grid_n)
        cv2.putText(
            annotated, cols[i], (x - 5, h - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1,
        )

    hi = set(highlight_tiles or [])
    if current_tile:
        hi.add(current_tile)

    for t in hi:
        try:
            c, r = parse_tile(t, grid_n)
        except ValueError:
            continue
        x1 = c * w // grid_n
        x2 = (c + 1) * w // grid_n
        y1 = r * h // grid_n
        y2 = (r + 1) * h // grid_n
        color = (0, 255, 255) if t == current_tile else (0, 255, 0)
        thick = 3 if t == current_tile else 2
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thick)
        cx, cy = tile_center_pixel(c, r, w, h, grid_n)
        cv2.putText(
            annotated, t, (int(cx) - 14, int(cy) + 7),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
        )

    return annotated


def _world_ground_to_pixel(
    pipeline: Any,
    world_xy: np.ndarray,
    ground_z: float,
) -> Optional[Tuple[float, float]]:
    """Project a ground-plane world XY point to image (u, v)."""
    try:
        pt = np.array(
            [float(world_xy[0]), float(world_xy[1]), float(ground_z)],
            dtype=np.float64,
        )
        fc = pipeline._world_to_camera(pt)  # noqa: SLF001
        if fc[2] >= -1e-6:
            return None
        fx = pipeline.camera.data.intrinsic_matrices[0, 0, 0].item()
        fy = pipeline.camera.data.intrinsic_matrices[0, 1, 1].item()
        cx = pipeline.camera.data.intrinsic_matrices[0, 0, 2].item()
        cy = pipeline.camera.data.intrinsic_matrices[0, 1, 2].item()
        u = fx * (fc[0] / (-fc[2])) + cx
        v = cy - fy * (fc[1] / (-fc[2]))
        return float(u), float(v)
    except Exception:  # noqa: BLE001
        return None


def _current_com_ground_uv(
    pipeline: Any,
    obj_initial: Optional[np.ndarray],
) -> Optional[Tuple[float, float]]:
    try:
        obj_com = pipeline.object_prim.data.root_com_pos_w[0, :3].detach().cpu().numpy()
        ground_z = float(obj_initial[2]) if obj_initial is not None else float(obj_com[2])
        return _world_ground_to_pixel(pipeline, obj_com[:2], ground_z)
    except Exception:  # noqa: BLE001
        return None


def _draw_com_alignment_overlay(
    image: np.ndarray,
    pipeline: Any,
    obj_initial: Optional[np.ndarray],
    *,
    target_uv: Optional[Tuple[float, float]] = None,
    target_uv_list: Optional[List[Tuple[float, float]]] = None,
    legend: bool = True,
) -> np.ndarray:
    """
    Mark object COM on the ground plane (green) and target COM pixel(s) (orange).
    Draw a yellow guide line when a single target is given.
    """
    out = image.copy()
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    cur_uv = _current_com_ground_uv(pipeline, obj_initial)
    if cur_uv is not None:
        cu, cv = int(round(cur_uv[0])), int(round(cur_uv[1]))
        cu = int(np.clip(cu, 0, w - 1))
        cv = int(np.clip(cv, 0, h - 1))
        cv2.circle(out, (cu, cv), 11, (0, 255, 0), 2, lineType=cv2.LINE_AA)
        cv2.circle(out, (cu, cv), 4, (0, 255, 0), -1, lineType=cv2.LINE_AA)
        cv2.putText(
            out, "COM now", (min(cu + 12, w - 70), max(cv - 10, 14)),
            font, 0.45, (0, 255, 0), 1, cv2.LINE_AA,
        )
    else:
        cu = cv = None

    targets: List[Tuple[float, float]] = []
    if target_uv is not None:
        targets.append(target_uv)
    if target_uv_list:
        targets.extend(target_uv_list)

    for i, tuv in enumerate(targets):
        tu, tv = int(round(tuv[0])), int(round(tuv[1]))
        tu = int(np.clip(tu, 0, w - 1))
        tv = int(np.clip(tv, 0, h - 1))
        cv2.circle(out, (tu, tv), 11, (0, 140, 255), 2, lineType=cv2.LINE_AA)
        cv2.circle(out, (tu, tv), 4, (0, 140, 255), -1, lineType=cv2.LINE_AA)
        if len(targets) == 1:
            cv2.putText(
                out, "COM goal", (min(tu + 12, w - 80), min(tv + 18, h - 6)),
                font, 0.45, (0, 140, 255), 1, cv2.LINE_AA,
            )
            if cu is not None:
                cv2.line(out, (cu, cv), (tu, tv), (0, 255, 255), 1, cv2.LINE_AA)
                mid_x = int((cu + tu) / 2)
                mid_y = int((cv + tv) / 2)
                cv2.putText(
                    out, "align COM", (mid_x, max(mid_y - 6, 12)),
                    font, 0.42, (0, 255, 255), 1, cv2.LINE_AA,
                )

    if legend and cur_uv is not None:
        cv2.putText(
            out, "Align green COM now -> orange COM goal",
            (8, 18), font, 0.42, (255, 255, 255), 1, cv2.LINE_AA,
        )

    return out


def _parse_release_decision(response: str) -> bool:
    """Extract release decision from VLM JSON or prose response."""
    import json
    import re

    raw = (response or "").strip()
    # Strip markdown fences
    if "```" in raw:
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
        raw = re.sub(r"\s*```\s*$", "", raw, flags=re.MULTILINE)
    try:
        data = json.loads(raw)
        v = data.get("release")
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.strip().lower() in ("true", "yes", "1")
    except Exception:
        pass
    # Fallback: regex on raw text
    if re.search(r'"release"\s*:\s*true', raw, re.I):
        return True
    if re.search(r'\byes\b', raw, re.I) and "release" in raw.lower():
        return True
    return False


def _sample_tile_keypoints(
    tile: str,
    rgb_shape: Tuple[int, int, int],
    depth_2d: np.ndarray,
    grid_n: int,
    num_samples: int = 5,
) -> List[Tuple[int, int, float]]:
    """Sample candidate pixels inside a tile. Returns list of (y, x, depth)."""
    from benchmark.pipeline.execution.grid import col_row_labels
    h, w = rgb_shape[0], rgb_shape[1]
    cols, rows = col_row_labels(grid_n)
    col_idx, row_idx = cols.index(tile[0]), rows.index(tile[1:] if len(tile) > 2 else tile[1])
    x_min, x_max = col_idx * w // grid_n, (col_idx + 1) * w // grid_n
    y_min, y_max = row_idx * h // grid_n, (row_idx + 1) * h // grid_n

    valid = []
    for y in range(y_min, y_max):
        for x in range(x_min, x_max):
            d = float(depth_2d[y, x]) if 0 <= y < depth_2d.shape[0] and 0 <= x < depth_2d.shape[1] else 0.0
            if np.isfinite(d) and d > 0.1:
                valid.append((y, x, d))

    if not valid:
        cy, cx = (y_min + y_max) // 2, (x_min + x_max) // 2
        return [(cy, cx, 0.6)]

    rng = np.random.default_rng(42)
    idxs = rng.choice(len(valid), size=min(num_samples, len(valid)), replace=False)
    return [valid[i] for i in sorted(idxs)]


_KP_COLORS = [
    (0,   80, 255),   # red   (BGR)
    (0,  200,  50),   # green
    (255, 80,   0),   # blue
    (0,  220, 220),   # yellow
]

def _annotate_tile_keypoints(
    image: np.ndarray,
    candidates: List[Tuple[int, int, float]],
) -> np.ndarray:
    """Draw Q[i] colored dots on image for tile keypoint candidates."""
    annotated = image.copy()
    for i, (y, x, _) in enumerate(candidates):
        color = _KP_COLORS[i % len(_KP_COLORS)]
        cv2.circle(annotated, (int(x), int(y)), 7, color, -1)
        cv2.circle(annotated, (int(x), int(y)), 7, (255, 255, 255), 1)
    return annotated


def _verifier_place_success(
    pipeline: Any,
    obj_initial: np.ndarray,
    place_direction: str,
    margin_initial: float = 0.05,
    margin_table: float = 0.03,
) -> Tuple[bool, Dict[str, Any]]:
    from benchmark.pipeline.questions.direction_verdict import (
        compute_four_predicates,
        pddl_success_for_instruction,
        resolve_table_center_from_pipeline_image_center,
        resolve_table_center_world,
    )

    obj_final = pipeline.get_object_pose()[:3]
    tcw = resolve_table_center_world(pipeline.scene)
    if tcw is None:
        tcw = resolve_table_center_from_pipeline_image_center(pipeline)
    preds, details = compute_four_predicates(
        obj_final, obj_initial, tcw, margin_initial, margin_table,
    )
    ok = pddl_success_for_instruction(place_direction, preds)
    return ok, {
        "predicates": preds,
        "details": details,
        "object_com_final": obj_final.tolist(),
    }


def _tile_to_gripper_goal_world(
    pipeline: Any,
    tile: str,
    waypoint_answer: Dict,
    grid_n: int,
    depth_2d: np.ndarray,
    rgb_shape: Tuple[int, int, ...],
    override_pixel: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Map tile (or override pixel) → function-point world goal → gripper target."""
    h, w = rgb_shape[0], rgb_shape[1]
    if override_pixel is not None:
        tx_i, ty_i = int(np.clip(override_pixel[0], 0, w - 1)), int(np.clip(override_pixel[1], 0, h - 1))
    else:
        col, row = parse_tile(tile, grid_n)
        tx, ty = tile_center_pixel(col, row, w, h, grid_n)
        tx_i, ty_i = int(np.clip(tx, 0, w - 1)), int(np.clip(ty, 0, h - 1))

    def _median_depth(px: int, py: int, radius: int = 3) -> float | None:
        x0, x1 = max(0, px - radius), min(w, px + radius + 1)
        y0, y1 = max(0, py - radius), min(h, py + radius + 1)
        patch = depth_2d[y0:y1, x0:x1]
        valid = patch[np.isfinite(patch) & (patch > 1e-4)]
        if valid.size == 0:
            return None
        return float(np.median(valid))

    target_depth = _median_depth(tx_i, ty_i) or 0.6
    target_pixel = np.array([tx_i, ty_i], dtype=np.float32)
    target_point_cam = pipeline._deproject_pixel_to_3d(target_pixel, target_depth)
    target_point_3d = pipeline._camera_to_world(target_point_cam)
    target_point_3d_raw = target_point_3d.copy()

    use_2d_alignment = bool(waypoint_answer.get("enable_2d_alignment", True))
    if use_2d_alignment and pipeline.function_point_3d is not None:
        cam_origin = pipeline.camera.data.pos_w[0].cpu().numpy()
        ray_point_cam = pipeline._deproject_pixel_to_3d(target_pixel, 1.0)
        ray_point_world = pipeline._camera_to_world(ray_point_cam)
        ray_dir = ray_point_world - cam_origin
        z_plane = float(pipeline.function_point_3d[2])
        if abs(ray_dir[2]) > 1e-6:
            t_hit = (z_plane - cam_origin[2]) / ray_dir[2]
            if t_hit > 0:
                target_point_3d = cam_origin + t_hit * ray_dir

    placement_mode = str(waypoint_answer.get("placement_mode", "ee_com_xy_ground")).lower()
    offset_pos = pipeline.grasp_offset  # ee - fp (or ee - com in COM mode)
    if placement_mode == "ee_com_xy_ground":
        # COM mode: gripper_target[XY] = target_XY + (ee - obj_com)[XY]
        # grasp_offset was recorded as ee_pos - obj_com in record_com_offset()
        gripper_target = np.array(target_point_3d_raw, dtype=np.float64)
        gripper_target[0] = target_point_3d_raw[0] + float(offset_pos[0])
        gripper_target[1] = target_point_3d_raw[1] + float(offset_pos[1])
    elif pipeline.function_point_3d is not None:
        obj_com_now = pipeline.object_prim.data.root_com_pos_w[0, :3].detach().cpu().numpy()
        ground_point_world = np.array(target_point_3d_raw, dtype=np.float64)
        func_to_obj = obj_com_now - np.array(pipeline.function_point_3d, dtype=np.float64)
        obj_com_goal = np.array(obj_com_now, dtype=np.float64)
        obj_com_goal[0] = ground_point_world[0]
        obj_com_goal[1] = ground_point_world[1]
        target_point_3d = obj_com_goal - func_to_obj
        gripper_target = np.array(target_point_3d, dtype=np.float64) + np.array(offset_pos, dtype=np.float64)
    else:
        gripper_target = np.array(target_point_3d, dtype=np.float64) + np.array(offset_pos, dtype=np.float64)

    target_ground_z = float(target_point_3d_raw[2])
    grasp_clearance_z = float(max(offset_pos[2], 0.0))
    extra = float(waypoint_answer.get("release_extra_clearance", 0.03))
    gripper_target[2] = target_ground_z + grasp_clearance_z + extra
    return gripper_target


def run_closed_loop_placement(
    pipeline: Any,
    waypoint_answer: Dict,
    task_description: str,
    obj_initial: np.ndarray,
    config: Optional[ClosedLoopConfig] = None,
    pre_snap: Optional[Any] = None,
) -> bool:
    """
    Execute neighbor-only closed-loop placement after grasp + function-point calibration.

    ``waypoint_answer`` should contain function keypoint metadata (from placement round 2 or default).
    ``pre_snap`` is an optional SettleSnapshot captured just before the closed-loop starts
    (e.g. right after the grasp lift). It seeds prev_snap so that step-0 can emit an AR question.
    """
    cfg = config or ClosedLoopConfig()
    grid_n = int(cfg.grid_n)
    manip = pipeline.manip
    if manip is None:
        print("  [ERROR] closed_loop: no manip")
        return False
    if pipeline.grasp_offset is None:
        print("  [ERROR] closed_loop: missing grasp offset")
        return False

    goal_tiles = goal_region_tiles(cfg.place_direction, grid_n)
    device = pipeline.sim.device
    ee_pos, ee_quat = pipeline.get_ee_pose()
    ee_quat_current = torch.tensor(ee_quat, dtype=torch.float32, device=device).unsqueeze(0)

    camera_data = pipeline.get_camera_data()
    rgb = camera_data["rgb"]
    depth = camera_data["depth"]
    depth_2d = depth.squeeze(-1) if depth.ndim == 3 else depth
    h, w = depth_2d.shape

    # Initialize current tile: project (obj_com_x, obj_com_y, ground_z) to camera.
    # Use the live object COM for XY (works in both COM mode and function-point mode),
    # and obj_initial[2] for Z so the tile is consistent with how tile moves are
    # computed (all target positions are at surface level).
    try:
        _obj_com_w = pipeline.object_prim.data.root_com_pos_w[0, :3].detach().cpu().numpy()
        _ground_z = float(obj_initial[2]) if obj_initial is not None else float(_obj_com_w[2])
        _fp_ground = np.array([_obj_com_w[0], _obj_com_w[1], _ground_z], dtype=np.float64)
        _func_cam = pipeline._world_to_camera(_fp_ground)
        fx = pipeline.camera.data.intrinsic_matrices[0, 0, 0].item()
        fy = pipeline.camera.data.intrinsic_matrices[0, 1, 1].item()
        cx = pipeline.camera.data.intrinsic_matrices[0, 0, 2].item()
        cy = pipeline.camera.data.intrinsic_matrices[0, 1, 2].item()
        if _func_cam[2] < -1e-6:
            u = fx * (_func_cam[0] / (-_func_cam[2])) + cx
            v = cy - fy * (_func_cam[1] / (-_func_cam[2]))
            current_tile = pixel_to_tile(u, v, w, h, grid_n)
        else:
            current_tile = pixel_to_tile(w / 2, h / 2, w, h, grid_n)
    except Exception:
        current_tile = pixel_to_tile(w / 2, h / 2, w, h, grid_n)

    print(f"[ClosedLoop] start_tile={current_tile} grid={grid_n}x{grid_n} max_steps={cfg.max_steps}")

    from benchmark.pipeline.questions.forward_dynamics.question import (
        _object_pose_in_ee_frame,
        _stick_object_to_current_ee,
    )

    def _settle(steps: int, gripper_open: bool = False) -> None:
        # Suppress RTX during bulk settle; finish with one rendered hold step so
        # PhysX body_state_w and the camera framebuffer refer to the same instant.
        from benchmark.pipeline.sim_render_sync import flush_settle_camera

        n = max(1, int(steps))
        if n > 1:
            with manip.render_off():
                manip.wait(gripper_open=gripper_open, steps=n - 1)
        manip.wait(gripper_open=gripper_open, steps=1)
        flush_settle_camera(manip)

    def _move_world(goal_world: np.ndarray, tag: str, gripper_open: bool = False, wait_steps: int = 12) -> bool:
        b_pose = manip.num_envs
        goal_t = torch.from_numpy(goal_world.astype(np.float32)).unsqueeze(0).to(device)
        # goal_world is in env 0's world frame. Re-express it in each env's world frame
        # by adding (env_origins[i] - env_origins[0]); otherwise envs 1-4 receive a goal
        # several meters outside their workspace and CuRobo correctly fails them.
        env_origins = manip.scene.env_origins.to(device)  # [B, 3]
        goal_t_b = goal_t.expand(b_pose, -1).contiguous().clone()  # [B, 3]
        goal_t_b = goal_t_b + (env_origins - env_origins[0:1])
        ee_quat_b = ee_quat_current.expand(b_pose, -1).contiguous()
        print(f"  [CLOSED_LOOP MOVE] {tag}: {goal_world[:3]}")

        couple_while_moving = (not gripper_open) and _verifier_holding(pipeline, object_com_initial=obj_initial)
        obj_pos_in_ee = obj_quat_in_ee = None
        if couple_while_moving:
            obj_pos_in_ee, obj_quat_in_ee = _object_pose_in_ee_frame(pipeline, manip)

            def _couple_hook(_m, _step, _pos, _quat, _grip):
                _stick_object_to_current_ee(pipeline, manip, obj_pos_in_ee, obj_quat_in_ee)

            manip.set_mid_move_to_ik_hook(_couple_hook)

        try:
            # No VLM call consumes RGB during the CuRobo trajectory or the
            # post-move settle; suppress per-step render here. The next
            # iteration's start-of-step settle renders fresh frames for Q's.
            with manip.render_off():
                res = manip.move_to(goal_t_b, ee_quat_b, gripper_open=gripper_open)
                if isinstance(res, tuple) and len(res) == 2:
                    _, success = res
                    if not bool(success[0]):  # only env 0 matters
                        return False
                _settle(wait_steps, gripper_open=gripper_open)
        finally:
            if couple_while_moving:
                manip.clear_mid_move_to_ik_hook()
                if obj_pos_in_ee is not None:
                    _stick_object_to_current_ee(pipeline, manip, obj_pos_in_ee, obj_quat_in_ee)

        if couple_while_moving and not _verifier_holding(pipeline, object_com_initial=obj_initial):
            print(f"  [ERROR] lost grasp after {tag}")
            return False
        return True

    from benchmark.pipeline.schedule.at_settle import SettleSnapshot, capture_settle_snapshot

    grasping_snap: Optional[SettleSnapshot] = getattr(pipeline, "grasping_snap", None)
    prev_snap: Optional[SettleSnapshot] = pre_snap  # post-grasp seed (gap-2 fallback at step 0)
    step_log: List[Dict] = []
    released = False
    wrist_rotated = False  # only rotate once per episode

    import time as _time
    _step_t0 = _time.perf_counter()
    for step_idx in range(cfg.max_steps):
        _phase_start = _time.perf_counter()
        _settle(cfg.settle_steps, gripper_open=released)
        _settle_dt = _time.perf_counter() - _phase_start
        # Atomic snapshot (sync render + rgb + EE + tip + uv) before floating Q's.
        cur_snap = capture_settle_snapshot(pipeline)
        print(f"  [PHASE_TIME] CL step {step_idx} settle={_settle_dt:.2f}s "
              f"cum={_time.perf_counter()-_step_t0:.2f}s", flush=True)

        if pipeline.temporal_order_vqa_enabled:
            if step_idx == 0:
                pipeline.capture_temporal_order_frame("action_mid_1")
            pipeline.capture_temporal_order_frame(f"settle_{step_idx}")

        ar_emitted = False
        if cfg.floating_at_settle:
            from benchmark.pipeline.schedule.at_settle import (
                FloatingAtSettleContext,
                run_ar_from_snaps,
                run_floating_at_settle,
            )

            # Q4 step -1: grasping → first closed-loop settle (before other floating Q's).
            if cfg.action_recognition_at_settle and step_idx == 0 and grasping_snap is not None:
                import time as _time

                _t0 = _time.perf_counter()
                ar_emitted = run_ar_from_snaps(
                    pipeline,
                    grasping_snap,
                    cur_snap,
                    move_phase="grasping",
                    step_idx=0,
                    pair_gap_substeps=1,
                    debug=cfg.action_recognition_debug,
                    axis_experiment=(
                        cfg.action_recognition_axis_experiment or cfg.action_recognition_debug
                    ),
                )
                if not ar_emitted and prev_snap is not None:
                    print("    [INFO] Q4 grasping gap-1 skipped, trying post_grasp gap-2")
                    ar_emitted = run_ar_from_snaps(
                        pipeline,
                        prev_snap,
                        cur_snap,
                        move_phase="post_grasp",
                        step_idx=0,
                        pair_gap_substeps=2,
                        debug=cfg.action_recognition_debug,
                        axis_experiment=(
                            cfg.action_recognition_axis_experiment or cfg.action_recognition_debug
                        ),
                    )
                print(
                    f"    [PHASE_TIME]   action_recognition(Q4 step-1)="
                    f"{_time.perf_counter() - _t0:.2f}s",
                    flush=True,
                )

            # Q7 GT: grasped → in_progress; otherwise verifier (drop / release)
            q7_gt = "in_progress"
            if cfg.floating_at_settle and cfg.task_completion_at_settle:
                if not _verifier_holding(pipeline, object_com_initial=obj_initial):
                    _ok_q7, _ = _verifier_place_success(pipeline, obj_initial, cfg.place_direction)
                    q7_gt = "complete_success" if _ok_q7 else "complete_failure"

            run_floating_at_settle(
                pipeline,
                FloatingAtSettleContext(
                    step_idx=step_idx,
                    phase=f"closed_loop_settle_{step_idx}",
                    task_description=task_description or cfg.task_description,
                    spatial=cfg.spatial_at_settle,
                    point_labeling=cfg.point_labeling_at_settle,
                    action_recognition=False,
                    action_recognition_debug=cfg.action_recognition_debug,
                    action_recognition_axis_experiment=(
                        cfg.action_recognition_axis_experiment
                        or cfg.action_recognition_debug
                    ),
                    after_snap=cur_snap,
                    forward_dynamics=cfg.forward_dynamics_at_settle,
                    forward_dynamics_only_first=cfg.forward_dynamics_first_settle_only,
                    point_labeling_while_holding=True,
                    task_completion=cfg.floating_at_settle and cfg.task_completion_at_settle,
                    task_completion_gt=q7_gt,
                ),
                point_labeling_rng=np.random.default_rng(43 + step_idx),
                forward_dynamics_rng=np.random.default_rng(46 + step_idx),
            )
        _floating_dt = _time.perf_counter() - _phase_start - _settle_dt
        print(f"  [PHASE_TIME] CL step {step_idx} floating-Qs={_floating_dt:.2f}s", flush=True)
        pre_move_snap = cur_snap
        prev_snap = pre_move_snap

        if released or not _verifier_holding(pipeline, object_com_initial=obj_initial):
            reason = "released" if released else "dropped"
            print(f"  [ClosedLoop step {step_idx}] Object {reason} — running verifier")
            _settle(cfg.wait_after_release_steps, gripper_open=True)
            ok_place, ver = _verifier_place_success(pipeline, obj_initial, cfg.place_direction)
            print(f"  [ClosedLoop] Drop verifier: {'PASS' if ok_place else 'FAIL'}")
            step_log.append({"step": step_idx, "current_tile": current_tile,
                             reason: True, "verifier_pass": ok_place, "verifier": ver})
            # Terminal Q7 — definitive GT after extra settle + verifier
            if cfg.floating_at_settle and cfg.task_completion_at_settle:
                try:
                    from benchmark.pipeline.questions.task_completion import run_task_completion_question
                    run_task_completion_question(
                        pipeline,
                        gt_status="complete_success" if ok_place else "complete_failure",
                        task_description=task_description or cfg.task_description,
                        phase="terminal",
                        step_idx=step_idx,
                    )
                except Exception as _e:  # noqa: BLE001
                    print(f"    [WARN] terminal Q7 failed: {_e}")
            # Capture post_place regardless of success — Q6/Q7 are valid on failed episodes too
            if pipeline.temporal_order_vqa_enabled:
                pipeline.capture_temporal_order_frame("post_place")

            # Force gripper fully open regardless of whether the lift succeeds
            manip.wait(gripper_open=True, steps=15)

            # Lift gripper to expose the placed object for a clean Q6/Q7 final frame
            try:
                import torch as _torch  # noqa: PLC0415
                _ee_p, _ee_q = pipeline.get_ee_pose()
                _dev = manip.sim.device
                # get_ee_pose may return all-env batch; take env 0
                _ee_p_np = np.asarray(_ee_p, dtype=np.float64)
                _ee_q_np = np.asarray(_ee_q, dtype=np.float64)
                if _ee_p_np.ndim == 2:
                    _ee_p_np = _ee_p_np[0]
                if _ee_q_np.ndim == 2:
                    _ee_q_np = _ee_q_np[0]
                # Pass 1D so _ensure_batch_pose broadcasts to [num_envs, 3/4]
                _lift_tgt = _torch.tensor(
                    _ee_p_np + np.array([0.0, 0.0, 0.15]),
                    dtype=_torch.float32, device=_dev,
                ).reshape(-1)  # [3]
                _ee_q_t = _torch.tensor(_ee_q_np, dtype=_torch.float32, device=_dev).reshape(-1)  # [4]
                manip.move_to_ik_overlay(_lift_tgt, _ee_q_t, steps=40,
                                         gripper_open=True, record=False)
                _settle(8, gripper_open=True)
                if pipeline.temporal_order_vqa_enabled:
                    pipeline.capture_temporal_order_frame("post_lift_final")
            except Exception as _lift_e:
                print(f"    [WARN] post-release lift failed: {_lift_e}")

            _settle(cfg.final_static_steps, gripper_open=True)
            if ok_place:
                pipeline.save_execution_video("closed_loop_placement")
                pipeline.execution_history.append({"closed_loop_steps": step_log, "success": True})
                return True
            pipeline.execution_history.append({"closed_loop_steps": step_log, "success": False})
            pipeline.save_execution_video("closed_loop_placement_failed")
            return False

        frame_for_overlay = (
            cur_snap.rgb if cur_snap is not None
            else np.array(pipeline.get_camera_data()["rgb"], copy=True)
        )
        legal = sorted(legal_moves(current_tile, grid_n, cfg.connectivity) - {"stay"})
        overlay = draw_grid_overlay(
            frame_for_overlay, grid_n, current_tile, legal, goal_tiles,
        )

        # Build side-by-side image: reference (pre_grasp) on left, current grid overlay on right
        ref_frame = pipeline.temporal_order_frames.get("pre_grasp")
        if ref_frame is not None:
            ref_h, ref_w = ref_frame.shape[:2]
            tgt_h = overlay.shape[0]
            if ref_h != tgt_h:
                scale = tgt_h / ref_h
                ref_resized = cv2.resize(ref_frame, (int(ref_w * scale), tgt_h))
            else:
                ref_resized = ref_frame
            # Add thin separator
            sep = np.full((tgt_h, 4, 3), 80, dtype=np.uint8)
            query_image = np.concatenate([ref_resized, sep, overlay], axis=1)
            ref_label = "LEFT=reference (pre-grasp scene), RIGHT=current state with grid overlay"
        else:
            query_image = overlay
            ref_label = "Image shows current state with grid overlay"

        conn_hint = (
            "4-connected (up/down/left/right on the image grid — no diagonal moves)"
            if int(cfg.connectivity) == 4
            else "8-connected (includes diagonals)"
        )
        history_lines = []
        for prev in step_log:
            history_lines.append(
                f"- step {prev['step']}: at {prev['current_tile']} → "
                f"executed {prev.get('move')} (release={prev.get('release')})"
            )
        history_block = ""
        if history_lines:
            history_block = (
                "\n\nPrevious steps:\n" + "\n".join(history_lines)
            )

        # ── QUERY 1: should we release now? ───────────────────────────────
        release_prompt = f"""You are controlling a robot arm that is holding an object.
{ref_label}.

Task: {task_description}
Goal: place the object to the {cfg.place_direction} side.{history_block}

Look at the current image (right) and compare it with the reference (left).
Should the robot open the gripper and release the object RIGHT NOW?

IMPORTANT rules before releasing:
- The object MUST have been visibly moved from its original position to a new location on the {cfg.place_direction} side.
- Do NOT release if the object appears to be at the same position as in the reference image — it must have traveled a clear distance.
- Only release when the object is clearly displaced to the {cfg.place_direction} compared to where it started.

Return JSON only:
{{"release": true or false, "reason": "<one sentence>"}}"""

        release_response = pipeline._query_vlm(query_image, release_prompt, use_history=False)
        should_release = _parse_release_decision(release_response)

        step_record = {
            "question_type": "closed_loop_planner",
            "step": step_idx,
            "current_tile": current_tile,
            "release": should_release,
            "release_response": release_response,
            "timestamp": time.time(),
        }

        if should_release and step_idx < cfg.min_steps_before_release:
            print(f"  [ClosedLoop step {step_idx}] release blocked: min_steps={cfg.min_steps_before_release} not reached")
            should_release = False

        print(
            f"  [ClosedLoop step {step_idx}] tile={current_tile} release={should_release}"
        )

        if should_release and not released:
            if not _move_world(
                _tile_to_gripper_goal_world(
                    pipeline, current_tile, waypoint_answer, grid_n, depth_2d, rgb.shape,
                ),
                "pre_release",
                gripper_open=False,
                wait_steps=cfg.move_wait_steps,
            ):
                print("  [WARN] pre_release move failed — releasing in place")
            _settle(cfg.wait_after_putdown_steps, gripper_open=False)
            if pipeline.temporal_order_vqa_enabled:
                pipeline.capture_temporal_order_frame("action_mid_2")
            print("  [ClosedLoop] Releasing gripper...")
            manip.wait(gripper_open=True, steps=8)
            released = True
            pipeline.question_history.append(step_record)
            step_log.append(step_record)
            continue  # verifier handled at top of next iteration

        # ── QUERY 1.5: should the wrist rotate? (once per episode, after release check) ─────
        if cfg.wrist_rotation and not wrist_rotated:
            _f_init = pipeline.temporal_order_frames.get("initial")
            _f_pre = pipeline.temporal_order_frames.get("pre_grasp")
            initial_frame = _f_init if _f_init is not None else _f_pre
            grasp_frame = pipeline.temporal_order_frames.get("grasping")
            if grasp_frame is None:
                grasp_frame = pipeline.temporal_order_frames.get("post_lift")
            panels = []
            labels_txt = []
            for frm, lbl in [
                (initial_frame, "initial"),
                (grasp_frame, "grasping"),
                (frame_for_overlay, "current"),
            ]:
                if frm is not None:
                    panels.append(frm)
                    labels_txt.append(lbl)
            if len(panels) >= 2:
                target_h = min(p.shape[0] for p in panels)
                resized = []
                for p in panels:
                    ph, pw = p.shape[:2]
                    scale = target_h / ph
                    resized.append(cv2.resize(p, (int(pw * scale), target_h)))
                sep = np.full((target_h, 3, 3), 60, dtype=np.uint8)
                rotation_query_img = resized[0]
                for r in resized[1:]:
                    rotation_query_img = np.concatenate([rotation_query_img, sep, r], axis=1)
                panel_desc = " | ".join(labels_txt)

                rotation_prompt = f"""You are controlling a robot arm holding an object.
Images ({panel_desc}): initial scene, grasping (gripper closed on object), current state.
Task: {task_description}

Compare the object orientation in **grasping** vs **current**. Should the robot wrist rotate
to progress the task (e.g. counter-clockwise / clockwise rotation)?
CW = clockwise when viewed from above (camera), CCW = counterclockwise, no = no rotation needed.

Return JSON only:
{{"rotation": "CW" or "CCW" or "no", "reason": "<one sentence>"}}"""

                rotation_response = pipeline._query_vlm(rotation_query_img, rotation_prompt, use_history=False)
                rotation_decision = _parse_rotation_decision(rotation_response)
                print(f"  [ClosedLoop step {step_idx}] wrist_rotation={rotation_decision}")

                if rotation_decision in ("CW", "CCW"):
                    delta = -cfg.wrist_rotation_deg if rotation_decision == "CW" else cfg.wrist_rotation_deg
                    cur_quat_np = ee_quat_current[0].cpu().numpy()
                    new_quat_np = _rotate_quat_around_approach(cur_quat_np, delta)
                    ee_quat_current = torch.tensor(new_quat_np, dtype=torch.float32, device=device).unsqueeze(0)
                    ee_pos_now = np.asarray(pipeline.get_ee_pose()[0], dtype=np.float64).flatten()[:3]
                    _move_world(ee_pos_now, f"wrist_{rotation_decision}", gripper_open=False, wait_steps=cfg.move_wait_steps)
                    wrist_rotated = True
                    # Recalculate current_tile from updated object COM after rotation.
                    try:
                        _obj_com_w = pipeline.object_prim.data.root_com_pos_w[0, :3].detach().cpu().numpy()
                        _ground_z = float(obj_initial[2]) if obj_initial is not None else float(_obj_com_w[2])
                        _fp_g = np.array([_obj_com_w[0], _obj_com_w[1], _ground_z], dtype=np.float64)
                        _fc = pipeline._world_to_camera(_fp_g)
                        _fx = pipeline.camera.data.intrinsic_matrices[0, 0, 0].item()
                        _fy = pipeline.camera.data.intrinsic_matrices[0, 1, 1].item()
                        _cx = pipeline.camera.data.intrinsic_matrices[0, 0, 2].item()
                        _cy = pipeline.camera.data.intrinsic_matrices[0, 1, 2].item()
                        if _fc[2] < -1e-6:
                            _u = _fx * (_fc[0] / (-_fc[2])) + _cx
                            _v = _cy - _fy * (_fc[1] / (-_fc[2]))
                            current_tile = pixel_to_tile(_u, _v, w, h, grid_n)
                            print(f"  [ClosedLoop] post-rotation tile={current_tile}")
                    except Exception:
                        pass
                    # Rotation is atomic — skip move this step.
                    pipeline.question_history.append({
                        "question_type": "wrist_rotation",
                        "step": step_idx,
                        "decision": rotation_decision,
                        "delta_deg": delta,
                        "raw_response": rotation_response,
                    })
                    pipeline.question_history.append(step_record)
                    step_log.append(step_record)
                    continue

                pipeline.question_history.append({
                    "question_type": "wrist_rotation",
                    "step": step_idx,
                    "decision": rotation_decision,
                    "delta_deg": 0.0,
                    "raw_response": rotation_response,
                })

        # ── QUERY 2: which direction to move? ─────────────────────────────
        legal_str = ", ".join(legal + ["stay"])
        move_prompt = f"""You are a closed-loop placement planner on a 2D {grid_n}x{grid_n} grid ({conn_hint}).

Task: {task_description}
Current cell (highlighted yellow): {current_tile}
You may ONLY move to one of these neighbors (green) or stay: {legal_str}{history_block}

Return JSON only:
{{
  "move": "<tile label or stay>",
  "done": false,
  "success_state": "holding|approaching_goal|over_goal"
}}

Rules:
- "move" must be exactly one legal 2D neighbor or "stay" (no diagonal unless listed).
- Move toward the goal. The goal is the {cfg.place_direction} side — prioritize moves that bring the object closer to that side, not just any direction."""

        # The move prompt already embeds episode history textually via
        # history_block; conversational VLM history would be redundant + slow
        # (token count grows linearly per step).
        move_response = pipeline._query_vlm(overlay, move_prompt, use_history=False)
        parsed = parse_planner_json_fields(move_response, grid_n)
        proposed = parsed.get("move") or "stay"
        move, invalid = clamp_move(current_tile, str(proposed), grid_n, cfg.connectivity)

        step_record["legal_moves"] = legal + ["stay"]
        step_record["proposed_move"] = proposed
        step_record["move"] = move
        step_record["invalid_move"] = invalid
        step_record["done"] = parsed.get("done")
        step_record["success_state"] = parsed.get("success_state")
        step_record["move_response"] = move_response

        pipeline._save_image(overlay, f"closed_loop_step_{step_idx}_{current_tile}")
        pipeline.question_history.append(step_record)
        step_log.append(step_record)

        print(
            f"  [ClosedLoop step {step_idx}] move={move} invalid={invalid} "
            f"state={parsed.get('success_state')}"
        )

        if move == "stay":
            continue

        # ── QUERY 3: keypoint within target tile ──────────────────────────
        tile_candidates = _sample_tile_keypoints(move, rgb.shape, depth_2d, grid_n, num_samples=4)
        tile_annotated = _annotate_tile_keypoints(overlay.copy(), tile_candidates)
        pipeline._save_image(tile_annotated, f"closed_loop_step_{step_idx}_tile_{move}_keypoints")
        _color_names = ["red", "green", "blue", "yellow"]
        _color_desc = ", ".join(
            f"{_color_names[i]} dot" for i in range(len(tile_candidates))
        )
        kp_prompt = f"""The robot is moving to tile {move}.
The image shows {len(tile_candidates)} candidate placement keypoints ({_color_desc}) within that tile.

Task: {task_description}

Which dot (0={_color_names[0]}, 1={_color_names[1]}, 2={_color_names[2]}, 3={_color_names[3]}) should the object be placed at?
Return JSON only: {{"keypoint": <index 0-{len(tile_candidates)-1}>}}"""
        kp_response = pipeline._query_vlm(tile_annotated, kp_prompt, use_history=False)
        kp_idx = 0
        try:
            import json as _json, re as _re
            m = _re.search(r'"keypoint"\s*:\s*(\d+)', kp_response)
            if m:
                kp_idx = max(0, min(int(m.group(1)), len(tile_candidates) - 1))
        except Exception:
            pass
        ky, kx, _ = tile_candidates[kp_idx]
        step_record["keypoint_idx"] = kp_idx
        step_record["keypoint_pixel"] = [int(kx), int(ky)]
        print(f"  [ClosedLoop step {step_idx}] keypoint Q{kp_idx} = ({kx}, {ky})")

        gripper_goal = _tile_to_gripper_goal_world(
            pipeline, move, waypoint_answer, grid_n, depth_2d, rgb.shape,
            override_pixel=(kx, ky),
        )
        if bool(cfg.planar_xy_only):
            carry_z = float(ee_pos[2])
            gripper_goal[2] = carry_z
            if not _move_world(gripper_goal, f"planar_{move}", gripper_open=False, wait_steps=cfg.move_wait_steps):
                print(f"  [WARN] planar move to {move} failed — staying at {current_tile}, continuing")
                continue
        else:
            approach = gripper_goal.copy()
            approach[2] = max(float(ee_pos[2]), float(gripper_goal[2] + 0.08))
            if not _move_world(approach, f"approach_{move}", gripper_open=False, wait_steps=cfg.move_wait_steps):
                print(f"  [WARN] approach to {move} failed — staying at {current_tile}, continuing")
                continue
            if not _move_world(gripper_goal, f"descend_{move}", gripper_open=False, wait_steps=6):
                print(f"  [WARN] descend to {move} failed — staying at {current_tile}, continuing")
                continue
        current_tile = move
        ee_pos, ee_quat = pipeline.get_ee_pose()

        # Q4 after each grid move: pre-move settle vs post-move settle.
        if cfg.floating_at_settle and cfg.action_recognition_at_settle and pre_move_snap is not None:
            from benchmark.pipeline.schedule.at_settle import run_ar_from_snaps

            import time as _time

            _t0 = _time.perf_counter()
            post_move_snap = capture_settle_snapshot(pipeline)
            if post_move_snap is not None:
                run_ar_from_snaps(
                    pipeline,
                    pre_move_snap,
                    post_move_snap,
                    move_phase=f"closed_loop_settle_{step_idx}",
                    step_idx=step_idx,
                    pair_gap_substeps=1,
                    debug=cfg.action_recognition_debug,
                    axis_experiment=(
                        cfg.action_recognition_axis_experiment or cfg.action_recognition_debug
                    ),
                )
                prev_snap = post_move_snap
            print(
                f"    [PHASE_TIME]   action_recognition(Q4 post-move)="
                f"{_time.perf_counter() - _t0:.2f}s",
                flush=True,
            )

    print("  [ERROR] closed_loop: max_steps exhausted")
    # Fallback: capture any frames still missing so Q6/Q7 have something to work with
    if pipeline.temporal_order_vqa_enabled:
        if "action_mid_2" not in pipeline.temporal_order_frames:
            pipeline.capture_temporal_order_frame("action_mid_2")
        if "post_place" not in pipeline.temporal_order_frames:
            pipeline.capture_temporal_order_frame("post_place")
    pipeline.execution_history.append({"closed_loop_steps": step_log, "success": False})
    pipeline.save_execution_video("closed_loop_placement_failed")
    return False
