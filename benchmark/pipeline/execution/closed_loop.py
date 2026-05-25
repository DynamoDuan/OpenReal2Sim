"""
Closed-loop placement: settle → VLM (neighbor grid only) → short IK → optional floating VQA.

See plan in project docs / benchmark ``question_registry`` — no VLM calls inside IK substeps.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import cv2
import numpy as np
import torch

from benchmark.pipeline.execution.grid import (
    clamp_move,
    col_row_labels,
    goal_region_tiles,
    legal_moves,
    parse_planner_json_fields,
    parse_tile,
    pixel_to_tile,
    tile_center_pixel,
)
from benchmark.pipeline.execution.holding import verifier_holding as _verifier_holding
from benchmark.pipeline.execution.holding import fingertip_object_contact_forces, CONTACT_HOLD_FORCE_N

# Shared hint for every closed-loop VLM poll (release / rotate / move / keypoint).
_CLOSED_LOOP_FOV_HINT = (
    "Try to keep the held object fully within the camera field of view; "
    "prefer choices that keep the object visible and avoid moves that would "
    "likely push it out of frame."
)


@dataclass
class ClosedLoopConfig:
    grid_n: int = 8
    connectivity: int = 4  # 2D grid: 4-neighbor only (no diagonals)
    planar_xy_only: bool = True  # neighbor steps: move in table XY, keep carry height
    max_steps: int = 6
    settle_steps: int = 15
    move_wait_steps: int = 6
    wait_after_putdown_steps: int = 10
    wait_after_release_steps: int = 10
    final_static_steps: int = 10
    release_extra_clearance: float = 0.03
    placement_mode: str = "ee_com_xy_ground"
    place_direction: str = "right"
    placement_criterion: str = ""  # auto: from_initial | table_side | both
    min_steps_before_release: int = 3
    task_description: str = ""
    # Floating VQA at each settle (not in IK, not PHASE 2 batch)
    floating_at_settle: bool = True
    spatial_at_settle: bool = True
    point_labeling_at_settle: bool = True
    action_recognition_at_settle: bool = True
    action_recognition_debug: bool = False
    forward_dynamics_at_settle: bool = True
    forward_dynamics_first_settle_only: bool = False
    task_completion_at_settle: bool = True  # Q7 floating at settle (off only if floating_at_settle=False)
    wrist_rotation: bool = False             # ask VLM whether to rotate wrist each step
    wrist_rotation_deg: float = 45.0         # rotation increment per step (degrees)
    max_ar_before_candidates: int = 8        # settle Q4 before-frame pool size
    backfill_ar_to_match_fd: bool = True     # if Q4 < Q5 at a settle, try extra snapshot pairs


def _rotate_quat_around_approach(quat_wxyz: np.ndarray, delta_deg: float) -> np.ndarray:
    """Rotate EE quaternion by delta_deg around its local Z axis (approach / finger axis)."""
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
    if str(response or "").strip().startswith("ERROR:"):
        return "no"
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


def _parse_release_decision(response: str) -> bool:
    """Extract release decision from VLM JSON or prose response."""
    import json
    import re

    if str(response or "").strip().startswith("ERROR:"):
        return False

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
    num_samples: int = 4,
) -> List[Tuple[int, int, float]]:
    """Fixed sub-tile anchor pixels (stable for VLM + ground-plane IK). Returns (y, x, depth)."""
    h, w = rgb_shape[0], rgb_shape[1]
    cols, rows = col_row_labels(grid_n)
    col_idx = cols.index(tile[0])
    row_idx = rows.index(tile[1:] if len(tile) > 2 else tile[1])
    x_min, x_max = col_idx * w // grid_n, (col_idx + 1) * w // grid_n
    y_min, y_max = row_idx * h // grid_n, (row_idx + 1) * h // grid_n

    def _median_depth(px: int, py: int, radius: int = 2) -> float:
        x0, x1 = max(0, px - radius), min(w, px + radius + 1)
        y0, y1 = max(0, py - radius), min(h, py + radius + 1)
        patch = depth_2d[y0:y1, x0:x1]
        valid = patch[np.isfinite(patch) & (patch > 1e-4)]
        return float(np.median(valid)) if valid.size else 0.6

    fracs = [(0.35, 0.35), (0.65, 0.35), (0.35, 0.65), (0.65, 0.65)]
    out: List[Tuple[int, int, float]] = []
    for fx, fy in fracs[: max(1, num_samples)]:
        px = int(np.clip(x_min + (x_max - x_min) * fx, 0, w - 1))
        py = int(np.clip(y_min + (y_max - y_min) * fy, 0, h - 1))
        out.append((py, px, _median_depth(px, py)))
    return out


def _pixel_to_ground_world(
    pipeline: Any,
    u: int,
    v: int,
    ground_z: float,
) -> np.ndarray:
    """Intersect the camera ray through pixel (u,v) with the horizontal ground plane Z."""
    cam_origin = pipeline.camera.data.pos_w[0].cpu().numpy()
    ray_cam = pipeline._deproject_pixel_to_3d(  # noqa: SLF001
        np.array([float(u), float(v)], dtype=np.float32),
        1.0,
    )
    ray_world = pipeline._camera_to_world(ray_cam)  # noqa: SLF001
    ray_dir = np.asarray(ray_world, dtype=np.float64) - cam_origin
    if abs(float(ray_dir[2])) < 1e-6:
        pt = pipeline._deproject_pixel_to_3d(  # noqa: SLF001
            np.array([float(u), float(v)], dtype=np.float32),
            0.6,
        )
        return np.asarray(pipeline._camera_to_world(pt), dtype=np.float64)  # noqa: SLF001
    t = (float(ground_z) - float(cam_origin[2])) / float(ray_dir[2])
    if t <= 0:
        pt = pipeline._deproject_pixel_to_3d(  # noqa: SLF001
            np.array([float(u), float(v)], dtype=np.float32),
            0.6,
        )
        return np.asarray(pipeline._camera_to_world(pt), dtype=np.float64)  # noqa: SLF001
    return cam_origin + t * ray_dir


_KP_COLORS = [
    (0,   80, 255),   # red   (BGR)
    (0,  200,  50),   # green
    (255, 80,   0),   # blue
    (0,  220, 220),   # yellow
]
# Object COM projected to ground, then to camera — distinct from tile keypoint dots.
_COM_GROUND_COLOR = (255, 0, 255)  # magenta (BGR)
# COM / tile logic requires the ground projection to lie inside the image.
_FOV_MARGIN_PX = 4
# Robot mask area below this → treat arm as out of frame.
_ROBOT_VISIBLE_FRAC = 0.005


def _com_ground_uv_in_frame(
    pipeline: Any,
    ground_z: float,
    width: int,
    height: int,
    *,
    margin: int = _FOV_MARGIN_PX,
) -> Optional[Tuple[int, int]]:
    """COM-on-ground pixel if in front of camera and inside image bounds."""
    uv = _object_com_ground_pixel(pipeline, ground_z)
    if uv is None:
        return None
    u, v = uv
    if u < margin or u >= width - margin or v < margin or v >= height - margin:
        return None
    return u, v


def _closed_loop_fov_ok(
    pipeline: Any,
    width: int,
    height: int,
    ground_z: float,
) -> Tuple[bool, str]:
    """
    Closed-loop VLM needs the object COM ground projection in-frame.

    Also fail when both manipulated object and robot leave the camera view —
    no meaningful visual state for grid / keypoint queries.
    """
    from benchmark.pipeline.questions.action_recognition import _mask_visibility_stats

    cam = pipeline.get_camera_data()
    robot_frac, obj_vis, _ = _mask_visibility_stats(pipeline, cam)
    robot_vis = robot_frac > _ROBOT_VISIBLE_FRAC
    com_uv = _com_ground_uv_in_frame(pipeline, ground_z, width, height)
    if not obj_vis and not robot_vis:
        return False, "object_and_robot_out_of_fov"
    if com_uv is None:
        return False, "com_projection_out_of_frame"
    return True, "ok"


def _object_com_ground_pixel(
    pipeline: Any,
    ground_z: float,
) -> Optional[Tuple[int, int]]:
    """Project object COM (XY) onto ground Z, then into the camera image."""
    try:
        obj_com_w = pipeline.object_prim.data.root_com_pos_w[0, :3].detach().cpu().numpy()
        pt_ground = np.array([obj_com_w[0], obj_com_w[1], float(ground_z)], dtype=np.float64)
        fc = pipeline._world_to_camera(pt_ground)
        if fc[2] >= -1e-6:
            return None
        fx = pipeline.camera.data.intrinsic_matrices[0, 0, 0].item()
        fy = pipeline.camera.data.intrinsic_matrices[0, 1, 1].item()
        cx = pipeline.camera.data.intrinsic_matrices[0, 0, 2].item()
        cy = pipeline.camera.data.intrinsic_matrices[0, 1, 2].item()
        u = fx * (fc[0] / (-fc[2])) + cx
        v = cy - fy * (fc[1] / (-fc[2]))
        return int(round(u)), int(round(v))
    except Exception:
        return None


def _draw_com_ground_marker(image: np.ndarray, uv: Tuple[int, int]) -> None:
    """Draw magenta COM-on-ground projection (in-place)."""
    h, w = image.shape[:2]
    ux = int(np.clip(uv[0], 0, w - 1))
    uy = int(np.clip(uv[1], 0, h - 1))
    cv2.drawMarker(
        image, (ux, uy), _COM_GROUND_COLOR, cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA,
    )
    cv2.circle(image, (ux, uy), 10, _COM_GROUND_COLOR, 2, cv2.LINE_AA)


def _annotate_tile_keypoints(
    image: np.ndarray,
    candidates: List[Tuple[int, int, float]],
    *,
    com_ground_uv: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Draw Q[i] colored dots on image for tile keypoint candidates."""
    annotated = image.copy()
    for i, (y, x, _) in enumerate(candidates):
        color = _KP_COLORS[i % len(_KP_COLORS)]
        cv2.circle(annotated, (int(x), int(y)), 7, color, -1)
        cv2.circle(annotated, (int(x), int(y)), 7, (255, 255, 255), 1)
    if com_ground_uv is not None:
        _draw_com_ground_marker(annotated, com_ground_uv)
    return annotated


def _verifier_place_success(
    pipeline: Any,
    obj_initial: np.ndarray,
    place_direction: str,
    margin_initial: float = 0.05,
    margin_table: float = 0.03,
    *,
    placement_criterion: str = "",
    task_description: str = "",
) -> Tuple[bool, Dict[str, Any]]:
    from benchmark.pipeline.questions.direction_verdict import (
        compute_four_predicates,
        pddl_success_for_instruction,
        predicates_as_dict,
        resolve_placement_criterion,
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
    criterion = placement_criterion or resolve_placement_criterion(
        task_description, place_direction,
    )
    ok = pddl_success_for_instruction(place_direction, preds, criterion)
    return ok, {
        "placement_criterion": criterion,
        "predicates": predicates_as_dict(preds),
        "details": details,
        "object_com_final": obj_final.tolist(),
    }


def _reference_depth_2d(pipeline: Any, live_depth: np.ndarray) -> np.ndarray:
    """Prefer pre-task depth (initial, then Q1 park) over live frames with robot occlusion."""
    for attr in ("initial_depth", "q1_depth"):
        ref = getattr(pipeline, attr, None)
        if ref is not None and np.asarray(ref).shape == np.asarray(live_depth).shape:
            return np.asarray(ref, dtype=np.float64)
    return np.asarray(live_depth, dtype=np.float64)


def _tile_to_gripper_goal_world(
    pipeline: Any,
    tile: str,
    waypoint_answer: Dict,
    grid_n: int,
    depth_2d: np.ndarray,
    rgb_shape: Tuple[int, int, ...],
    override_pixel: Optional[Tuple[int, int]] = None,
    *,
    ground_z: Optional[float] = None,
) -> np.ndarray:
    """Map tile (or override pixel) → function-point world goal → gripper target."""
    h, w = rgb_shape[0], rgb_shape[1]
    depth_ref = _reference_depth_2d(pipeline, depth_2d)
    if override_pixel is not None:
        tx_i, ty_i = int(np.clip(override_pixel[0], 0, w - 1)), int(np.clip(override_pixel[1], 0, h - 1))
    else:
        col, row = parse_tile(tile, grid_n)
        tx, ty = tile_center_pixel(col, row, w, h, grid_n)
        tx_i, ty_i = int(np.clip(tx, 0, w - 1)), int(np.clip(ty, 0, h - 1))

    def _median_depth(px: int, py: int, radius: int = 3) -> float | None:
        x0, x1 = max(0, px - radius), min(w, px + radius + 1)
        y0, y1 = max(0, py - radius), min(h, py + radius + 1)
        patch = depth_ref[y0:y1, x0:x1]
        valid = patch[np.isfinite(patch) & (patch > 1e-4)]
        if valid.size == 0:
            return None
        return float(np.median(valid))

    target_pixel = np.array([tx_i, ty_i], dtype=np.float32)
    placement_mode = str(waypoint_answer.get("placement_mode", "ee_com_xy_ground")).lower()

    if ground_z is not None:
        # Ray through the chosen pixel ∩ horizontal support plane — matches image direction.
        target_point_3d_raw = np.asarray(
            _pixel_to_ground_world(pipeline, tx_i, ty_i, float(ground_z)),
            dtype=np.float64,
        ).reshape(3)
    else:
        target_depth = _median_depth(tx_i, ty_i) or 0.6
        target_point_cam = pipeline._deproject_pixel_to_3d(target_pixel, target_depth)  # noqa: SLF001
        target_point_3d_raw = np.asarray(
            pipeline._camera_to_world(target_point_cam),  # noqa: SLF001
            dtype=np.float64,
        ).reshape(3)

    target_point_3d = target_point_3d_raw.copy()

    use_2d_alignment = bool(waypoint_answer.get("enable_2d_alignment", True))
    if (
        ground_z is None
        and use_2d_alignment
        and pipeline.function_point_3d is not None
        and placement_mode != "ee_com_xy_ground"
    ):
        cam_origin = pipeline.camera.data.pos_w[0].cpu().numpy()
        ray_point_cam = pipeline._deproject_pixel_to_3d(target_pixel, 1.0)  # noqa: SLF001
        ray_point_world = pipeline._camera_to_world(ray_point_cam)  # noqa: SLF001
        ray_dir = ray_point_world - cam_origin
        z_plane = float(pipeline.function_point_3d[2])
        if abs(ray_dir[2]) > 1e-6:
            t_hit = (z_plane - cam_origin[2]) / ray_dir[2]
            if t_hit > 0:
                target_point_3d = cam_origin + t_hit * ray_dir

    offset_pos = pipeline.grasp_offset  # ee - fp (or ee - com in COM mode)
    if placement_mode == "ee_com_xy_ground":
        # COM mode: place COM on target ground XY. Use live (ee - com) so wrist
        # rotation and in-flight coupling do not leave a stale grasp-time offset.
        gripper_target = np.array(target_point_3d_raw, dtype=np.float64)
        try:
            obj_com_now = (
                pipeline.object_prim.data.root_com_pos_w[0, :3].detach().cpu().numpy()
            )
            ee_pos_now = np.asarray(pipeline.get_ee_pose()[0], dtype=np.float64).reshape(3)
            live_offset = ee_pos_now - obj_com_now
            gripper_target[0] = target_point_3d_raw[0] + float(live_offset[0])
            gripper_target[1] = target_point_3d_raw[1] + float(live_offset[1])
        except Exception:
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

    target_ground_z = float(ground_z) if ground_z is not None else float(target_point_3d_raw[2])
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
    from benchmark.runner.episode_utils import place_goal_screen_phrase
    from benchmark.pipeline.questions.direction_verdict import resolve_placement_criterion

    ground_z = float(obj_initial[2]) if obj_initial is not None else None

    task_desc = task_description or cfg.task_description
    placement_criterion = cfg.placement_criterion or resolve_placement_criterion(
        task_desc, cfg.place_direction,
    )
    screen_goal = place_goal_screen_phrase(cfg.place_direction)

    def _run_verifier() -> Tuple[bool, Dict[str, Any]]:
        return _verifier_place_success(
            pipeline,
            obj_initial,
            cfg.place_direction,
            placement_criterion=placement_criterion,
            task_description=task_desc,
        )
    device = pipeline.sim.device
    ee_pos, ee_quat = pipeline.get_ee_pose()
    ee_quat_current = torch.tensor(ee_quat, dtype=torch.float32, device=device).unsqueeze(0)

    camera_data = pipeline.get_camera_data()
    rgb = camera_data["rgb"]
    depth = camera_data["depth"]
    depth_2d = depth.squeeze(-1) if depth.ndim == 3 else depth
    depth_ref = _reference_depth_2d(pipeline, depth_2d)
    h, w = depth_2d.shape

    # Ground Z for COM→tile projection (table height, not live COM Z).
    try:
        _obj_com_w = pipeline.object_prim.data.root_com_pos_w[0, :3].detach().cpu().numpy()
        ground_z = float(obj_initial[2]) if obj_initial is not None else float(_obj_com_w[2])
    except Exception:
        ground_z = float(obj_initial[2]) if obj_initial is not None else 0.0

    def _sync_current_tile_from_com() -> Optional[Tuple[int, int]]:
        """Yellow highlight follows live COM-on-ground projection, not last VLM move."""
        nonlocal current_tile
        com_uv = _com_ground_uv_in_frame(pipeline, ground_z, w, h)
        if com_uv is not None:
            current_tile = pixel_to_tile(com_uv[0], com_uv[1], w, h, grid_n)
        return com_uv

    if _sync_current_tile_from_com() is None:
        current_tile = pixel_to_tile(w / 2, h / 2, w, h, grid_n)

    print(
        f"[ClosedLoop] start_tile={current_tile} grid={grid_n}x{grid_n} max_steps={cfg.max_steps} "
        f"criterion={placement_criterion}"
    )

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

    from benchmark.pipeline.schedule.at_settle import (
        SettleSnapshot,
        build_settle_ar_candidates,
        capture_settle_snapshot,
    )

    grasping_snap: Optional[SettleSnapshot] = getattr(pipeline, "grasping_snap", None)
    prev_snap: Optional[SettleSnapshot] = pre_snap  # post-grasp seed (gap-2 fallback at step 0)
    snap_history: List[Tuple[str, SettleSnapshot]] = []
    used_ar_pairs: set[Tuple[int, int]] = set()
    used_ar_before_ids: set[int] = set()
    settle_question_results: List[Any] = []

    def _record_snap(label: str, snap: Optional[SettleSnapshot]) -> None:
        if snap is None:
            return
        for _, existing in snap_history:
            if id(existing) == id(snap):
                return
        snap_history.append((label, snap))

    _record_snap("post_grasp", pre_snap)
    _record_snap("grasping", grasping_snap)

    def _run_episode_ar_backfill_if_needed() -> None:
        if not cfg.backfill_ar_to_match_fd or not cfg.action_recognition_at_settle:
            return
        from benchmark.pipeline.schedule.at_settle import try_backfill_ar_episode

        fd_total = sum(int(r.fd_emitted) for r in settle_question_results)
        ar_total = sum(int(r.ar_emitted) for r in settle_question_results)
        deficit = fd_total - ar_total
        if deficit <= 0:
            return
        extra = try_backfill_ar_episode(
            pipeline,
            snap_history,
            deficit,
            used_pairs=used_ar_pairs,
            used_before_ids=used_ar_before_ids,
            debug=cfg.action_recognition_debug,
        )
        if extra:
            print(
                f"  [INFO] Q4 episode backfill complete: +{extra} "
                f"(fd={fd_total}, ar before={ar_total}, after={ar_total + extra})",
                flush=True,
            )

    def _summarize_closed_loop_steps(log: List[Dict]) -> List[Dict]:
        """Compact per-step view for JSON (tile, move, keypoint, terminal outcome)."""
        rows: List[Dict] = []
        for entry in log:
            if entry.get("question_type") == "closed_loop_planner":
                rows.append({
                    "step": entry.get("step"),
                    "current_tile": entry.get("current_tile"),
                    "move": entry.get("move"),
                    "keypoint_idx": entry.get("keypoint_idx"),
                    "keypoint_pixel": entry.get("keypoint_pixel"),
                    "release_requested": entry.get("release"),
                    "wrist_rotation": entry.get("wrist_rotation"),
                })
            elif entry.get("dropped") or entry.get("released"):
                rows.append({
                    "step": entry.get("step"),
                    "current_tile": entry.get("current_tile"),
                    "outcome": "dropped" if entry.get("dropped") else "released",
                    "verifier_pass": entry.get("verifier_pass"),
                })
        return rows

    def _record_closed_loop_episode(
        *,
        outcome: str,
        success: bool,
        verifier: Optional[Dict] = None,
    ) -> None:
        summary = {
            "closed_loop_steps": step_log,
            "step_summary": _summarize_closed_loop_steps(step_log),
            "outcome": outcome,
            "success": success,
        }
        if verifier is not None:
            summary["verifier"] = verifier
        pipeline.execution_history.append(summary)
        pipeline.question_history.append({
            "question_type": "closed_loop_episode",
            "outcome": outcome,
            "success": success,
            "verifier_pass": (
                bool(verifier.get("verifier_pass"))
                if isinstance(verifier, dict) and "verifier_pass" in verifier
                else None
            ),
            "steps": _summarize_closed_loop_steps(step_log),
        })

    def _finalize_drop_or_release(step_idx: int, *, reason: str) -> bool:
        """Run placement verifier + terminal Q7 after release or contact loss."""
        print(f"  [ClosedLoop step {step_idx}] Object {reason} — running verifier")
        _settle(cfg.wait_after_release_steps, gripper_open=True)
        ok_place, ver = _run_verifier()
        print(
            f"  [ClosedLoop] Drop verifier: {'PASS' if ok_place else 'FAIL'} "
            f"(criterion={ver.get('placement_criterion')})"
        )
        step_log.append({
            "step": step_idx,
            "current_tile": current_tile,
            reason: True,
            "verifier_pass": ok_place,
            "verifier": ver,
        })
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
        if pipeline.temporal_order_vqa_enabled:
            pipeline.capture_temporal_order_frame("post_place")

        manip.wait(gripper_open=True, steps=15)

        try:
            import torch as _torch  # noqa: PLC0415

            _ee_p, _ee_q = pipeline.get_ee_pose()
            _dev = manip.sim.device
            _ee_p_np = np.asarray(_ee_p, dtype=np.float64)
            _ee_q_np = np.asarray(_ee_q, dtype=np.float64)
            if _ee_p_np.ndim == 2:
                _ee_p_np = _ee_p_np[0]
            if _ee_q_np.ndim == 2:
                _ee_q_np = _ee_q_np[0]
            _lift_tgt = _torch.tensor(
                _ee_p_np + np.array([0.0, 0.0, 0.15]),
                dtype=_torch.float32, device=_dev,
            ).reshape(-1)
            _ee_q_t = _torch.tensor(_ee_q_np, dtype=_torch.float32, device=_dev).reshape(-1)
            manip.move_to_ik_overlay(_lift_tgt, _ee_q_t, steps=40, gripper_open=True, record=False)
            _settle(8, gripper_open=True)
            if pipeline.temporal_order_vqa_enabled:
                pipeline.capture_temporal_order_frame("post_lift_final")
        except Exception as _lift_e:
            print(f"    [WARN] post-release lift failed: {_lift_e}")

        _settle(cfg.final_static_steps, gripper_open=True)
        if pipeline.temporal_order_vqa_enabled:
            pipeline.capture_temporal_order_frame("terminal")
        _run_episode_ar_backfill_if_needed()
        terminal = {
            "step": step_idx,
            "current_tile": current_tile,
            reason: True,
            "verifier_pass": ok_place,
            "verifier": ver,
        }
        if ok_place:
            pipeline.save_execution_video("closed_loop_placement")
            _record_closed_loop_episode(
                outcome=reason,
                success=True,
                verifier=terminal,
            )
            return True
        pipeline.save_execution_video("closed_loop_placement_failed")
        _record_closed_loop_episode(
            outcome=reason,
            success=False,
            verifier=terminal,
        )
        return False

    step_log: List[Dict] = []
    released = False
    wrist_rotated = False  # only rotate once per episode

    _fov_ok, _fov_reason = _closed_loop_fov_ok(pipeline, w, h, ground_z)
    if not _fov_ok:
        print(f"[ClosedLoop] FOV check failed before start: {_fov_reason}", flush=True)
        return _finalize_drop_or_release(0, reason="out_of_fov")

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

        if not released and not _verifier_holding(pipeline, object_com_initial=obj_initial):
            from benchmark.pipeline.execution.holding import gripper_is_closed

            forces = fingertip_object_contact_forces(pipeline)
            gripper_closed = gripper_is_closed(pipeline)
            if forces is not None:
                f_l, f_r = forces
                print(
                    f"  [ClosedLoop step {step_idx}] Drop detected: "
                    f"gripper_closed={gripper_closed} "
                    f"L={f_l:.3f}N R={f_r:.3f}N (need >{CONTACT_HOLD_FORCE_N:.1f}N both)",
                    flush=True,
                )
            else:
                print(
                    f"  [ClosedLoop step {step_idx}] Drop detected (no object contact)",
                    flush=True,
                )
            return _finalize_drop_or_release(step_idx, reason="dropped")

        _fov_ok, _fov_reason = _closed_loop_fov_ok(pipeline, w, h, ground_z)
        if not _fov_ok:
            print(
                f"  [ClosedLoop step {step_idx}] Out of FOV ({_fov_reason}) — aborting",
                flush=True,
            )
            return _finalize_drop_or_release(step_idx, reason="out_of_fov")

        if cfg.floating_at_settle:
            from benchmark.pipeline.schedule.at_settle import (
                FloatingAtSettleContext,
                SettleQuestionResult,
                run_floating_at_settle,
                try_backfill_ar_for_settle,
            )

            ar_candidates = []
            if cfg.action_recognition_at_settle:
                ar_candidates = build_settle_ar_candidates(
                    cur_snap,
                    snap_history,
                    max_candidates=cfg.max_ar_before_candidates,
                    step_idx=step_idx,
                    used_before_ids=used_ar_before_ids,
                )

            # Q7 GT: grasped → in_progress; otherwise verifier (drop / release)
            q7_gt = "in_progress"
            if cfg.floating_at_settle and cfg.task_completion_at_settle:
                if not _verifier_holding(pipeline, object_com_initial=obj_initial):
                    _ok_q7, _ = _run_verifier()
                    q7_gt = "complete_success" if _ok_q7 else "complete_failure"

            settle_result = run_floating_at_settle(
                pipeline,
                FloatingAtSettleContext(
                    step_idx=step_idx,
                    phase=f"closed_loop_settle_{step_idx}",
                    task_description=task_description or cfg.task_description,
                    spatial=cfg.spatial_at_settle,
                    point_labeling=cfg.point_labeling_at_settle,
                    action_recognition=cfg.action_recognition_at_settle and bool(ar_candidates),
                    action_recognition_debug=cfg.action_recognition_debug,
                    after_snap=cur_snap,
                    before_candidates=ar_candidates,
                    forward_dynamics=cfg.forward_dynamics_at_settle,
                    forward_dynamics_only_first=cfg.forward_dynamics_first_settle_only,
                    point_labeling_while_holding=True,
                    task_completion=cfg.floating_at_settle and cfg.task_completion_at_settle,
                    task_completion_gt=q7_gt,
                ),
                point_labeling_rng=np.random.default_rng(
                    int(getattr(pipeline, "question_seed", 0) or 0) + 43 + step_idx
                ),
                forward_dynamics_rng=np.random.default_rng(
                    int(getattr(pipeline, "question_seed", 0) or 0) + 46 + step_idx
                ),
                used_ar_pair_ids=used_ar_pairs,
                used_ar_before_ids=used_ar_before_ids,
            )
            if (
                cfg.backfill_ar_to_match_fd
                and cfg.action_recognition_at_settle
                and settle_result.fd_emitted
                and not settle_result.ar_emitted
            ):
                if try_backfill_ar_for_settle(
                    pipeline,
                    after_snap=cur_snap,
                    snap_history=snap_history,
                    step_idx=step_idx,
                    phase=f"closed_loop_settle_{step_idx}",
                    used_pairs=used_ar_pairs,
                    used_before_ids=used_ar_before_ids,
                    debug=cfg.action_recognition_debug,
                ):
                    settle_result = SettleQuestionResult(
                        ar_emitted=True,
                        fd_emitted=settle_result.fd_emitted,
                    )
            settle_question_results.append(settle_result)
        _floating_dt = _time.perf_counter() - _phase_start - _settle_dt
        print(f"  [PHASE_TIME] CL step {step_idx} floating-Qs={_floating_dt:.2f}s", flush=True)
        pre_move_snap = cur_snap
        prev_snap = pre_move_snap
        _record_snap(f"closed_loop_settle_{step_idx}", cur_snap)

        if released or not _verifier_holding(pipeline, object_com_initial=obj_initial):
            reason = "released" if released else "dropped"
            return _finalize_drop_or_release(step_idx, reason=reason)

        camera_data = pipeline.get_camera_data()
        rgb = camera_data["rgb"]
        depth = camera_data["depth"]
        depth_2d = depth.squeeze(-1) if depth.ndim == 3 else depth
        depth_ref = _reference_depth_2d(pipeline, depth_2d)

        frame_for_overlay = (
            cur_snap.rgb if cur_snap is not None
            else np.array(rgb, copy=True)
        )
        com_ground_uv = _sync_current_tile_from_com()
        legal = sorted(legal_moves(current_tile, grid_n, cfg.connectivity) - {"stay"})
        overlay = draw_grid_overlay(
            frame_for_overlay, grid_n, current_tile, legal, goal_tiles,
        )
        if com_ground_uv is not None:
            _draw_com_ground_marker(overlay, com_ground_uv)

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
            if prev.get("wrist_rotation"):
                action = f"wrist_{prev['wrist_rotation']}"
            else:
                action = prev.get("move", "stay")
            history_lines.append(
                f"- step {prev['step']}: at {prev['current_tile']} → "
                f"executed {action} (release={prev.get('release')})"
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
Goal: place the object {screen_goal}.{history_block}

Look at the current image (right) and compare it with the reference (left).
Should the robot open the gripper and release the object RIGHT NOW?

IMPORTANT rules before releasing:
- Use the camera/screen view: left and right are directions in the image, not the robot's body frame.
- The object MUST have been visibly moved from its original position to {screen_goal}.
- Do NOT release if the object appears to be at the same position as in the reference image — it must have traveled a clear distance across the screen.
- Only release when the object is clearly on the other side of the screen compared to where it started.
- {_CLOSED_LOOP_FOV_HINT}

Your final answer must be a JSON object on the last line in this format:
{{"release": true or false, "reason": "<one sentence>"}}"""

        release_response = pipeline._query_vlm(query_image, release_prompt, use_history=False)
        vlm_wants_release = _parse_release_decision(release_response)
        should_release = vlm_wants_release

        if should_release and step_idx < cfg.min_steps_before_release:
            print(f"  [ClosedLoop step {step_idx}] release blocked: min_steps={cfg.min_steps_before_release} not reached")
            should_release = False

        step_record = {
            "question_type": "closed_loop_planner",
            "step": step_idx,
            "current_tile": current_tile,
            "release": should_release,
            "vlm_release": vlm_wants_release,
            "release_response": release_response,
            "timestamp": time.time(),
        }

        print(
            f"  [ClosedLoop step {step_idx}] tile={current_tile} release={should_release}"
        )

        if should_release and not released:
            if not _move_world(
                _tile_to_gripper_goal_world(
                    pipeline, current_tile, waypoint_answer, grid_n, depth_2d, rgb.shape,
                    ground_z=ground_z,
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
to progress the task?
CW = clockwise in the **camera image**, CCW = counterclockwise in the camera image, no = no rotation needed.
- {_CLOSED_LOOP_FOV_HINT}

Your final answer must be a JSON object on the last line in this format:
{{"rotation": "CW" or "CCW" or "no", "reason": "<one sentence>"}}"""

                rotation_response = pipeline._query_vlm(rotation_query_img, rotation_prompt, use_history=False)
                rotation_decision = _parse_rotation_decision(rotation_response)
                print(f"  [ClosedLoop step {step_idx}] wrist_rotation={rotation_decision}")

                if rotation_decision in ("CW", "CCW"):
                    from benchmark.pipeline.questions.action_recognition import (
                        wrist_delta_deg_for_screen_rotation,
                    )

                    pipeline.last_wrist_rotation_decision = rotation_decision
                    cur_quat_np = ee_quat_current[0].cpu().numpy()
                    ee_pos_now = np.asarray(pipeline.get_ee_pose()[0], dtype=np.float64).flatten()[:3]
                    screen_cw = rotation_decision == "CW"
                    delta, positive_is_cw = wrist_delta_deg_for_screen_rotation(
                        pipeline,
                        ee_pos_now,
                        cur_quat_np,
                        screen_cw=screen_cw,
                        magnitude_deg=cfg.wrist_rotation_deg,
                    )
                    if positive_is_cw is not None:
                        print(
                            f"  [ClosedLoop step {step_idx}] wrist delta={delta:+.1f}° "
                            f"(screen {rotation_decision}, world-Z +approach→"
                            f"{'CW' if positive_is_cw else 'CCW'})",
                            flush=True,
                        )
                    else:
                        print(
                            f"  [ClosedLoop step {step_idx}] wrist delta={delta:+.1f}° "
                            f"(screen {rotation_decision}, camera fallback)",
                            flush=True,
                        )
                    new_quat_np = _rotate_quat_around_approach(cur_quat_np, delta)
                    ee_quat_current = torch.tensor(new_quat_np, dtype=torch.float32, device=device).unsqueeze(0)
                    _move_world(ee_pos_now, f"wrist_{rotation_decision}", gripper_open=False, wait_steps=cfg.move_wait_steps)
                    wrist_rotated = True
                    post_rot_snap = capture_settle_snapshot(pipeline)
                    if post_rot_snap is not None:
                        prev_snap = post_rot_snap
                        _record_snap(f"wrist_{rotation_decision}_s{step_idx}", post_rot_snap)
                    if cfg.action_recognition_at_settle and cur_snap is not None and post_rot_snap is not None:
                        from benchmark.pipeline.schedule.at_settle import (
                            run_ar_from_snaps as _run_wrist_ar,
                            _register_ar_pair as _register_wrist_ar_pair,
                        )

                        _wrist_phase = f"wrist_{rotation_decision}_s{step_idx}"
                        if _run_wrist_ar(
                            pipeline,
                            cur_snap,
                            post_rot_snap,
                            move_phase=_wrist_phase,
                            step_idx=step_idx,
                            pair_gap_substeps=0,
                            debug=cfg.action_recognition_debug,
                        ):
                            _register_wrist_ar_pair(
                                used_ar_pairs, cur_snap, post_rot_snap, used_ar_before_ids,
                            )
                            print(
                                f"  [ClosedLoop step {step_idx}] Q4 rotation AR "
                                f"({_wrist_phase})",
                                flush=True,
                            )
                    com_uv = _sync_current_tile_from_com()
                    if com_uv is not None:
                        print(f"  [ClosedLoop] post-rotation tile={current_tile}")
                    # Rotation is atomic — skip move this step.
                    pipeline.question_history.append({
                        "question_type": "wrist_rotation",
                        "step": step_idx,
                        "decision": rotation_decision,
                        "delta_deg": delta,
                        "raw_response": rotation_response,
                    })
                    step_record["wrist_rotation"] = rotation_decision
                    step_record["move"] = f"wrist_{rotation_decision}"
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

A magenta cross shows where the object's center of mass projects onto the ground in the camera view.

Your final answer must be a JSON object on the last line in this format:
{{
  "move": "<tile label or stay>",
  "done": false,
  "success_state": "holding|approaching_goal|over_goal"
}}

Rules:
- "move" must be exactly one legal 2D neighbor or "stay" (no diagonal unless listed).
- Use the camera/screen view: left/right are directions in the image.
- Move toward the goal: {screen_goal} — prioritize moves that bring the object closer to that side of the screen.
- {_CLOSED_LOOP_FOV_HINT}"""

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
        tile_candidates = _sample_tile_keypoints(move, rgb.shape, depth_ref, grid_n, num_samples=4)
        tile_annotated = _annotate_tile_keypoints(
            overlay.copy(), tile_candidates, com_ground_uv=com_ground_uv,
        )
        pipeline._save_image(tile_annotated, f"closed_loop_step_{step_idx}_tile_{move}_keypoints")
        _color_names = ["red", "green", "blue", "yellow"]
        _color_desc = ", ".join(
            f"{_color_names[i]} dot" for i in range(len(tile_candidates))
        )
        kp_prompt = f"""The robot is moving to tile {move}.
The image shows {len(tile_candidates)} candidate placement keypoints ({_color_desc}) within that tile.
A magenta cross marks where the object's center of mass projects onto the ground in the camera view.

Task: {task_description}

Which dot (0={_color_names[0]}, 1={_color_names[1]}, 2={_color_names[2]}, 3={_color_names[3]}) should the object be placed at?
- {_CLOSED_LOOP_FOV_HINT}
Your final answer must be a JSON object on the last line in this format: {{"keypoint": <index 0-{len(tile_candidates)-1}>}}"""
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
            ground_z=ground_z,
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
        com_uv = _sync_current_tile_from_com()
        if com_uv is not None:
            print(f"  [ClosedLoop step {step_idx}] post-move tile={current_tile} (target was {move})")
        ee_pos, ee_quat = pipeline.get_ee_pose()

        post_move_snap = capture_settle_snapshot(pipeline)
        if post_move_snap is not None:
            prev_snap = post_move_snap
            _record_snap(f"closed_loop_move_{step_idx}", post_move_snap)

    print("  [ERROR] closed_loop: max_steps exhausted")
    # Fallback: capture any frames still missing so Q6/Q7 have something to work with
    if pipeline.temporal_order_vqa_enabled:
        if "action_mid_2" not in pipeline.temporal_order_frames:
            pipeline.capture_temporal_order_frame("action_mid_2")
        if "post_place" not in pipeline.temporal_order_frames:
            pipeline.capture_temporal_order_frame("post_place")
        if "terminal" not in pipeline.temporal_order_frames:
            pipeline.capture_temporal_order_frame("terminal")
    _run_episode_ar_backfill_if_needed()
    _record_closed_loop_episode(outcome="max_steps", success=False)
    pipeline.save_execution_video("closed_loop_placement_failed")
    return False
