from __future__ import annotations
import base64
import json
import time
from collections import deque
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

class PlacementMixin:
    # ============ Execution Methods ============

    def _get_tile_center_pixel(self, tile: str, rgb_shape: Tuple[int, int, int]) -> np.ndarray:
        """Get center pixel of a grid tile."""
        h, w = rgb_shape[0], rgb_shape[1]
        col_labels = ['a', 'b', 'c', 'd', 'e']
        row_labels = ['1', '2', '3', '4', '5']
        col = col_labels.index(tile[0])
        row = row_labels.index(tile[1])
        tile_w, tile_h = w // 5, h // 5
        return np.array([col * tile_w + tile_w // 2, row * tile_h + tile_h // 2], dtype=np.float32)

    def _get_tile_depth(self, tile: str, depth_2d: np.ndarray) -> float:
        """Get median depth in a tile region."""
        h, w = depth_2d.shape
        col_labels = ['a', 'b', 'c', 'd', 'e']
        row_labels = ['1', '2', '3', '4', '5']
        col = col_labels.index(tile[0])
        row = row_labels.index(tile[1])
        tile_w, tile_h = w // 5, h // 5
        y1, y2 = row * tile_h, (row + 1) * tile_h
        x1, x2 = col * tile_w, (col + 1) * tile_w
        tile_depths = depth_2d[y1:y2, x1:x2]
        valid_depths = tile_depths[(tile_depths > 0) & np.isfinite(tile_depths)]
        if len(valid_depths) > 0:
            return np.median(valid_depths)
        return 0.6  # Default

    def _deproject_pixel_to_3d(self, pixel: np.ndarray, depth: float) -> np.ndarray:
        """Deproject pixel + depth to 3D point in camera frame.

        IsaacLab/IsaacSim use OpenGL convention: camera looks down -Z axis.
        So positive depth should be negative Z in camera frame.
        """
        fx = self.camera.data.intrinsic_matrices[0, 0, 0].item()
        fy = self.camera.data.intrinsic_matrices[0, 1, 1].item()
        cx = self.camera.data.intrinsic_matrices[0, 0, 2].item()
        cy = self.camera.data.intrinsic_matrices[0, 1, 2].item()

        x, y = pixel
        z = -depth  # Negative Z for OpenGL convention (camera looks down -Z)
        x_cam = (x - cx) * depth / fx
        # OpenGL camera: +Y is up; image pixel-v grows down.
        y_cam = -(y - cy) * depth / fy

        return np.array([x_cam, y_cam, z])

    def _camera_to_world(self, point_cam: np.ndarray) -> np.ndarray:
        """Transform point from camera frame to world frame.

        IsaacLab/IsaacSim use OpenGL convention: camera looks down -Z axis.
        """
        camera_pos = self.camera.data.pos_w[0].cpu().numpy()  # [3]
        # IMPORTANT: For rendered image projection/deprojection, use OpenGL camera quaternion.
        # quat_w_world caused large projection errors against segmentation.
        if hasattr(self.camera.data, "quat_w_opengl"):
            camera_quat = self.camera.data.quat_w_opengl[0].cpu().numpy()  # [4] (w, x, y, z)
        else:
            camera_quat = self.camera.data.quat_w_world[0].cpu().numpy()  # fallback

        # Rotation matrix from quaternion (w, x, y, z)
        from scipy.spatial.transform import Rotation
        R = Rotation.from_quat([camera_quat[1], camera_quat[2], camera_quat[3], camera_quat[0]]).as_matrix()

        # Keep transform convention aligned with position-VQA:
        # world_to_camera uses R.T @ (p_w - t), so inverse is p_w = R @ p_c + t.
        point_world = R @ point_cam + camera_pos

        return point_world

    def execute_placement(self, waypoint_answer: Dict) -> bool:
        """
        Execute placement using two-round waypoint selection.

        Trajectory:
            1. Sample pre_contact_waypoint in pre_contact_tile
            2. Move to pre_contact_waypoint
            3. Move to target_keypoint (selected Q[i])
            4. Release
            5. Move to post_contact_waypoint (sampled from post_contact_tile)

        Args:
            waypoint_answer: Result from ask_placement_question with keys:
                - target_keypoint_2d: [x, y] pixel coordinates
                - target_keypoint_depth: depth value
                - pre_contact_tile: tile to approach from
                - post_contact_tile: tile to exit through

        Returns:
            True if placement successful
        """
        print("[BenchmarkPipeline] Executing placement with two-round waypoints...")

        video_saved = False
        try:
            if self.manip is None:
                print("  [ERROR] No manip object provided")
                return False

            # Get waypoint info
            target_2d = waypoint_answer.get("target_keypoint_2d")
            target_depth = waypoint_answer.get("target_keypoint_depth", 0.6)
            post_tile = waypoint_answer.get("post_contact_tile", "d3")

            if target_2d is None:
                print("  [ERROR] No target_keypoint_2d in waypoint_answer")
                return False

            print(f"  Target keypoint: {target_2d} @ {target_depth:.3f}m")
            print(f"  Post tile: {post_tile}")

            # ============ Get current robot state ============
            device = self.sim.device
            root_state = self.robot.data.root_state_w[:, :7]  # Robot base pose
            ee_pos, ee_quat = self.get_ee_pose()  # Uses pipeline's get_ee_pose method
            ee_quat_current = torch.tensor(ee_quat, dtype=torch.float32, device=device).unsqueeze(0)

            print(f"  [INFO] Current EE position: {ee_pos[:3]}")
            print(f"  [INFO] Waypoints will be visualized with markers in scene")
            # Placement only makes sense if object is currently held.
            obj_now = self.object_prim.data.root_com_pos_w[0, :3].cpu().numpy()
            hold_dist = float(np.linalg.norm(obj_now - ee_pos[:3]))
            hold_ok = False
            try:
                hold_ok = bool(self.manip.holding_is_success()[0].item())
            except Exception:
                hold_ok = False
            print(f"  [INFO] Pre-place hold check: dist={hold_dist:.4f}m, hold_ok={hold_ok}")
            # Elongated / offset-COM grasps: COM can sit far from the EE and still be held.
            # Only hard-abort when the object is **clearly** on/near the table (very low COM z)
            # **and** the EE–COM gap is large.
            if (not hold_ok) and hold_dist > 0.24:
                if obj_now[2] < 0.055:
                    print(
                        "  [ERROR] Object likely dropped (COM very low + far from EE); "
                        "aborting placement."
                    )
                    return False
                print(
                    "  [WARN] Hold check is conservative for this geometry; "
                    "continuing placement."
                )

            camera_data = self.get_camera_data()
            rgb, depth = camera_data["rgb"], camera_data["depth"]
            if depth.ndim == 3:
                depth_2d = depth.squeeze(-1)
            else:
                depth_2d = depth

            # Placement requires a valid grasped-function offset.
            if self.grasp_offset is None or self.function_point_3d is None:
                print("  [ERROR] Missing grasp offset/function point. Aborting placement.")
                return False
            if self.transform_suspect:
                print("  [ERROR] Transform self-check marked this state as inconsistent. Aborting placement.")
                return False

            # Clamp target pixel into image bounds and sanitize depth.
            h, w = depth_2d.shape
            tx = int(np.clip(target_2d[0], 0, w - 1))
            ty = int(np.clip(target_2d[1], 0, h - 1))
            def _median_depth(px: int, py: int, radius: int = 3) -> float | None:
                x0 = max(0, px - radius)
                x1 = min(w, px + radius + 1)
                y0 = max(0, py - radius)
                y1 = min(h, py + radius + 1)
                patch = depth_2d[y0:y1, x0:x1]
                valid = patch[np.isfinite(patch) & (patch > 1e-4)]
                if valid.size == 0:
                    return None
                return float(np.median(valid))

            depth_from_map = _median_depth(tx, ty)
            if not np.isfinite(target_depth) or target_depth <= 0:
                target_depth = depth_from_map if depth_from_map is not None else float(depth_2d[ty, tx])
            if not np.isfinite(target_depth) or target_depth <= 0:
                print("  [ERROR] Invalid target depth for placement")
                return False

            # Target keypoint (already selected by VLM)
            target_pixel = np.array([tx, ty], dtype=np.float32)
            target_point_cam = self._deproject_pixel_to_3d(target_pixel, target_depth)
            target_point_3d = self._camera_to_world(target_point_cam)
            target_point_3d_raw = target_point_3d.copy()

            # 2D alignment with height consistency:
            # keep target pixel (x,y) from VLM, but optionally lock camera-frame z to the
            # current function-point z (translation assumption).
            use_2d_alignment = bool(waypoint_answer.get("enable_2d_alignment", True))
            if use_2d_alignment:
                # Real 2D alignment: keep pixel (u,v), intersect its world ray with the
                # horizontal plane at function-point world z (height consistency).
                cam_origin = self.camera.data.pos_w[0].cpu().numpy()
                ray_point_cam = self._deproject_pixel_to_3d(target_pixel, 1.0)
                ray_point_world = self._camera_to_world(ray_point_cam)
                ray_dir = ray_point_world - cam_origin
                z_plane = float(self.function_point_3d[2])
                if abs(ray_dir[2]) > 1e-6:
                    t_hit = (z_plane - cam_origin[2]) / ray_dir[2]
                    if t_hit > 0:
                        target_point_3d = cam_origin + t_hit * ray_dir
                        print(
                            "  [ALIGN2D] ray-plane alignment at function height: "
                            f"z_plane={z_plane:.4f}, t={t_hit:.4f}"
                        )

            print(f"  Target point: {target_point_3d}")

            # Sample post_contact_waypoint (for exit)
            post_pixel, post_depth = self._sample_waypoint_in_tile(post_tile, rgb.shape, depth_2d)
            post_point_cam = self._deproject_pixel_to_3d(post_pixel, post_depth)
            post_point_3d = self._camera_to_world(post_point_cam)
            print(f"  Post-waypoint: {post_point_3d}")

            # Optional debug/baseline mode: bypass EE planning and place object directly.
            # This gives a pure-render "ideal target" visualization to validate coordinates.
            placement_mode = str(waypoint_answer.get("placement_mode", "ee")).lower()
            if placement_mode in ("pure_render", "pure_render_overlap", "pure_render_com_xy_ground"):
                print("  [PURE_RENDER] Bypassing EE motion; placing object directly.")
                obj_state = self.object_prim.data.root_state_w[:, :7].clone()
                obj_root_now = obj_state[0, :3].detach().cpu().numpy()
                obj_com_now = self.object_prim.data.root_com_pos_w[0, :3].detach().cpu().numpy()
                if placement_mode == "pure_render_com_xy_ground":
                    # New mode: use direct 2D->3D ground point and align object COM.xy only.
                    ground_point_world = np.array(target_point_3d_raw, dtype=np.float64)
                    obj_com_goal = np.array(obj_com_now, dtype=np.float64)
                    obj_com_goal[0] = ground_point_world[0]
                    obj_com_goal[1] = ground_point_world[1]
                    print(
                        "  [PURE_RENDER_COM_XY_GROUND] ground_point_world="
                        f"{ground_point_world}, obj_com_now={obj_com_now}, obj_com_goal={obj_com_goal}"
                    )
                else:
                    if self.function_point_3d is not None:
                        # Align using function->OBJECT_COM relation (same frame as function_point_3d).
                        func_to_obj = obj_com_now - np.array(self.function_point_3d, dtype=np.float64)
                    else:
                        func_to_obj = np.zeros(3, dtype=np.float64)
                        print("  [PURE_RENDER][WARN] function_point_3d missing; using zero function->obj offset.")
                    obj_com_goal = np.array(target_point_3d, dtype=np.float64) + func_to_obj
                # Convert desired COM target to root target with current root->COM offset.
                root_to_com = obj_com_now - obj_root_now
                obj_root_goal = obj_com_goal - root_to_com
                # For overlap mode, explicitly report the expected function-goal coincidence.
                function_goal_world = (
                    np.array(self.function_point_3d, dtype=np.float64)
                    + (obj_com_goal - obj_com_now)
                    if self.function_point_3d is not None
                    else np.array(target_point_3d, dtype=np.float64)
                )
                overlap_error = float(np.linalg.norm(function_goal_world - np.array(target_point_3d, dtype=np.float64)))
                print(
                    "  [PURE_RENDER] obj_com_now="
                    f"{obj_com_now}, target={target_point_3d}, obj_com_goal={obj_com_goal}"
                )
                print(
                    "  [PURE_RENDER] obj_root_now="
                    f"{obj_root_now}, obj_root_goal={obj_root_goal}, root_to_com={root_to_com}"
                )
                print(
                    "  [PURE_RENDER] expected function_goal="
                    f"{function_goal_world}, overlap_error={overlap_error:.6f}m"
                )

                goal_tensor = torch.tensor(obj_root_goal, dtype=torch.float32, device=obj_state.device).unsqueeze(0)
                obj_state[:, :3] = goal_tensor
                env_ids = torch.arange(
                    self.scene.num_envs, dtype=torch.long, device=self.object_prim.device
                )
                self.object_prim.write_root_pose_to_sim(obj_state, env_ids=env_ids)
                self.object_prim.write_data_to_sim()

                # Keep object pinned for debug rendering frames (pure-render baseline),
                # otherwise physics can drift it before we capture overlays/video.
                for _ in range(40):
                    self.object_prim.write_root_pose_to_sim(obj_state, env_ids=env_ids)
                    self.object_prim.write_data_to_sim()
                    self.manip.step()

                debug_points = {
                    "target_world_raw": target_point_3d_raw,
                    "target_world_aligned": target_point_3d,
                    "function_world_raw": self.function_point_3d,
                    "function_world_used": function_goal_world,
                    "ee_world_current": ee_pos[:3],
                    "gripper_target_world": ee_pos[:3],
                    "post_gripper_target_world": post_point_3d,
                    "object_com_goal_world": obj_com_goal,
                    "object_root_goal_world": obj_root_goal,
                    "function_goal_world": function_goal_world,
                }
                self._save_placement_debug_points(debug_points)
                if placement_mode == "pure_render_overlap":
                    pure_name = "placement_pure_render_overlap"
                elif placement_mode == "pure_render_com_xy_ground":
                    pure_name = "placement_pure_render_com_xy_ground"
                else:
                    pure_name = "placement_pure_render"
                self.save_execution_video(pure_name)
                print("  [PURE_RENDER] Placement complete.")
                return True

            if placement_mode == "ee_com_xy_ground":
                # New real-motion mode:
                # 1) deproject target 2D to 3D ground point
                # 2) enforce object COM.xy -> that ground point
                # 3) convert this COM goal into function-goal for EE planning
                obj_com_now = self.object_prim.data.root_com_pos_w[0, :3].detach().cpu().numpy()
                ground_point_world = np.array(target_point_3d_raw, dtype=np.float64)
                if self.function_point_3d is not None:
                    func_to_obj = obj_com_now - np.array(self.function_point_3d, dtype=np.float64)
                    obj_com_goal = np.array(obj_com_now, dtype=np.float64)
                    obj_com_goal[0] = ground_point_world[0]
                    obj_com_goal[1] = ground_point_world[1]
                    target_point_3d = obj_com_goal - func_to_obj
                    print(
                        "  [EE_COM_XY_GROUND] ground_point_world="
                        f"{ground_point_world}, obj_com_now={obj_com_now}, "
                        f"obj_com_goal={obj_com_goal}, function_goal={target_point_3d}"
                    )
                else:
                    target_point_3d = np.array(target_point_3d_raw, dtype=np.float64)
                    print(
                        "  [EE_COM_XY_GROUND][WARN] function_point_3d missing; "
                        "falling back to raw target point."
                    )

            # ============ Calculate gripper target using grasp offset ============
            # Goal: move function_point to target_keypoint
            # gripper_target = target_keypoint + (gripper - function_point)_at_grasp

            offset_pos = self.grasp_offset
            gripper_target = target_point_3d + offset_pos

            # Prefer rigid offset mapping from EE-local frame when available.
            # This avoids frame inconsistency when world-frame offset drifts.
            if self.grasp_offset_local is not None:
                try:
                    from scipy.spatial.transform import Rotation
                    ee_rot_now = Rotation.from_quat(
                        [ee_quat[1], ee_quat[2], ee_quat[3], ee_quat[0]]
                    ).as_matrix()
                    func_vec_world = ee_rot_now @ self.grasp_offset_local  # function - ee
                    offset_pos = -func_vec_world  # ee - function
                    gripper_target = target_point_3d + offset_pos
                except Exception:
                    pass

            # Release height policy (requested):
            # target_ground_z + grasp-time gripper clearance + 3cm.
            target_ground_z = float(target_point_3d_raw[2])
            grasp_clearance_z = float(max(offset_pos[2], 0.0))
            release_extra_clearance = float(waypoint_answer.get("release_extra_clearance", 0.03))
            gripper_target[2] = target_ground_z + grasp_clearance_z + release_extra_clearance

            print(f"  Grasp offset (Δz): {offset_pos[2]:.4f}m")
            print(f"  Target ground z(raw): {target_ground_z:.4f}m")
            print(f"  Grasp clearance z: {grasp_clearance_z:.4f}m")
            print(f"  Release extra clearance: {release_extra_clearance:.4f}m")
            print(f"  Gripper target z: {gripper_target[2]:.4f}m")

            # ============ Execute Trajectory ============
            from isaaclab.utils.math import subtract_frame_transforms

            print(f"  Current EE: {ee_pos[:3]}")
            print(f"  Target EE (gripper_target): {gripper_target[:3]}")
            print(f"  Distance: {np.linalg.norm(gripper_target[:3] - ee_pos[:3]):.3f}m")
            # Debug check: expected function point after move should project near target pixel.
            expected_function_world = gripper_target - offset_pos
            expected_function_cam = self._world_to_camera(expected_function_world)
            fx = self.camera.data.intrinsic_matrices[0, 0, 0].item()
            fy = self.camera.data.intrinsic_matrices[0, 1, 1].item()
            cx = self.camera.data.intrinsic_matrices[0, 0, 2].item()
            cy = self.camera.data.intrinsic_matrices[0, 1, 2].item()
            if expected_function_cam[2] < -1e-6:
                exp_u = fx * (expected_function_cam[0] / (-expected_function_cam[2])) + cx
                exp_v = cy - fy * (expected_function_cam[1] / (-expected_function_cam[2]))
                print(
                    f"  [ALIGN2D-CHECK] expected function pixel=({exp_u:.1f},{exp_v:.1f}), "
                    f"target pixel=({tx},{ty})"
                )

            post_gripper_target = post_point_3d + offset_pos
            debug_points = {
                "target_world_raw": target_point_3d_raw,
                "target_world_aligned": target_point_3d,
                "function_world_raw": self.function_point_3d,
                "function_world_used": (gripper_target - offset_pos),
                "ee_world_current": ee_pos[:3],
                "gripper_target_world": gripper_target,
                "post_gripper_target_world": post_gripper_target,
            }
            self._save_placement_debug_points(debug_points)

            def _move_world(
                goal_world: np.ndarray,
                tag: str,
                gripper_open: bool = False,
                wait_steps: int = 30,
            ) -> bool:
                b_pose = int(root_state.shape[0])
                goal_t = torch.from_numpy(goal_world.astype(np.float32)).unsqueeze(0).to(device)
                goal_t_b = goal_t.expand(b_pose, -1)
                ee_quat_b = ee_quat_current.expand(b_pose, -1).contiguous()
                p_b, q_b = subtract_frame_transforms(
                    root_state[:, :3], root_state[:, 3:7], goal_t_b, ee_quat_b
                )
                print(f"  [MOVE] {tag}: {goal_world[:3]}")
                from benchmark.pipeline.schedule.at_settle import (
                    FloatingAtSettleContext,
                    capture_pre_move_snapshot,
                    run_floating_at_settle,
                )
                rgb_pre, ee_pre, tip_pre, uv_pre = capture_pre_move_snapshot(self)
                _res = self.manip.move_to(p_b, q_b, gripper_open=gripper_open)
                if isinstance(_res, tuple) and len(_res) == 2:
                    _jp, _success = _res
                    if torch.any(_success == False):
                        return False
                self.manip.wait(gripper_open=gripper_open, steps=int(wait_steps))
                _step = len(self.execution_history)
                run_floating_at_settle(
                    self,
                    FloatingAtSettleContext(
                        step_idx=_step,
                        phase=f"placement_{tag}",
                        rgb_before=rgb_pre,
                        ee_before=ee_pre,
                        tip_before=tip_pre,
                        uv_before=uv_pre,
                        task_description=str(
                            getattr(self, "forward_dynamics_task_description", "") or ""
                        ),
                        spatial=True,
                        point_labeling=True,
                        action_recognition=True,
                        action_recognition_debug=bool(
                            getattr(self, "action_recognition_debug", False)
                        ),
                        forward_dynamics=False,
                        forward_dynamics_only_first=True,
                        point_labeling_while_holding=not gripper_open,
                        task_completion=bool(getattr(self, "floating_questions_at_settle", False)),
                        task_completion_gt="in_progress",
                    ),
                    point_labeling_rng=np.random.default_rng(43 + _step),
                )
                return True

            # Stage A: approach above target first to improve MP success.
            approach = gripper_target.copy()
            approach[2] = max(float(ee_pos[2]), float(gripper_target[2] + 0.12))

            _q9_hook_active = False
            if bool(self.forward_dynamics_flag) and not bool(
                getattr(self, "floating_questions_at_settle", False)
            ):
                from benchmark.pipeline.questions.forward_dynamics.question import make_forward_dynamics_approach_hook

                self.manip.set_mid_move_to_ik_hook(
                    make_forward_dynamics_approach_hook(
                        self,
                        self.forward_dynamics_task_description or "",
                        n_fires=5,
                        ik_steps_est=150,
                        ee_dist_threshold=0.40,
                    )
                )
                _q9_hook_active = True

            try:
                _approach_ok = _move_world(approach, "approach")
            finally:
                if _q9_hook_active:
                    self.manip.clear_mid_move_to_ik_hook()

            if not _approach_ok:
                print("  [ERROR] Move-to-approach failed; aborting placement.")
                return False

            # Wait longer after arriving at target area (before descend).
            wait_at_target_steps = int(waypoint_answer.get("wait_at_target_steps", 40))
            if wait_at_target_steps > 0:
                print(f"  [WAIT] at_target_steps={wait_at_target_steps}")
                self.manip.wait(gripper_open=False, steps=wait_at_target_steps)

            # Forward dynamics at settle (replaces mid-IK Q5 hook when floating_questions_at_settle).
            if bool(getattr(self, "floating_questions_at_settle", False)) and bool(
                self.forward_dynamics_flag
            ):
                from benchmark.pipeline.schedule.at_settle import (
                    FloatingAtSettleContext,
                    run_floating_at_settle,
                )

                run_floating_at_settle(
                    self,
                    FloatingAtSettleContext(
                        step_idx=0,
                        phase="placement_at_goal",
                        task_description=self.forward_dynamics_task_description or "",
                        spatial=False,
                        point_labeling=True,
                        action_recognition=False,
                        forward_dynamics=True,
                        forward_dynamics_only_first=True,
                        task_completion=bool(getattr(self, "floating_questions_at_settle", False)),
                        task_completion_gt="in_progress",
                    ),
                    forward_dynamics_rng=np.random.default_rng(46),
                )

            # Q6 frame: frame 1 — stable over goal (avoid mid-trajectory FOV when object can leave the frame)
            if self.temporal_order_vqa_enabled:
                self.capture_temporal_order_frame("action_mid_1")

            # Stage B: single descend step (requested).
            if not _move_world(gripper_target, "descend_final", wait_steps=6):
                print("  [ERROR] Descend-to-release failed; aborting placement.")
                return False

            # Wait longer after put-down, then open gripper.
            wait_after_putdown_steps = int(
                waypoint_answer.get(
                    "wait_after_putdown_steps",
                    waypoint_answer.get("wait_after_descend_steps", 35),
                )
            )
            if wait_after_putdown_steps > 0:
                print(f"  [WAIT] after_putdown_steps={wait_after_putdown_steps}")
                self.manip.wait(gripper_open=False, steps=wait_after_putdown_steps)

            # Q6 frame: frame 2 — object on table, gripper still closed (before FOV/empty-table artifacts from mid-trajectory)
            if self.temporal_order_vqa_enabled:
                self.capture_temporal_order_frame("action_mid_2")

            # Step 3: Release object
            print(f"  [2/2] Releasing object...")
            self.manip.wait(gripper_open=True, steps=8)

            # Wait after gripper opens, then lift/retreat.
            wait_after_release_steps = int(waypoint_answer.get("wait_after_release_steps", 20))
            if wait_after_release_steps > 0:
                print(f"  [WAIT] after_release_steps={wait_after_release_steps}")
                self.manip.wait(gripper_open=True, steps=wait_after_release_steps)

            # Step 4: Post-contact retreat (was previously missing execution).
            post_retreat = post_gripper_target.copy()
            post_retreat[2] = max(
                float(post_retreat[2] + 0.10),   # raise over local post point
                float(gripper_target[2] + 0.08), # avoid scraping right after release
                float(ee_pos[2]),                # do not dip below current ee height
            )
            if not _move_world(post_retreat, "post_contact", gripper_open=True):
                print("  [WARN] Post-contact retreat failed after release.")

            # Final static hold for clearer end-state in video.
            final_static_steps = int(waypoint_answer.get("final_static_steps", 30))
            if final_static_steps > 0:
                print(f"  [WAIT] final_static_steps={final_static_steps}")
                self.manip.wait(gripper_open=True, steps=final_static_steps)

            if self.temporal_order_vqa_enabled:
                self.capture_temporal_order_frame("post_place")

            obj_final = self.get_object_pose()[:3]
            print(f"  ✓ Placement complete")
            print(f"    Object final: {obj_final}")
            print(f"    Target was: {target_point_3d}")

            # Save video
            self.save_execution_video("placement")
            video_saved = True

            return True

        except Exception as e:
            print(f"  [ERROR] Placement failed: {e}")
            import traceback
            traceback.print_exc()

            # Still try to save video even on failure
            self.save_execution_video("placement_failed")
            video_saved = True

            return False
        finally:
            # Early returns inside ``try`` skip explicit saves — still dump whatever RGB
            # was recorded (e.g. pre-place abort) so benchmarks always get an MP4 artifact.
            if not video_saved and self.manip is not None:
                rgb_frames = self.manip.save_dict.get("rgb", [])
                if len(rgb_frames) > 0:
                    try:
                        self.save_execution_video("placement_aborted")
                    except Exception:  # noqa: BLE001
                        pass

