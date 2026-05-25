"""
Unified Benchmark Pipeline for VLM Questions

This module provides a unified pipeline for executing various question types
in the benchmark system. Similar to sim_heuristic_manip.py but designed
for dynamic question asking during manipulation tasks.

Usage:
    pipeline = BenchmarkPipeline(sim, scene, config)
    pipeline.reset()

    # Ask questions as needed
    grasp_answer = pipeline.ask_grasp_question(candidates)
    # Main line: two-round pick-place OR closed-loop (--closed-loop-placement)
    placement_answer = pipeline.ask_placement_question("Place to the right")
    pipeline.execute_placement(placement_answer)
    # Closed-loop: ask_function_point_question + run_closed_loop_placement(...)
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from collections import deque
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
import torch
import cv2
from PIL import Image
from io import BytesIO

# IsaacLab imports
from isaaclab.utils.math import subtract_frame_transforms

# benchmark/pipeline/ → benchmark/ → OpenReal2Sim/
_project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_project_root / "benchmark" / "sim_env"))



from benchmark.pipeline.vlm_mixin import VLMMixin
from benchmark.pipeline.camera_mixin import CameraMixin
from benchmark.pipeline.visualizer_mixin import VisualizerMixin
from benchmark.pipeline.placement_mixin import PlacementMixin


class BenchmarkPipeline(CameraMixin, VLMMixin, VisualizerMixin, PlacementMixin):
    """
    Unified benchmark pipeline for VLM question answering.

    Responsibilities kept here:
    - __init__ / state initialisation
    - EE and object pose queries
    - Grasp offset recording
    - Temporal-order frame capture
    - Question methods (grasp MCQ, function-point, placement two-round)
    - Result saving

    Camera data, VLM communication, visualisation helpers, and placement
    execution are in their respective mixin modules.
    """
    def __init__(
        self,
        sim,
        scene,
        robot,
        object_prim,
        camera,
        sim_cfgs: Dict = None,
        vlm_url: str = "http://localhost:5000",
        output_dir: str = "output",
        manip=None
    ):
        """
        Initialize the benchmark pipeline.

        Args:
            sim: IsaacSim simulation instance
            scene: Scene instance
            robot: Robot instance
            object_prim: Object primitive to manipulate
            camera: Camera sensor
            sim_cfgs: Simulation configurations
            vlm_url: VLM server URL
            output_dir: Output directory for results
            manip: HeuristicManipulation instance for executing actions
        """
        self.sim = sim
        self.scene = scene
        self.robot = robot
        self.object_prim = object_prim
        self.camera = camera
        self.sim_cfgs = sim_cfgs or {}
        self.vlm_url = vlm_url
        self.manip = manip
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Robot configuration
        self.robot_entity_cfg = sim_cfgs.get("robot_cfg", {})
        self.gripper_cfg = sim_cfgs.get("gripper_cfg", {})

        # Camera intrinsics
        cam_cfg = sim_cfgs.get("cam_cfg", {})
        self.fx, self.fy = cam_cfg.get("fx", 538.23), cam_cfg.get("fy", 537.52)
        self.cx, self.cy = cam_cfg.get("cx", 295.5), cam_cfg.get("cy", 166.0)
        self.cam_pos = np.array(cam_cfg.get("camera_position", [0.126, -0.713, 0.515]))
        self.cam_quat = np.array(cam_cfg.get("camera_heading_wxyz", [0.5, 0, 0, 0.866]))

        # State tracking
        self.current_step = 0
        self.question_history = []
        self.execution_history = []

        # Multi-turn VLM conversation (user/assistant pairs with optional images)
        self.vlm_conversation_history: list[dict] = []
        self.vlm_history_max_turns: int = 24  # user+assistant entries (12 rounds)

        # VLM query logging
        self.vlm_queries = []  # List of (timestamp, prompt, response, image_path)

        # Grasp state: stores relative offset between gripper and function point
        self.grasp_offset = None  # (position_offset, rotation_offset) after grasp
        self.grasp_offset_local = None  # function point offset in EE-local frame
        self.function_point_3d = None  # Where the function point is in world frame
        self.grasp_time_ee_pose = None  # EE pose at time of grasp
        self.placement_debug_points = None  # Latest placement points for video overlays
        self.transform_suspect = False  # Set true when world<->camera self-check fails

        # Q4 action recognition: fires at settle nodes (pre-move → post-settle frame pair).
        # ``action_recognition_frequency`` = fire every N settle nodes (1 = every settle).
        self.action_recognition_flag: bool = False
        self.action_recognition_frequency: int = 1
        self.action_recognition_debug: bool = False
        self.action_recognition_save_review: bool = True

        # Temporal ordering: one 4-way MCQ / episode on temporal order of five stage frames
        self.temporal_order_vqa_enabled = True
        self.temporal_order_frames: Dict[str, np.ndarray] = {}
        self.grasping_snap: Optional[Any] = None  # SettleSnapshot at gripper-close (Q4 step -1)

        # Clean-scene depth maps (robot absent / pre-task) for closed-loop keypoint deprojection.
        self.initial_depth: Optional[np.ndarray] = None
        self.q1_depth: Optional[np.ndarray] = None

        # Q7 task completion is floating at settle (Q2–Q5 bundle); see at_settle.py.

        # Forward dynamics: inline VQA when ``forward_dynamics_flag`` is set (CLI ``--forward-dynamics``).
        self.forward_dynamics_flag: bool = False
        self.forward_dynamics_debug: bool = False
        self.forward_dynamics_task_description: str = ""

        # When True: spatial / point / action / forward-dynamics at settle nodes only (no IK hooks, no PHASE 2 batch).
        self.floating_questions_at_settle: bool = False
        self.settle_scene: Any = None
        self.settle_task_config: Optional[Dict] = None
        self.settle_task_key: str = ""
        self.question_seed: Optional[int] = None  # Q1/Q6/AR shuffle; set per VLM run

        print(f"[BenchmarkPipeline] Initialized with VLM server at {vlm_url}")

    # ============ Core Capabilities ============

    def reset(self) -> None:
        """Reset the simulation to initial state."""
        print("[BenchmarkPipeline] Resetting simulation...")
        self.current_step = 0
        # Reset would depend on the specific sim setup
        # This is a placeholder
        self.sim.reset()

    def get_ee_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get current end-effector pose.

        Returns:
            (position, quaternion) where position is (3,) and quaternion is (4,) wxyz
        """
        # IMPORTANT: Keep EE definition consistent with motion controller.
        # BaseSimulator/HeuristicManipulation uses:
        #   robot.data.body_state_w[:, robot_entity_cfg.body_ids[0], 0:7]
        # so we should prefer the same frame here.
        if (
            self.manip is not None
            and hasattr(self.manip, "robot_entity_cfg")
            and hasattr(self.manip.robot_entity_cfg, "body_ids")
            and len(self.manip.robot_entity_cfg.body_ids) > 0
        ):
            ee_idx = int(self.manip.robot_entity_cfg.body_ids[0])
            body_state_w = self.robot.data.body_state_w
            if body_state_w.dim() >= 3 and 0 <= ee_idx < body_state_w.shape[1]:
                ee_state = body_state_w[:, ee_idx, :7]
                pos = ee_state[:, :3].cpu().numpy()[0]
                quat = ee_state[:, 3:7].cpu().numpy()[0]
                return pos.copy(), quat.copy()

        # Fallback to explicit EE fields when available.
        if hasattr(self.robot.data, "ee_com_w"):
            ee_pos = self.robot.data.ee_com_w[0, :3].cpu().numpy()
            if hasattr(self.robot.data, "ee_quat_w"):
                ee_quat = self.robot.data.ee_quat_w[0, :4].cpu().numpy()
            elif hasattr(self.robot.data, "ee_state_w"):
                ee_quat = self.robot.data.ee_state_w[0, 3:7].cpu().numpy()
            else:
                # Keep orientation fallback consistent with current hand body state.
                ee_quat = self.robot.data.body_state_w[0, 0, 3:7].cpu().numpy()
            return ee_pos.copy(), ee_quat.copy()

        if hasattr(self.robot.data, "ee_pos_w"):
            ee_pos = self.robot.data.ee_pos_w[0, :3].cpu().numpy()
            if hasattr(self.robot.data, "ee_quat_w"):
                ee_quat = self.robot.data.ee_quat_w[0, :4].cpu().numpy()
            elif hasattr(self.robot.data, "ee_state_w"):
                ee_quat = self.robot.data.ee_state_w[0, 3:7].cpu().numpy()
            else:
                ee_quat = self.robot.data.body_state_w[0, 0, 3:7].cpu().numpy()
            return ee_pos.copy(), ee_quat.copy()

        # Fallback: locate hand body index instead of blindly taking body 0.
        body_state_w = self.robot.data.body_state_w
        hand_idx = None
        if hasattr(self.robot, "body_names"):
            body_names = [str(n) for n in self.robot.body_names]
            if "panda_hand" in body_names:
                hand_idx = body_names.index("panda_hand")
            else:
                for i, name in enumerate(body_names):
                    lower = name.lower()
                    if "hand" in lower or "ee" in lower:
                        hand_idx = i
                        break
        if hand_idx is None:
            hand_idx = 0
        ee_state = body_state_w[:, hand_idx, :7]
        pos = ee_state[:, :3].cpu().numpy()[0]
        quat = ee_state[:, 3:7].cpu().numpy()[0]
        return pos.copy(), quat.copy()

    def get_object_pose(self) -> np.ndarray:
        """Get current object pose (position only) using center of mass."""
        return self.object_prim.data.root_com_pos_w[0, :3].cpu().numpy().copy()

    def get_object_map(self) -> Dict[str, Any]:
        """Canonical object-identity map (prim/oid/display), built once and cached.

        Single source of truth for which object is which across Q1/Q2/Q3.
        """
        cached = getattr(self, "_object_map", None)
        if cached is not None:
            return cached
        from benchmark.pipeline.object_identity import build_object_map
        task_config = getattr(self, "settle_task_config", None)
        self._object_map = build_object_map(task_config)
        return self._object_map


    def wait(self, gripper_open: bool, steps: int = 10) -> None:
        """Wait for specified steps with gripper in given state."""
        for _ in range(steps):
            self.sim.step()

    def move_to(self, target_pos, target_quat, gripper_open: bool = False) -> bool:
        """
        Move end-effector to target pose.

        This is a simplified version - real implementation would use
        motion planning or IK.
        """
        # Placeholder - would use actual motion planning
        self.sim.step()
        return True

    # ============ Grasp and Manipulation ============

    def grasp_object(self, grasp_idx: int = 0) -> bool:
        """
        Execute grasp on the object.

        Args:
            grasp_idx: Index of grasp to use

        Returns:
            True if grasp successful
        """
        print(f"[BenchmarkPipeline] Executing grasp #{grasp_idx}...")

        # This would load grasp from file and execute
        # For now, just a placeholder
        ee_pos_before, ee_quat_before = self.get_ee_pose()
        obj_pos_before = self.get_object_pose()

        print(f"  EE before: {ee_pos_before}")
        print(f"  Object before: {obj_pos_before}")

        # Simulate grasp (in real implementation, this would call
        # the grasp execution from sim_heuristic_manip)
        for _ in range(50):
            self.sim.step()

        obj_pos_after = self.get_object_pose()
        print(f"  Object after: {obj_pos_after}")

        # Check if object moved (grasp successful)
        grasp_success = np.linalg.norm(obj_pos_after - obj_pos_before) > 0.01

        if grasp_success:
            print("  ✓ Grasp successful")
        else:
            print("  ✗ Grasp failed")

        return grasp_success

    def lift_object(self, height: float = 0.15) -> None:
        """Lift the grasped object by specified height."""
        print(f"[BenchmarkPipeline] Lifting object by {height}m...")

        ee_pos, ee_quat = self.get_ee_pose()
        ee_pos[2] += height

        # Would execute motion to lift
        for _ in range(30):
            self.sim.step()

        print(f"  EE after lift: {self.get_ee_pose()[0]}")

    def record_grasp_offset(self, function_point_2d: np.ndarray, function_depth: float) -> None:
        """
        Record the relative offset between gripper and function point after grasp.

        Args:
            function_point_2d: Function point in camera image [x, y]
            function_depth: Depth at function point
        """
        # Get current EE pose (gripper pose)
        ee_pos, ee_quat = self.get_ee_pose()

        print(f"[DEBUG] EE position: {ee_pos}, z={ee_pos[2]:.4f}")

        # Refine function depth from current depth+segmask around selected pixel.
        # This is more stable than trusting a single pixel or falling back to COM.
        refined_depth = None
        try:
            cam_data = self.get_camera_data()
            depth = cam_data["depth"]
            segmask = cam_data.get("segmask", None)
            if depth.ndim == 3:
                depth_2d = depth.squeeze(-1)
            else:
                depth_2d = depth
            h, w = depth_2d.shape
            px = int(np.clip(function_point_2d[0], 0, w - 1))
            py = int(np.clip(function_point_2d[1], 0, h - 1))
            r = 8
            x0, x1 = max(0, px - r), min(w, px + r + 1)
            y0, y1 = max(0, py - r), min(h, py + r + 1)
            patch_d = depth_2d[y0:y1, x0:x1]
            valid = np.isfinite(patch_d) & (patch_d > 1e-4)
            if segmask is not None and isinstance(segmask, np.ndarray) and segmask.shape[:2] == depth_2d.shape:
                patch_m = segmask[y0:y1, x0:x1] > 0
                valid = valid & patch_m
            vals = patch_d[valid]
            if vals.size > 0:
                refined_depth = float(np.median(vals))
                print(
                    "[INFO] Function depth refined from local patch: "
                    f"{refined_depth:.4f} (input={float(function_depth):.4f})"
                )
        except Exception as e:
            print(f"[WARN] Failed to refine function depth from patch: {e}")

        if refined_depth is not None:
            function_depth = refined_depth

        # Deproject function point to 3D (camera frame)
        function_point_cam = self._deproject_pixel_to_3d(function_point_2d, function_depth)
        print(f"[DEBUG] Function point (camera): {function_point_cam}")

        # Transform to world frame (using fixed rotation with R.T)
        function_point_3d = self._camera_to_world(function_point_cam)
        print(f"[DEBUG] Function point (world): {function_point_3d}, z={function_point_3d[2]:.4f}")

        # Calculate offset: gripper to function point
        offset_pos = ee_pos - function_point_3d
        obj_pos = self.object_prim.data.root_com_pos_w[0, :3].cpu().numpy()
        func_obj_dist = float(np.linalg.norm(function_point_3d - obj_pos))
        # Also store function offset in EE-local frame for rigid transform consistency.
        # local_func_offset means: function_world = ee_world + R_ee @ local_func_offset
        try:
            from scipy.spatial.transform import Rotation
            ee_rot = Rotation.from_quat([ee_quat[1], ee_quat[2], ee_quat[3], ee_quat[0]]).as_matrix()
            local_func_offset = ee_rot.T @ (function_point_3d - ee_pos)
        except Exception:
            local_func_offset = None

        # Sanity checks for bad deprojection:
        # 1) function point should usually be below gripper after grasp
        # 2) function point should stay close to object COM
        if offset_pos[2] < 0 or func_obj_dist > 0.25:
            print(
                "[WARNING] Function point deprojection inconsistent "
                f"(offset_z={offset_pos[2]:.4f}, dist_to_obj={func_obj_dist:.4f})."
            )
            # Try to recover using the latest depth map around the selected pixel
            # before falling back to object COM.
            recovered = False
            try:
                cam_data = self.get_camera_data()
                depth = cam_data["depth"]
                if depth.ndim == 3:
                    depth_2d = depth.squeeze(-1)
                else:
                    depth_2d = depth
                h, w = depth_2d.shape
                px = int(np.clip(function_point_2d[0], 0, w - 1))
                py = int(np.clip(function_point_2d[1], 0, h - 1))
                r = 4
                x0, x1 = max(0, px - r), min(w, px + r + 1)
                y0, y1 = max(0, py - r), min(h, py + r + 1)
                patch = depth_2d[y0:y1, x0:x1]
                valid = patch[np.isfinite(patch) & (patch > 1e-4)]
                if valid.size > 0:
                    refined_depth = float(np.median(valid))
                    func_cam_refined = self._deproject_pixel_to_3d(
                        np.array([px, py], dtype=np.float32),
                        refined_depth,
                    )
                    func_world_refined = self._camera_to_world(func_cam_refined)
                    refined_offset = ee_pos - func_world_refined
                    refined_dist = float(np.linalg.norm(func_world_refined - obj_pos))
                    if refined_offset[2] >= -1e-3 and refined_dist <= 0.35:
                        function_point_3d = func_world_refined
                        offset_pos = refined_offset
                        recovered = True
                        print(
                            "[INFO] Recovered function point from live depth patch: "
                            f"depth={refined_depth:.4f}, dist_to_obj={refined_dist:.4f}"
                        )
            except Exception as e:
                print(f"[WARN] Function-point depth recovery failed: {e}")

            if not recovered:
                print("[WARNING] Using object COM as function-point fallback.")
                function_point_3d = obj_pos.copy()
                offset_pos = ee_pos - function_point_3d

            if local_func_offset is not None:
                try:
                    local_func_offset = ee_rot.T @ (function_point_3d - ee_pos)
                except Exception:
                    local_func_offset = None

        # Store
        self.grasp_time_ee_pose = (ee_pos.copy(), ee_quat.copy())
        self.function_point_3d = function_point_3d
        self.grasp_offset = offset_pos
        self.grasp_offset_local = local_func_offset

        # Self-check transform consistency:
        # project current object COM(world) to image and compare with segmask centroid.
        try:
            cam_data = self.get_camera_data()
            segmask = cam_data.get("segmask", None)
            if isinstance(segmask, np.ndarray) and segmask.ndim == 2 and np.count_nonzero(segmask) > 0:
                ys, xs = np.where(segmask > 0)
                seg_cx = float(np.mean(xs))
                seg_cy = float(np.mean(ys))
                x_min, x_max = int(xs.min()), int(xs.max())
                y_min, y_max = int(ys.min()), int(ys.max())
                obj_cam = self._world_to_camera(obj_pos)
                if obj_cam[2] < -1e-6:
                    fx = self.camera.data.intrinsic_matrices[0, 0, 0].item()
                    fy = self.camera.data.intrinsic_matrices[0, 1, 1].item()
                    cx = self.camera.data.intrinsic_matrices[0, 0, 2].item()
                    cy = self.camera.data.intrinsic_matrices[0, 1, 2].item()
                    obj_u = float(fx * (obj_cam[0] / (-obj_cam[2])) + cx)
                    obj_v = float(cy - fy * (obj_cam[1] / (-obj_cam[2])))
                    px_err = float(np.linalg.norm(np.array([obj_u - seg_cx, obj_v - seg_cy], dtype=np.float64)))
                    print(
                        f"[CHECK] Obj COM projection=({obj_u:.1f},{obj_v:.1f}), "
                        f"seg centroid=({seg_cx:.1f},{seg_cy:.1f}), px_err={px_err:.1f}, "
                        f"bbox=({x_min},{y_min})-({x_max},{y_max})"
                    )
                    # COM projection may be far from visible silhouette centroid for elongated objects.
                    # Use a conservative suspect flag only when clearly inconsistent.
                    in_bbox_margin = (
                        (x_min - 60.0) <= obj_u <= (x_max + 60.0)
                        and (y_min - 60.0) <= obj_v <= (y_max + 60.0)
                    )
                    self.transform_suspect = (not in_bbox_margin) and (px_err > 220.0)
                    if self.transform_suspect:
                        print(
                            "[ERROR] Transform self-check failed: object COM projection far from segmask. "
                            "Coordinate pipeline likely inconsistent."
                        )
                    else:
                        print("[CHECK] Transform self-check passed (or within conservative tolerance).")
                else:
                    self.transform_suspect = True
                    print("[ERROR] Transform self-check failed: object COM is behind camera in camera frame.")
            else:
                self.transform_suspect = True
                print("[ERROR] Transform self-check failed: invalid or empty segmask.")
        except Exception as e:
            self.transform_suspect = True
            print(f"[ERROR] Transform self-check exception: {e}")

        print(f"[BenchmarkPipeline] Recorded grasp offset:")
        print(f"  EE position z: {ee_pos[2]:.4f}")
        print(f"  Function point z: {function_point_3d[2]:.4f}")
        print(f"  Offset z: {offset_pos[2]:.4f}m")

    def record_com_offset(self) -> None:
        """Record EE-to-COM offset for COM placement mode. No VLM or pixel needed."""
        ee_pos, ee_quat = self.get_ee_pose()
        obj_com = self.object_prim.data.root_com_pos_w[0, :3].detach().cpu().numpy()
        self.grasp_offset = ee_pos - obj_com
        self.function_point_3d = None  # COM mode: no function point
        self.grasp_offset_local = None
        print(f"[BenchmarkPipeline] COM offset recorded: ee={ee_pos}, com={obj_com}, offset={self.grasp_offset}")

    @staticmethod
    def _q7_rgb_is_informative(rgb: np.ndarray) -> bool:
        """
        Reject near-uniform / empty buffers so Q6 never stores a non-frame.
        (Does not model object in FOV; only catches degenerate camera output.)
        """
        if rgb is None or rgb.size == 0:
            return False
        g = np.asarray(rgb, dtype=np.float64).mean(axis=-1) if rgb.ndim == 3 else np.asarray(
            rgb, dtype=np.float64
        )
        if g.size < 16:
            return False
        if float(np.std(g)) < 1.5:
            return False
        if float(g.max() - g.min()) < 2.0:
            return False
        h, w = g.shape[0], g.shape[1]
        m0, m1 = h // 5, 4 * h // 5
        n0, n1 = w // 5, 4 * w // 5
        c = g[m0:m1, n0:n1]
        lap = cv2.Laplacian(c.astype(np.float32), cv2.CV_32F)
        if float(lap.var()) < 5.0:
            return False
        return True

    def capture_temporal_order_frame(self, slot: str) -> None:
        """
        Store one camera RGB for Q6 temporal ordering. Skips writing if the buffer looks
        degenerate after a few re-grabs; that slot is then left unset.
        """
        if not getattr(self, "temporal_order_vqa_enabled", False):
            return
        if slot not in (
            "initial",
            "pre_grasp",
            "grasping",
            "post_lift",
            "action_mid_1",
            "action_mid_2",
            "post_place",
            "post_lift_final",
            "terminal",
        ) and not slot.startswith("settle_"):
            return
        max_tries = 6
        for attempt in range(max_tries):
            try:
                rgb = self.get_camera_data()["rgb"]
                rgb = np.array(rgb, copy=True)
            except Exception as e:  # noqa: BLE001
                print(f"    [WARN] Q6 frame capture {slot} attempt {attempt + 1}: {e}")
                if self.manip is not None and attempt + 1 < max_tries:
                    for _ in range(3):
                        self.manip.step()
                continue
            if self._q7_rgb_is_informative(rgb):
                self.temporal_order_frames[slot] = rgb
                if attempt > 0:
                    print(f"    [INFO] Q6 frame {slot}: accepted on attempt {attempt + 1}")
                return
            if self.manip is not None and attempt + 1 < max_tries:
                for _ in range(3):
                    self.manip.step()
        print(
            f"    [WARN] Q6 frame {slot}: rejected after {max_tries} attempts "
            f"(degenerate or flat); slot left unset."
        )

    # ============ Question Methods ============

    def ask_grasp_question(
        self,
        candidates: List[Dict],
        question_text: str = "Which grasp pose should the robot use?"
    ) -> Dict:
        """
        Q1: Grasp Selection (Multiple Choice)

        Shows candidate grasps and asks VLM to select the correct one.
        This is QUESTION ONLY - does not execute the grasp.

        Args:
            candidates: List of candidate grasps with positions
            question_text: Question to ask

        Returns:
            Dict with 'selected_idx', 'confidence', 'raw_response'
        """
        print("[BenchmarkPipeline] Asking Q1: Grasp Selection...")

        # Prefer pre-parked Q1 frame (robot teleported +20 m) captured in Phase 0 setup.
        q1_rgb = getattr(self, "q1_rgb", None)
        if q1_rgb is not None:
            rgb = np.asarray(q1_rgb, dtype=np.uint8)
        else:
            rgb = self.get_camera_data()["rgb"]
        annotated = self._annotate_grasp_candidates(rgb, candidates)

        # Choices are colors (the dots/arrows on the image), not letters. Each
        # candidate is marked by a colored dot + an arrow showing the grasp
        # direction; the VLM must read the image (no answer-leaking text labels).
        from benchmark.pipeline.visualizer_mixin import GRASP_CHOICE_COLORS
        color_names = [n for n, _ in GRASP_CHOICE_COLORS][: len(candidates)]
        prompt = (
            f"Question: {question_text}\n\n"
            "Each candidate is a colored gripper icon centered on its grasp point. "
            "The two fingers sit on either side of the opening, so the bar shows "
            "how the jaws are oriented and where they would close.\n"
            f"Candidate colors: {', '.join(color_names)}.\n\n"
            "All four are possible placements, but only one is best. Choose the "
            "BEST grasp: the gripper that is on the object with its jaws oriented to "
            "close across it (not off the object, not rotated the wrong way).\n"
            f"Answer with the color name ({' / '.join(color_names)}).\n"
            f"Your final answer must be on the last line in the format: Answer: <color name>\nExample: Answer: {color_names[0] if color_names else 'red'}"
        )

        vlm_image = annotated.copy()

        # Query VLM (clean image — prompt is text-only, not burned into pixels)
        response = self._query_vlm(vlm_image, prompt, use_history=False)

        from benchmark.pipeline.vlm_mixin import is_vlm_error

        selected_idx = None
        if not is_vlm_error(response):
            import re

            low = str(response).lower()
            ai = low.rfind("answer")
            scan = low[ai:] if ai >= 0 else low
            for idx, name in enumerate(color_names):
                if re.search(rf"\b{name}\b", scan):
                    selected_idx = idx
                    break
            if selected_idx is None:
                for idx, name in enumerate(color_names):
                    if re.search(rf"\b{name}\b", low):
                        selected_idx = idx
                        break

        if is_vlm_error(response):
            selected_label = "?"
        elif selected_idx is None:
            selected_idx = 0
            selected_label = color_names[0]
        else:
            selected_label = color_names[selected_idx]

        result = {
            "question_type": "grasp_selection",
            "selected_idx": selected_idx,
            "selected_label": selected_label,
            "raw_response": response,
            "timestamp": time.time(),
            "_annotated_rgb": vlm_image,
            "_prompt_text": prompt,
            "_question_text": question_text,
        }

        self.question_history.append(result)
        print(f"  → Selected: {result['selected_label']}" + (
            "" if selected_idx is None else f" (candidate #{selected_idx})"
        ))

        return result

    def ask_function_point_question(
        self,
        task_description: str,
        obj_candidates: List[Tuple[int, int]],
    ) -> Dict:
        """
        Lightweight VLM round: pick function point P[i] on the grasped object only.
        Used by closed-loop placement (grid target chosen step-by-step).
        """
        print(f"[BenchmarkPipeline] Function point selection — '{task_description}'...")
        if not obj_candidates:
            return {
                "question_type": "function_point",
                "function_keypoint_idx": 0,
                "obj_candidates": [],
            }

        camera_data = self.get_camera_data()
        rgb = camera_data["rgb"]
        annotated = self._draw_grid_only(rgb.copy(), grid_n=10)
        for i, (y, x) in enumerate(obj_candidates):
            cv2.circle(annotated, (int(x), int(y)), 10, (0, 0, 255), -1)
            cv2.circle(annotated, (int(x), int(y)), 6, (255, 255, 255), -1)
            cv2.putText(
                annotated, f"P{i}", (int(x) + 12, int(y) - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 2,
            )

        prompt = f"""Select the function point on the grasped object.

Task: {task_description}

RED points P[i] are candidate contact / placement points on the object.
Which index should be placed on the table goal?

Your final answer must be a JSON object on the last line in this format: {{"function_keypoint": 0}}"""

        response = self._query_vlm(annotated, prompt)
        idx = int(self._extract_json_field(response, "function_keypoint", "0"))
        idx = max(0, min(idx, len(obj_candidates) - 1))

        result = {
            "question_type": "function_point",
            "function_keypoint_idx": idx,
            "obj_candidates": [[c[1], c[0]] for c in obj_candidates],
            "raw_response": response,
            "timestamp": time.time(),
        }
        self.question_history.append(result)
        self._save_image(annotated, f"function_point_{self.current_step}")
        print(f"  → Function point: P[{idx}]")
        return result

    def ask_placement_question(
        self,
        task_description: str = "Place the object to the right",
        num_candidates: int = 8,
        obj_candidates: List[Tuple[int, int]] = None
    ) -> Dict:
        """
        Q4: Two-Round Waypoint Selection for Simple Pick-Place

        Round 1: VLM selects target_tile (general region)
        Round 2: System samples candidates in that tile, VLM selects:
                - target_keypoint (Q[i] for placement location)
                - function_keypoint (P[i] on grasped object)
                - post_contact_tile

        Args:
            task_description: Task description
            num_candidates: Number of candidates to sample in target tile
            obj_candidates: List of (y, x) tuples for function points on object

        Returns:
            Dict with all selected waypoints and keypoints
        """
        print(f"[BenchmarkPipeline] Q4 Round 1: Target Tile Selection - '{task_description}'...")

        # Get camera data
        camera_data = self.get_camera_data()
        rgb, depth, segmask = camera_data["rgb"], camera_data["depth"], camera_data["segmask"]

        # ============ Round 1: Select target_tile ============
        annotated_grid = self._draw_grid_only(rgb.copy())

        prompt_round1 = f"""Select the target tile for placement.

Task: {task_description}

The image shows a 5x5 grid dividing the workspace (columns a-e left-to-right, rows 1-5 bottom-to-top).

Which tile should the object be placed in? Return just the tile label like "c3"."""

        response1 = self._query_vlm(annotated_grid, prompt_round1)
        target_tile = self._extract_tile_from_response(response1)

        print(f"  → Round 1: Selected target_tile = {target_tile}")
        self._save_image(annotated_grid, f"placement_round1_{self.current_step}")

        # ============ Sample candidates in target_tile ============
        candidates_in_tile = self._sample_candidates_in_tile(
            target_tile, rgb.shape, depth, num_candidates
        )

        print(f"  → Sampled {len(candidates_in_tile)} candidates in tile {target_tile}")

        # ============ Round 2: Select function_keypoint + target_keypoint + post tile ============
        print(f"[BenchmarkPipeline] Q4 Round 2: Keypoint and Waypoint Selection...")

        # Annotate image with both P points (on object) and Q points (in target tile)
        annotated_candidates = self._annotate_both_candidates(
            rgb.copy(), target_tile, candidates_in_tile, obj_candidates
        )

        # Build prompt mentioning both P and Q points
        if obj_candidates is not None and len(obj_candidates) > 0:
            prompt_round2 = f"""Select keypoints for pick-and-place.

Task: {task_description}
Target tile: {target_tile}

The image shows:
- The 5x5 grid (columns a-e, rows 1-5)
- P[i] points (RED): Candidate function points on the grasped object
- Q[i] points (BLUE): Candidate placement locations in tile {target_tile}

The FUNCTION POINT is the point on the object that will be placed at the target location.
The TARGET KEYPOINT is where on the table the function point should be placed.

Select:
1. function_keypoint: Which P[i] on the object (index number)
2. target_keypoint: Which Q[i] placement location (index number)
3. post_contact_tile: Which tile to exit through after release (e.g., "d3")

Return your answer as JSON:
{{
    "function_keypoint": 0,
    "target_keypoint": 2,
    "post_contact_tile": "d3"
}}"""
        else:
            # No object candidates provided (fallback)
            prompt_round2 = f"""Select keypoints for pick-and-place.

Task: {task_description}
Target tile: {target_tile}

The image shows:
- The 5x5 grid (columns a-e, rows 1-5)
- Q[i] points (BLUE): Candidate placement locations in tile {target_tile}

Select:
1. target_keypoint: Which Q[i] placement location (index number)
2. post_contact_tile: Which tile to exit through after release (e.g., "d3")

Return your answer as JSON:
{{
    "target_keypoint": 2,
    "post_contact_tile": "d3"
}}"""

        response2 = self._query_vlm(annotated_candidates, prompt_round2)

        # Parse Round 2 response
        if obj_candidates is not None and len(obj_candidates) > 0:
            function_keypoint_idx = int(self._extract_json_field(response2, "function_keypoint", "0"))
            function_keypoint_idx = max(0, min(function_keypoint_idx, len(obj_candidates) - 1))
        else:
            function_keypoint_idx = 0

        target_keypoint_idx = int(self._extract_json_field(response2, "target_keypoint", "0"))
        target_keypoint_idx = max(0, min(target_keypoint_idx, len(candidates_in_tile) - 1))

        post_tile = self._extract_json_field(response2, "post_contact_tile", "d3")

        # Get the target keypoint details
        y, x, d = candidates_in_tile[target_keypoint_idx]

        result = {
            "question_type": "placement",
            "target_tile": target_tile,
            "target_keypoint_idx": target_keypoint_idx,
            "target_keypoint_2d": [int(x), int(y)],
            "target_keypoint_depth": float(d),
            "function_keypoint_idx": function_keypoint_idx,
            "obj_candidates": [[c[1], c[0]] for c in (obj_candidates or [])],
            # Keep key for backward compatibility; not part of VLM query anymore.
            "pre_contact_tile": None,
            "post_contact_tile": post_tile,
            "candidates": [[c[1], c[0]] for c in candidates_in_tile],
            "round1_response": response1,
            "round2_response": response2,
            "timestamp": time.time()
        }

        self.question_history.append(result)
        print(f"  → Round 2:")
        if obj_candidates is not None:
            print(f"      Function point: P[{function_keypoint_idx}]")
        print(f"      Target: Q[{target_keypoint_idx}] at ({int(x)}, {int(y)})")
        print(f"      Post: {post_tile}")

        # Store for execute_placement
        self._last_waypoint_answer = result

        self._save_image(rgb, f"placement_camera_{self.current_step}")
        self._save_image(annotated_candidates, f"placement_round2_{self.current_step}")

        return result

    def _draw_grid_only(self, image: np.ndarray, grid_n: int = 5) -> np.ndarray:
        """Draw only an N×N grid on image (default 5×5 for legacy placement)."""
        from benchmark.pipeline.execution.grid import col_row_labels

        h, w = image.shape[:2]
        annotated = image.copy()
        cols, _rows = col_row_labels(grid_n)

        for i in range(1, grid_n):
            x = i * w // grid_n
            cv2.line(annotated, (x, 0), (x, h), (255, 255, 255), 1)
            y = i * h // grid_n
            cv2.line(annotated, (0, y), (w, y), (255, 255, 255), 1)

        step = 1 if grid_n <= 5 else 2
        for i in range(0, grid_n, step):
            x = i * w // grid_n + w // (2 * grid_n)
            cv2.putText(
                annotated, cols[i], (x, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1,
            )

        return annotated

    def _sample_candidates_in_tile(
        self,
        tile: str,
        rgb_shape: Tuple[int, int, int],
        depth: np.ndarray,
        num_samples: int
    ) -> List[Tuple[int, int, float]]:
        """
        Sample candidate keypoints within a specific tile using FPS.

        Args:
            tile: Tile identifier (e.g., "c3")
            rgb_shape: Shape of RGB image
            depth: Depth array
            num_samples: Number of samples

        Returns:
            List of (y, x, depth) tuples
        """
        h, w = rgb_shape[0], rgb_shape[1]
        col_labels = ['a', 'b', 'c', 'd', 'e']
        row_labels = ['1', '2', '3', '4', '5']

        col = col_labels.index(tile[0])
        row = row_labels.index(tile[1])

        # Tile boundaries
        x_min = col * w // 5
        x_max = (col + 1) * w // 5
        y_min = row * h // 5
        y_max = (row + 1) * h // 5

        # Extract tile region from depth
        tile_depth = depth[y_min:y_max, x_min:x_max]
        tile_h, tile_w = tile_depth.shape

        # Find valid pixels
        valid_mask = (tile_depth > 0.3) & (tile_depth < 1.5) & np.isfinite(tile_depth)
        valid_pixels = np.argwhere(valid_mask)

        if len(valid_pixels) < num_samples:
            # Fallback: uniform grid
            candidates = []
            for r in range(2):
                for c in range(2):
                    y = y_min + (r + 1) * tile_h // 3
                    x = x_min + (c + 1) * tile_w // 3
                    d = depth[y, x] if 0 <= y < h and 0 <= x < w else 0.6
                    candidates.append((y, x, float(d)))
            return candidates[:num_samples]

        # FPS sampling
        candidates = []
        selected = [0]
        center_y, center_x = valid_pixels.mean(axis=0).astype(int)
        candidates.append((y_min + center_y, x_min + center_x, float(tile_depth[center_y, center_x])))

        distances = np.full(len(valid_pixels), np.inf)
        for _ in range(1, min(num_samples, len(valid_pixels))):
            last = selected[-1]
            new_dists = np.sum((valid_pixels - valid_pixels[last])**2, axis=1)
            distances = np.minimum(distances, new_dists)
            farthest = np.argmax(distances)
            selected.append(farthest)
            ly, lx = valid_pixels[farthest]
            global_y, global_x = y_min + ly, x_min + lx
            candidates.append((int(global_y), int(global_x), float(depth[global_y, global_x])))

        return candidates

    def _annotate_candidates_in_tile(
        self,
        image: np.ndarray,
        tile: str,
        candidates: List[Tuple[int, int, float]]
    ) -> np.ndarray:
        """Annotate image with grid and candidates in target tile."""
        h, w = image.shape[:2]
        annotated = self._draw_grid_only(image)

        # Highlight target tile
        col_labels = ['a', 'b', 'c', 'd', 'e']
        row_labels = ['1', '2', '3', '4', '5']
        col = col_labels.index(tile[0])
        row = row_labels.index(tile[1])

        x1 = col * w // 5
        x2 = (col + 1) * w // 5
        y1 = row * h // 5
        y2 = (row + 1) * h // 5
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw candidates as Q[i]
        for i, (y, x, d) in enumerate(candidates):
            cv2.circle(annotated, (int(x), int(y)), 10, (255, 0, 0), -1)
            cv2.circle(annotated, (int(x), int(y)), 6, (255, 255, 255), -1)
            cv2.putText(annotated, f"Q{i}", (int(x) + 12, int(y) + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 2)

        return annotated

    def _annotate_both_candidates(
        self,
        image: np.ndarray,
        target_tile: str,
        target_candidates: List[Tuple[int, int, float]],
        obj_candidates: List[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        Annotate image with both object (P) and target (Q) candidates.

        Args:
            image: RGB image
            target_tile: Selected target tile
            target_candidates: List of (y, x, depth) for Q points
            obj_candidates: List of (y, x) for P points on object

        Returns:
            Annotated image
        """
        h, w = image.shape[:2]
        annotated = self._draw_grid_only(image)

        # Highlight target tile
        col_labels = ['a', 'b', 'c', 'd', 'e']
        row_labels = ['1', '2', '3', '4', '5']
        col = col_labels.index(target_tile[0])
        row = row_labels.index(target_tile[1])

        x1 = col * w // 5
        x2 = (col + 1) * w // 5
        y1 = row * h // 5
        y2 = (row + 1) * h // 5
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw P points on object (RED) - function point candidates
        if obj_candidates is not None and len(obj_candidates) > 0:
            for i, (y, x) in enumerate(obj_candidates):
                cv2.circle(annotated, (int(x), int(y)), 10, (0, 0, 255), -1)
                cv2.circle(annotated, (int(x), int(y)), 6, (255, 255, 255), -1)
                cv2.putText(annotated, f"P{i}", (int(x) + 12, int(y) - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 2)

        # Draw Q points in target tile (BLUE) - target keypoint candidates
        for i, (y, x, d) in enumerate(target_candidates):
            cv2.circle(annotated, (int(x), int(y)), 10, (255, 0, 0), -1)
            cv2.circle(annotated, (int(x), int(y)), 6, (255, 255, 255), -1)
            cv2.putText(annotated, f"Q{i}", (int(x) + 12, int(y) + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 2)

        return annotated

    def _extract_tile_from_response(self, response: str) -> str:
        """Extract tile label (e.g., 'c3') from VLM response."""
        import re
        # Look for patterns like "c3", "tile c3", etc.
        match = re.search(r'["\']?([a-e][1-5])["\']?', response.lower())
        if match:
            return match.group(1)
        # Default fallback
        return "c3"

    def _extract_json_field(self, text: str, field: str, default: str) -> str:
        """Extract a field value from JSON-like text."""
        import re
        pattern = rf'["\']?{field}["\']?\s*:\s*["\']?([^"\'\n,}}\s]+)["\']?'
        match = re.search(pattern, text)
        if match:
            return match.group(1)
        return default


    def save_results(self, filename: str = "results.json") -> None:
        """Save question history and results to file."""
        results = {
            "question_history": self.question_history,
            "execution_history": self.execution_history,
            "timestamp": time.time()
        }

        with open(self.output_dir / filename, 'w') as f:
            json.dump(results, f, indent=2, default=str)

        print(f"[BenchmarkPipeline] Results saved to {self.output_dir / filename}")
