"""
Unified Benchmark Pipeline for VLM Questions

This module provides a unified pipeline for executing various question types
in the benchmark system. Similar to sim_heuristic_manip.py but designed
for dynamic question asking during manipulation tasks.

Usage:
    pipeline = BenchmarkPipeline(sim, scene, config)
    pipeline.reset()

    # Ask questions as needed
    grasp_answer = pipeline.ask_grasp_question(candidates)  # optional / floating
    # Main line: two-round pick-place (ask_placement_question + execute_placement)
    placement_answer = pipeline.ask_placement_question("Place to the right")
    pipeline.execute_placement(placement_answer)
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

_VLM_ROOT = Path(__file__).resolve().parents[2]
sim_env_dir = _VLM_ROOT / "benchmark" / "sim_env"
sys.path.insert(0, str(sim_env_dir))


class BenchmarkPipeline:
    """
    Unified benchmark pipeline for VLM question answering.

    Provides:
    - Core manipulation capabilities (grasp, lift, move)
    - VLM: grasp MCQ (``ask_grasp_question``); main two-round pick-place
      (``ask_placement_question`` + ``execute_placement``)
    - Data capture (RGB, depth, segmentation)
    - VLM communication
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

        # VLM query logging
        self.vlm_queries = []  # List of (timestamp, prompt, response, image_path)

        # Grasp state: stores relative offset between gripper and function point
        self.grasp_offset = None  # (position_offset, rotation_offset) after grasp
        self.grasp_offset_local = None  # function point offset in EE-local frame
        self.function_point_3d = None  # Where the function point is in world frame
        self.grasp_time_ee_pose = None  # EE pose at time of grasp
        self.placement_debug_points = None  # Latest placement points for video overlays
        self.transform_suspect = False  # Set true when world<->camera self-check fails

        # Action recognition: two-frame VQA during placement ``move_to_ik`` substeps.
        # ``action_recognition_flag`` and ``action_recognition_frequency > 0`` enable emission;
        # ``action_recognition_gap_substeps`` is the deque span between the two images.
        self.action_recognition_flag: bool = False
        self.action_recognition_frequency: int = 0
        self.action_recognition_gap_substeps: int = 12

        # Temporal ordering: one 4-way MCQ / episode on temporal order of five stage frames
        self.temporal_order_vqa_enabled = True
        self.temporal_order_frames: Dict[str, np.ndarray] = {}

        # Completion proximity: five panels (pre, lift, two mid, post-place) shuffled; which is closest to done?
        self.nearest_completion_vqa_enabled = True

        # Forward dynamics: inline VQA when ``forward_dynamics_flag`` is set (CLI ``--forward-dynamics``).
        self.forward_dynamics_flag: bool = False
        self.forward_dynamics_task_description: str = ""

        # Scene JSON object id for the rigid body we manipulate (``demo_cfg.manip_object_id``).
        self._manip_object_id_str: str = str(
            self.sim_cfgs.get("demo_cfg", {}).get("manip_object_id", "1")
        )

        # Set true after ``HeuristicManipulation.inference()`` when the stack reports success.
        # Elongated tools can fail geometry-based hold checks while still being grasped.
        self.heuristic_manip_reported_success: bool = False

        print(f"[BenchmarkPipeline] Initialized with VLM server at {vlm_url}")

    def _save_placement_debug_points(self, debug_points: dict) -> None:
        """Persist intermediate placement coordinates for debugging transforms."""
        try:
            serializable = {}
            for k, v in debug_points.items():
                if v is None:
                    serializable[k] = None
                else:
                    arr = np.array(v, dtype=np.float64).reshape(-1)
                    serializable[k] = [float(x) for x in arr]
            self.placement_debug_points = serializable
            path = self.output_dir / "placement_debug_points.json"
            with open(path, "w") as f:
                json.dump(serializable, f, indent=2)
            print(f"[DEBUG] Saved placement debug points to {path}")
        except Exception as e:
            print(f"[WARN] Failed to save placement debug points: {e}")

    def _save_maskcheck_overlay(self, filename: str, points_world: dict) -> None:
        """Save current RGB with object-mask overlay and point-on-mask checks."""
        try:
            camera_data = self.get_camera_data()
            rgb = camera_data["rgb"]
            segmask = camera_data.get("segmask", None)
            if rgb is None:
                return
            if rgb.dtype == np.float32 or rgb.dtype == np.float64:
                rgb = np.clip(rgb, 0, 1)
                rgb = (rgb * 255).astype(np.uint8)
            if rgb.shape[-1] == 4:
                rgb = rgb[:, :, :3]
            if segmask is None:
                segmask = np.zeros((rgb.shape[0], rgb.shape[1]), dtype=np.uint8)
            mask = (segmask > 0)

            img = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
            mask_vis = np.zeros_like(img)
            mask_vis[mask] = (0, 255, 255)
            img = cv2.addWeighted(img, 1.0, mask_vis, 0.35, 0.0)

            specs = {
                "F_RAW": ((255, 80, 80), points_world.get("function_world_raw")),
                "T_RAW": ((180, 180, 180), points_world.get("target_world_raw")),
                "T_ALIGN": ((0, 0, 255), points_world.get("target_world_aligned")),
                "F_ALIGN": ((255, 0, 0), points_world.get("function_goal_world", points_world.get("function_world_used"))),
            }
            h, w = mask.shape
            report_lines = []
            y_txt = 24
            for name, (color, pw) in specs.items():
                if pw is None:
                    report_lines.append(f"{name}: None")
                    continue
                uv = self._world_to_camera(np.array(pw, dtype=np.float64))
                if uv[2] >= -1e-6:
                    report_lines.append(f"{name}: behind-camera")
                    continue
                fx = self.camera.data.intrinsic_matrices[0, 0, 0].item()
                fy = self.camera.data.intrinsic_matrices[0, 1, 1].item()
                cx = self.camera.data.intrinsic_matrices[0, 0, 2].item()
                cy = self.camera.data.intrinsic_matrices[0, 1, 2].item()
                u = float(fx * (uv[0] / (-uv[2])) + cx)
                v = float(cy - fy * (uv[1] / (-uv[2])))
                xi, yi = int(round(u)), int(round(v))
                on_mask = False
                near5 = False
                if 0 <= xi < w and 0 <= yi < h:
                    on_mask = bool(mask[yi, xi])
                    x0, x1 = max(0, xi - 5), min(w, xi + 6)
                    y0, y1 = max(0, yi - 5), min(h, yi + 6)
                    near5 = bool(mask[y0:y1, x0:x1].any())
                    cv2.circle(img, (xi, yi), 10, color, -1)
                    cv2.circle(img, (xi, yi), 14, (255, 255, 255), 2)
                    tag = "ON" if on_mask else ("NEAR" if near5 else "OFF")
                    cv2.putText(img, f"{name} {tag}", (xi + 10, max(20, yi - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                report_lines.append(f"{name}: ({u:.1f},{v:.1f}) on={on_mask} near5={near5}")
                cv2.putText(img, report_lines[-1], (10, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)
                y_txt += 22

            ys, xs = np.where(mask)
            if len(xs) > 0:
                x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 255), 2)
                cv2.putText(img, f"MASK_BBOX=({x0},{y0})-({x1},{y1})", (10, y_txt),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)

            out_path = self.output_dir / filename
            Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(str(out_path))
            print(f"[DEBUG] Saved maskcheck overlay to {out_path}")
        except Exception as e:
            print(f"[WARN] Failed to save maskcheck overlay: {e}")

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

    def _manip_physx_prim_path_str(self) -> str | None:
        """Resolved prim path for the manipulated rigid body (for Replicator ``idToLabels`` matching)."""
        try:
            op = self.object_prim
            if op is None:
                return None
            rv = getattr(op, "root_physx_view", None)
            if rv is not None:
                pps = getattr(rv, "prim_paths", None)
                if pps is not None and len(pps) > 0:
                    return str(pps[0])
            cfg = getattr(op, "cfg", None)
            pp = getattr(cfg, "prim_path", None) if cfg is not None else None
            if pp:
                return str(pp)
        except Exception:
            return None
        return None

    def _seg_instance_pixel_count(self, id_val: Any, segmask_2d: np.ndarray) -> int:
        """Count pixels for ``id_val`` in the raw instance segmentation buffer (handles int/str ids)."""
        if segmask_2d.size == 0:
            return 0
        for v in (
            id_val,
            int(id_val) if isinstance(id_val, str) and str(id_val).lstrip("-").isdigit() else id_val,
        ):
            try:
                c = int(np.count_nonzero(segmask_2d == v))
            except Exception:
                continue
            if c > 0:
                return c
        try:
            return int(np.count_nonzero(segmask_2d == int(id_val)))
        except Exception:
            return 0

    def _manipulated_object_label_match(self, label_info: Any) -> bool:
        """True if Replicator label info refers to the manipulated rigid body (prim path / object_NN)."""
        import re

        try:
            from benchmark.sim_env.sim_env_factory_demo import get_prim_name_from_oid

            prim = get_prim_name_from_oid(self._manip_object_id_str)
            idx = int(prim.split("_")[1])
        except Exception:
            return False

        def _blob(li: Any) -> str:
            if isinstance(li, dict):
                return " ".join(str(v) for v in li.values()).lower()
            return str(li).lower()

        b = _blob(label_info)
        if not b.strip():
            return False
        tok = f"object_{idx:02d}"
        if re.search(rf"(?<![0-9]){re.escape(tok)}(?![0-9])", b):
            return True
        try:
            pp = self._manip_physx_prim_path_str()
            if pp and pp.lower() in b:
                return True
        except Exception:
            pass
        return False

    def _resolve_manip_instance_for_seg(
        self, id_to_labels: dict | None, segmask_2d: np.ndarray, env_id: int
    ) -> Any | None:
        """
        Resolve idToLabels → numeric instance id that **exists in the instance buffer**.

        Isaac sometimes lists metadata keys that do not match segmentation pixel values; picking
        an unused key yields an empty mask and a wrong ``best_u`` fallback (wrong object).
        """
        if not id_to_labels or segmask_2d.size == 0:
            return None

        e = int(env_id)

        pri = self._pick_manip_instance_id_from_id_to_labels(id_to_labels)
        if pri is not None and self._seg_instance_pixel_count(pri, segmask_2d) > 0:
            return pri

        for id_val, lab in id_to_labels.items():
            if not self._manipulated_object_label_match(lab):
                continue
            c = self._seg_instance_pixel_count(id_val, segmask_2d)
            if c > 0:
                print(
                    "[INFO] Segmentation: using idToLabels entry whose label matches the manip prim "
                    f"with buffer id={id_val!r} (n={c} px).",
                    flush=True,
                )
                return id_val

        try:
            obj_pos = self.get_object_pose()
            obj_cam = self._world_to_camera(obj_pos)
            if obj_cam[2] < -1e-6:
                IM = self.camera.data.intrinsic_matrices
                im = IM[e] if IM.shape[0] > e else IM[0]
                fx, fy = im[0, 0].item(), im[1, 1].item()
                cx, cy = im[0, 2].item(), im[1, 2].item()
                zc = float(obj_cam[2])
                obj_u = float(fx * (obj_cam[0] / (-zc)) + cx)
                obj_v = float(cy - fy * (obj_cam[1] / (-zc)))
                h, w = segmask_2d.shape[:2]
                px = int(np.clip(round(obj_u), 0, w - 1))
                py = int(np.clip(round(obj_v), 0, h - 1))
                for dy in range(-3, 4):
                    for dx in range(-3, 4):
                        yy, xx = py + dy, px + dx
                        if yy < 0 or yy >= h or xx < 0 or xx >= w:
                            continue
                        rid = int(segmask_2d[yy, xx])
                        if rid == 0:
                            continue
                        lab = id_to_labels.get(rid)
                        if lab is None:
                            lab = id_to_labels.get(str(rid))
                        if lab is not None and self._manipulated_object_label_match(lab):
                            n = self._seg_instance_pixel_count(rid, segmask_2d)
                            print(
                                "[INFO] Segmentation: resolved instance id from projected COM window "
                                f"id={rid!r} (n={n} px).",
                                flush=True,
                            )
                            return rid
        except Exception as ex:
            print(f"[WARN] Segmentation: projected-COM instance resolve failed: {ex}", flush=True)

        return pri

    def _pick_manip_instance_id_from_id_to_labels(self, id_to_labels: dict) -> Any | None:
        """
        Resolve Replicator ``idToLabels`` key for the **manipulated** object prim.

        The previous heuristic took the first label containing ``"object"``, which picks
        ``object_00`` when the task manipulates ``object_01`` (multi-object scenes).
        """
        import re

        if not id_to_labels:
            return None
        try:
            from benchmark.sim_env.sim_env_factory_demo import get_prim_name_from_oid

            prim_name = get_prim_name_from_oid(self._manip_object_id_str)
            prim_token = prim_name.lower()
            manip_index = int(prim_name.split("_")[1])
        except Exception:
            prim_token = None
            manip_index = None

        def _label_text(label_info: Any) -> str:
            if isinstance(label_info, dict):
                return str(
                    label_info.get("label")
                    or label_info.get("class")
                    or label_info.get("name")
                    or ""
                )
            return str(label_info)

        def _full_label_blob(label_info: Any) -> str:
            if isinstance(label_info, dict):
                return " ".join(str(v) for v in label_info.values()).lower()
            return str(label_info).lower()

        try:
            phys_path = self._manip_physx_prim_path_str()
        except Exception:
            phys_path = None
        if phys_path:
            pl = phys_path.lower()
            tail = pl.rstrip("/").split("/")[-1]
            for id_val, label_info in id_to_labels.items():
                blob = _full_label_blob(label_info)
                if not blob.strip():
                    continue
                if pl in blob:
                    return id_val
                if tail and re.match(r"^object_\d+$", tail) and tail in blob:
                    return id_val

        if prim_token:
            for id_val, label_info in id_to_labels.items():
                low = _label_text(label_info).lower()
                if prim_token in low or low.endswith(prim_token):
                    return id_val
            for id_val, label_info in id_to_labels.items():
                if not isinstance(label_info, dict):
                    continue
                for k in ("primPath", "path", "usdPath", "prim_path"):
                    p = str(label_info.get(k, "")).lower()
                    if p and prim_token in p:
                        return id_val

        if manip_index is not None:
            for id_val, label_info in id_to_labels.items():
                low = _label_text(label_info).lower()
                m = re.search(r"object_(\d+)", low)
                if m and int(m.group(1)) == manip_index:
                    return id_val
            for id_val, label_info in id_to_labels.items():
                blob = _full_label_blob(label_info)
                allm = list(re.finditer(r"object_(\d+)", blob))
                for m in reversed(allm):
                    if int(m.group(1)) == manip_index:
                        return id_val

        try:
            oid_i = int(str(self._manip_object_id_str).strip())
        except Exception:
            oid_i = None
        if oid_i is not None:
            tok = f"object_{oid_i:02d}"
            for id_val, label_info in id_to_labels.items():
                blob = _full_label_blob(label_info)
                if tok in blob:
                    return id_val
            alt_tok = f"object_{oid_i}"
            if alt_tok != tok:
                for id_val, label_info in id_to_labels.items():
                    blob = _full_label_blob(label_info)
                    if alt_tok in blob:
                        return id_val

        return None

    def _object_index_from_label_info(self, label_info: Any) -> int | None:
        """Return Isaac scene-index ``NN`` from ``object_NN`` in label/path text, else None."""
        import re

        def _gather_text(li: Any) -> str:
            if isinstance(li, dict):
                parts = []
                for k in ("label", "class", "name", "primPath", "path", "usdPath", "prim_path"):
                    v = li.get(k)
                    if v is not None:
                        parts.append(str(v))
                return " ".join(parts).lower()
            return str(li).lower()

        low = _gather_text(label_info)
        if not low.strip():
            return None
        m = None
        for pat in (
            r"object_(\d+)",
            r"/object_(\d+)",
        ):
            m = re.search(pat, low)
            if m:
                break
        return int(m.group(1)) if m else None

    def _pick_compact_manip_instance_id(self, id_to_labels: dict, segmask_2d: np.ndarray) -> Any | None:
        """
        When the manipulated id blankets the frame (table/background fused), pick another
        Replicator instance id whose mask is compact.

        For multi-object scenes the manipulated body can be tiny (pen) while another
        object (remote) is ~5k px. We must **never** fall back to a non-manipulated
        ``object_*`` when the manipulated prim is known: the previous logic used ``>=300`` px
        and then ``best_any``, which wrongly selected the remote over the pen.

        Uses tiered pixel floors (300 → … → 22) scoped **only** to Replicator ids whose
        label resolves to the manipulated rigid body via the same logic as
        ``_pick_manip_instance_id_from_id_to_labels`` (handles ``object_01`` vs ``object_02``
        naming mismatches between prim slots and task ``manipulated_oid`` paths).
        """
        import re

        if not id_to_labels or segmask_2d.size == 0:
            return None
        pix = int(segmask_2d.shape[0] * segmask_2d.shape[1])
        try:
            from benchmark.sim_env.sim_env_factory_demo import get_prim_name_from_oid

            manip_prim = get_prim_name_from_oid(self._manip_object_id_str)
        except Exception:
            manip_prim = None

        upper = max(320, min(int(0.34 * pix), pix))

        def _seg_count_for_id(id_val: Any) -> int:
            for v in (id_val, int(id_val) if isinstance(id_val, str) and str(id_val).strip("-").isdigit() else id_val):
                try:
                    c = int(np.count_nonzero(segmask_2d == v))
                except Exception:
                    continue
                if c > 0:
                    return c
            try:
                return int(np.count_nonzero(segmask_2d == int(id_val)))
            except Exception:
                return 0

        def _lbl(li: Any) -> str:
            if isinstance(li, dict):
                return str(li.get("label") or li.get("class") or li.get("name") or "")
            return str(li)

        if manip_prim is not None:
            anchor = self._resolve_manip_instance_for_seg(id_to_labels, segmask_2d, 0)
            if anchor is None:
                print(
                    "[WARN] Segmentation: could not resolve manip instance id from idToLabels.",
                    flush=True,
                )
                return None
            for n_floor in (300, 200, 150, 120, 100, 80, 65, 50, 40, 35, 28, 22, 18, 15, 12, 10, 8):
                n = _seg_count_for_id(anchor)
                if n_floor <= n <= upper:
                    print(
                        "[INFO] Segmentation: resolved compact manipulated "
                        f"{manip_prim} instance id={anchor!r} (n={n}, floor={n_floor}).",
                        flush=True,
                    )
                    return anchor
            n_all = _seg_count_for_id(anchor)
            if n_all > 0:
                print(
                    "[INFO] Segmentation: using resolved manip id="
                    f"{anchor!r} (n={n_all}px) outside compact band "
                    f"[8,{upper}] — fused / low-contrast mask; transform check may still apply.",
                    flush=True,
                )
                return anchor
            print(
                "[WARN] Segmentation: no pixels for resolved manip id="
                f"{anchor!r} ({manip_prim}) in instance buffer.",
                flush=True,
            )
            return None

        # Degraded mode: manipulated prim unknown — keep conservative mid-blob heuristic.
        best_any = None
        best_n_any = 10**9
        for id_val, label_info in id_to_labels.items():
            low = _lbl(label_info).lower()
            if any(x in low for x in ("robot", "ground", "background")):
                continue
            if "object" not in low and re.search(r"object_\d+", low) is None:
                continue
            n = _seg_count_for_id(id_val)
            if n < 300 or n >= int(0.34 * pix):
                continue
            if n < best_n_any:
                best_n_any = n
                best_any = id_val

        return best_any

    def get_camera_data(self, env_id: int = 0) -> Dict[str, np.ndarray]:
        """
        Get camera data (RGB, depth, segmentation).

        Args:
            env_id: Vectorized env index (default ``0`` = host / primary camera).

        Returns:
            Dict with 'rgb', 'depth', 'segmask'
        """
        e = int(env_id)
        rgb = self.camera.data.output["rgb"][e].cpu().numpy()
        # Use z-depth (distance to image plane) for pinhole deprojection consistency.
        depth = self.camera.data.output["distance_to_image_plane"][e].cpu().numpy()

        # Convert RGB if needed
        if rgb.dtype == np.float32 or rgb.dtype == np.float64:
            rgb = np.clip(rgb, 0, 1)
            rgb = (rgb * 255).astype(np.uint8)
        if len(rgb.shape) == 2:
            rgb = np.stack([rgb] * 3, axis=-1)
        elif rgb.shape[-1] == 4:
            rgb = rgb[:, :, :3]

        # Handle depth
        if depth.ndim == 3:
            depth = depth.squeeze(-1)

        # Get segmentation if available
        segmask = None

        # Try different possible keys
        for seg_key in ["instance_id_segmentation_fast", "segmask", "instance_segmentation"]:
            if seg_key in self.camera.data.output:
                segmask_raw = self.camera.data.output[seg_key][e].cpu().numpy()
                segmask_2d = segmask_raw.squeeze() if segmask_raw.ndim == 3 else segmask_raw

                # Get object instance ID from camera info (must index **this** env when B>1).
                obj_id = None
                id_to_labels = None
                if hasattr(self.camera, "data") and getattr(self.camera.data, "info", None) is not None:
                    info = self.camera.data.info
                    env_info = None
                    if isinstance(info, (list, tuple)) and len(info) > e:
                        env_info = info[e]
                    elif isinstance(info, dict):
                        env_info = info.get(e, info.get(int(e), info.get(0)))
                    if (
                        env_info is not None
                        and seg_key in env_info
                        and "idToLabels" in env_info[seg_key]
                    ):
                        id_to_labels = env_info[seg_key]["idToLabels"]
                        obj_id = self._resolve_manip_instance_for_seg(
                            id_to_labels, segmask_2d, e
                        )
                        if obj_id is None:
                            print(
                                "[WARN] Segmentation: could not map manip_object_id="
                                f"{self._manip_object_id_str} to idToLabels; "
                                "using largest instance heuristic (may be wrong in multi-object scenes).",
                                flush=True,
                            )

                # Use the object ID we found
                segmask = np.zeros((segmask_2d.shape[0], segmask_2d.shape[1]), dtype=np.uint8)

                if obj_id is not None:
                    _casts = [obj_id]
                    try:
                        _casts.append(int(obj_id))
                    except (TypeError, ValueError):
                        pass
                    for _cast in _casts:
                        try:
                            segmask = (segmask_2d == _cast).astype(np.uint8)
                        except Exception:
                            continue
                        if int(np.count_nonzero(segmask)) > 0:
                            obj_id = _cast
                            break

                pix = int(segmask_2d.shape[0] * segmask_2d.shape[1])
                if (
                    obj_id is not None
                    and pix > 0
                    and int(np.count_nonzero(segmask)) > int(0.36 * pix)
                    and id_to_labels is not None
                ):
                    alt = self._pick_compact_manip_instance_id(id_to_labels, segmask_2d)
                    if alt is not None:
                        for _cast in (alt, int(alt) if isinstance(alt, str) and alt.lstrip("-").isdigit() else alt):
                            try:
                                m = (segmask_2d == _cast).astype(np.uint8)
                            except Exception:
                                continue
                            cn = int(np.count_nonzero(m))
                            if cn > 0:
                                segmask = m
                                obj_id = _cast
                                print(
                                    "[INFO] Segmentation: replaced near-full-frame mask with "
                                    f"manip instance id={obj_id!r} (n={cn}).",
                                    flush=True,
                                )
                                break

                if int(np.count_nonzero(segmask)) == 0:
                    # Prefer the manipulated prim's instance id (may be <300 px, e.g. pen)
                    # before falling back to "largest mid blob" (often the wrong object).
                    if id_to_labels is not None:
                        alt0 = self._pick_compact_manip_instance_id(id_to_labels, segmask_2d)
                        if alt0 is not None:
                            for _cast in (
                                alt0,
                                int(alt0) if isinstance(alt0, str) and alt0.lstrip("-").isdigit() else alt0,
                            ):
                                try:
                                    m0 = (segmask_2d == _cast).astype(np.uint8)
                                except Exception:
                                    continue
                                c0 = int(np.count_nonzero(m0))
                                if c0 > 0:
                                    segmask = m0
                                    obj_id = _cast
                                    print(
                                        "[INFO] Segmentation: empty manip mask; using resolved "
                                        f"manip instance id={obj_id!r} (n={c0}).",
                                        flush=True,
                                    )
                                    break
                    if int(np.count_nonzero(segmask)) == 0:
                        # Prefer a mid-sized blob; avoid defaulting to a near-full-frame instance id.
                        uniq, counts = np.unique(segmask_2d, return_counts=True)
                        best_u = None
                        best_c = -1
                        in_band = [
                            (u, c)
                            for u, c in zip(uniq, counts)
                            if int(u) != 0
                            and int(c) >= 300
                            and int(c) <= int(0.38 * pix)
                        ]
                        pool = in_band if in_band else [(u, c) for u, c in zip(uniq, counts) if int(u) != 0]
                        for u, c in pool:
                            if int(c) > best_c:
                                best_c = int(c)
                                best_u = u
                        if best_u is not None:
                            segmask = (segmask_2d == best_u).astype(np.uint8)
                            obj_id = best_u
                        else:
                            print(f"[WARNING] Object ID not found in segmentation (env_id={e})!")
                            segmask = np.zeros((segmask_2d.shape[0], segmask_2d.shape[1]), dtype=np.uint8)
                break
        else:
            # Create dummy mask
            segmask = np.zeros((rgb.shape[0], rgb.shape[1]), dtype=np.uint8)

        return {
            "rgb": rgb,
            "depth": depth,
            "segmask": segmask
        }

    def _skip_execution_video(self) -> bool:
        for _ev in (
            os.environ.get("OPENREAL2SIM_SKIP_EXECUTION_VIDEO", ""),
            os.environ.get("SKIP_VIDEO", ""),
        ):
            if _ev.strip().lower() in ("1", "true", "yes"):
                return True
        return False

    def save_execution_video(self, video_name: str = "execution") -> str:
        """Save execution video from manip's collected frames."""
        if self._skip_execution_video():
            print(f"[BenchmarkPipeline] Skipping video save for {video_name}", flush=True)
            return None

        if self.manip is None or "rgb" not in self.manip.save_dict:
            print("[WARNING] No RGB frames to save")
            return None

        # Get frames from manip.save_dict
        rgb_frames = self.manip.save_dict["rgb"]
        if len(rgb_frames) == 0:
            print("[WARNING] No frames recorded")
            return None

        # Take first environment's frames
        frames = []
        overlay_for_placement = False

        def project_world_to_pixel(point_3d):
            if point_3d is None:
                return None
            point_arr = np.array(point_3d, dtype=np.float64).reshape(-1)
            if point_arr.size < 3:
                return None
            point_cam = self._world_to_camera(point_arr[:3])
            if len(point_cam) < 3 or point_cam[2] >= -1e-3:
                return None
            fx = self.camera.data.intrinsic_matrices[0, 0, 0].item()
            fy = self.camera.data.intrinsic_matrices[0, 1, 1].item()
            cx = self.camera.data.intrinsic_matrices[0, 0, 2].item()
            cy = self.camera.data.intrinsic_matrices[0, 1, 2].item()
            z_abs = abs(float(point_cam[2]))
            u = float(point_cam[0]) * fx / z_abs + cx
            v = cy - float(point_cam[1]) * fy / z_abs
            return np.array([u, v], dtype=np.float64)

        def clip_to_frame(uv, width, height):
            """Clip an arbitrary point to the frame boundary."""
            u = float(np.clip(uv[0], 0, width - 1))
            v = float(np.clip(uv[1], 0, height - 1))
            return int(round(u)), int(round(v))

        def draw_debug_overlay(rgb_frame):
            """Draw placement alignment debug markers on a single RGB frame."""
            img = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
            h, w = img.shape[:2]
            center = (w // 2, h // 2)
            overlay_specs = [
                ("target_world_aligned", "T_ALIGN", (0, 0, 255)),
                ("function_world_used", "F_USED", (255, 0, 0)),
                ("gripper_target_world", "EE_TGT", (0, 165, 255)),
            ]
            projected = {}
            status_row = 0
            for key, label, color in overlay_specs:
                point_world = self.placement_debug_points.get(key)
                uv = project_world_to_pixel(point_world)
                if uv is None:
                    cv2.putText(
                        img,
                        f"{label}: behind camera",
                        (10, 30 + 24 * status_row),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                    )
                    status_row += 1
                    continue
                projected[label] = uv
                in_view = (0 <= uv[0] < w) and (0 <= uv[1] < h)
                if in_view:
                    p = (int(round(uv[0])), int(round(uv[1])))
                    cv2.circle(img, p, 10, color, -1)
                    cv2.circle(img, p, 14, (255, 255, 255), 2)
                    cv2.putText(
                        img, label, (p[0] + 12, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                    )
                else:
                    edge = clip_to_frame(uv, w, h)
                    cv2.arrowedLine(img, center, edge, color, 2, tipLength=0.12)
                    cv2.circle(img, edge, 8, color, -1)
                    cv2.putText(
                        img, f"{label} OFFSCREEN", (edge[0] + 8, max(18, edge[1] - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                    )

            if "T_ALIGN" in projected and "F_USED" in projected:
                t_uv = projected["T_ALIGN"]
                f_uv = projected["F_USED"]
                if (0 <= t_uv[0] < w and 0 <= t_uv[1] < h and 0 <= f_uv[0] < w and 0 <= f_uv[1] < h):
                    p1 = (int(round(t_uv[0])), int(round(t_uv[1])))
                    p2 = (int(round(f_uv[0])), int(round(f_uv[1])))
                    cv2.line(img, p1, p2, (255, 255, 255), 2)
                    px_err = float(np.linalg.norm(t_uv - f_uv))
                    cv2.putText(
                        img, f"ALIGN_ERR_PX={px_err:.1f}",
                        (10, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
                    )

            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        for frame in rgb_frames:
            # Handle both torch tensors and numpy arrays
            if hasattr(frame, 'cpu'):
                rgb = frame[0].cpu().numpy()  # First env
            else:
                rgb = frame[0] if len(frame.shape) == 4 else frame
            if rgb.dtype == np.float32 or rgb.dtype == np.float64:
                rgb = np.clip(rgb, 0, 1)
                rgb = (rgb * 255).astype(np.uint8)
            frames.append(rgb)

        # Save video — prefer OpenCV to avoid imageio/ffmpeg subprocess hangs in headless runs.
        video_path = self.output_dir / f"{video_name}.mp4"
        fps = 10
        h, w = frames[0].shape[:2]
        wrote = False
        try:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, float(fps), (w, h))
            if writer.isOpened():
                for rgb in frames:
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    writer.write(bgr)
                writer.release()
                wrote = True
            else:
                writer.release()
        except Exception as _e_cv:
            print(f"[BenchmarkPipeline] OpenCV video write failed ({_e_cv}); trying imageio", flush=True)

        if not wrote:
            import imageio

            imageio.mimsave(str(video_path), frames, fps=fps, macro_block_size=1)

        print(f"[BenchmarkPipeline] Saved video to {video_path} ({len(frames)} frames)", flush=True)
        return str(video_path)

    def save_segmask(self, segmask: np.ndarray, name: str = "segmask") -> str:
        """Save segmask as an image for debugging."""
        from PIL import Image
        import traceback
        import sys

        try:
            # Squeeze extra dimensions
            segmask_squeezed = segmask.squeeze()
            if len(segmask_squeezed.shape) == 0:
                # Single pixel, reshape to (1, 1)
                segmask_2d = segmask_squeezed.reshape(1, 1)
            elif len(segmask_squeezed.shape) == 1:
                # 1D array, make it 2D
                segmask_2d = segmask_squeezed.reshape(-1, 1)
            else:
                segmask_2d = segmask_squeezed

            # Convert segmask to uint8 for visualization
            if segmask_2d.dtype != np.uint8:
                # Normalize to 0-255
                segmask_vis = (segmask_2d * 255).astype(np.uint8)
            else:
                segmask_vis = segmask_2d

            # If single channel, convert to RGB for better visibility
            if len(segmask_vis.shape) == 2:
                # Create colored version - object pixels in yellow, background in black
                h, w = segmask_vis.shape
                vis = np.zeros((h, w, 3), dtype=np.uint8)
                obj_mask = segmask_vis > 0
                vis[obj_mask] = [255, 255, 0]  # Yellow for object
            else:
                vis = segmask_vis

            # Save image
            img_path = self.output_dir / f"{name}.png"
            img_path_absolute = img_path.resolve()
            Image.fromarray(vis).save(str(img_path_absolute))

            # Verify save
            if img_path_absolute.exists():
                print(f"[BenchmarkPipeline] Saved segmask to {img_path_absolute}, shape={segmask.shape}, non_zero={np.count_nonzero(segmask)}")
            else:
                print(f"[ERROR] Failed to save segmask to {img_path_absolute}")

            sys.stdout.flush()
            return str(img_path)
        except Exception as e:
            print(f"[ERROR] save_segmask failed: {e}")
            traceback.print_exc()
            return None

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
        ee_obj_dist = float(np.linalg.norm(ee_pos - obj_pos))
        com_plausible = (
            ee_obj_dist <= 2.2
            and abs(float(obj_pos[2])) < 2.5
            and abs(float(obj_pos[0])) < 10.0
            and abs(float(obj_pos[1])) < 10.0
        )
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
        # 2) function point should stay close to object COM **only if** COM read is plausible.
        needs_recovery = offset_pos[2] < 0 or (func_obj_dist > 0.25 and com_plausible)
        if needs_recovery:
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
                    ok_vs_com = (not com_plausible) or (refined_dist <= 0.35)
                    if refined_offset[2] >= -1e-3 and ok_vs_com:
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
                if com_plausible:
                    print("[WARNING] Using object COM as function-point fallback.")
                    function_point_3d = obj_pos.copy()
                    offset_pos = ee_pos - function_point_3d
                else:
                    print(
                        "[WARNING] Object COM read implausible vs EE "
                        f"(ee_obj_dist={ee_obj_dist:.4f} m); keeping deprojected function point."
                    )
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
                    pts_xy = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
                    dist_com_to_mask_px = float(
                        np.sqrt(np.min((pts_xy[:, 0] - obj_u) ** 2 + (pts_xy[:, 1] - obj_v) ** 2))
                    )
                    px_err = float(np.linalg.norm(np.array([obj_u - seg_cx, obj_v - seg_cy], dtype=np.float64)))
                    print(
                        f"[CHECK] Obj COM projection=({obj_u:.1f},{obj_v:.1f}), "
                        f"seg centroid=({seg_cx:.1f},{seg_cy:.1f}), px_err={px_err:.1f}, "
                        f"dist_COM_to_mask_px={dist_com_to_mask_px:.1f}, "
                        f"bbox=({x_min},{y_min})-({x_max},{y_max})"
                    )
                    # COM may lie far from the mask **centroid** for elongated tools, but still
                    # project onto the segmented region. Only flag suspect if COM is outside the
                    # bbox margin, far from every mask pixel, AND far from centroid.
                    margin = 80.0
                    in_bbox_margin = (
                        (x_min - margin) <= obj_u <= (x_max + margin)
                        and (y_min - margin) <= obj_v <= (y_max + margin)
                    )
                    com_projects_onto_mask = dist_com_to_mask_px <= 90.0
                    self.transform_suspect = (
                        (not in_bbox_margin)
                        and (not com_projects_onto_mask)
                        and (px_err > 220.0)
                    )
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

    @staticmethod
    def _q7_rgb_is_informative(rgb: np.ndarray) -> bool:
        """
        Reject near-uniform / empty buffers so Q7 never stores a non-frame.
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
        Store one camera RGB for Q7 (temporal order). Skips writing if the buffer looks
        degenerate after a few re-grabs; that slot is then left unset so Q7 is skipped
        (no “bad” keyframe in the record).
        """
        if not getattr(self, "temporal_order_vqa_enabled", False):
            return
        if slot not in (
            "pre_grasp",
            "post_lift",
            "action_mid_1",
            "action_mid_2",
            "post_place",
        ):
            return
        max_tries = 6
        for attempt in range(max_tries):
            try:
                rgb = self.get_camera_data()["rgb"]
                rgb = np.array(rgb, copy=True)
            except Exception as e:  # noqa: BLE001
                print(f"    [WARN] Q7 frame capture {slot} attempt {attempt + 1}: {e}")
                if self.manip is not None and attempt + 1 < max_tries:
                    for _ in range(3):
                        self.manip.step()
                continue
            if self._q7_rgb_is_informative(rgb):
                self.temporal_order_frames[slot] = rgb
                if attempt > 0:
                    print(f"    [INFO] Q7 frame {slot}: accepted on attempt {attempt + 1}")
                return
            if self.manip is not None and attempt + 1 < max_tries:
                for _ in range(3):
                    self.manip.step()
        print(
            f"    [WARN] Q7 frame {slot}: rejected after {max_tries} attempts "
            f"(degenerate or flat); slot left unset so Q7 can skip."
        )

    def _make_action_recognition_substep_hook(self, move_phase: str):
        """
        Build a callback for ``manip.set_post_apply_actions_hook`` during placement ``move_to``:
        after each ``apply_actions``, buffer RGB+EE; every ``action_recognition_frequency`` substeps
        (when flag set and frequency > 0), send the (t−gap, t) pair to the action recognition VLM.
        """
        if not (bool(self.action_recognition_flag) and int(self.action_recognition_frequency) > 0):
            return None
        from benchmark.action_recognition_question import run_action_recognition_question

        every = int(self.action_recognition_frequency)
        gap = max(1, int(self.action_recognition_gap_substeps or 1))
        buf: deque = deque(maxlen=gap + 1)

        def _hook(step_idx: int) -> None:
            try:
                rgb = self.get_camera_data()["rgb"]
                ee = np.asarray(self.get_ee_pose()[0], dtype=np.float64).reshape(-1)[:3]
                buf.append((np.array(rgb, copy=True), np.copy(ee)))
                if (
                    len(buf) == gap + 1
                    and step_idx > 0
                    and (step_idx % every == 0)
                ):
                    (rgb_b, ee_b) = buf[0]
                    (rgb_a, ee_a) = buf[-1]
                    run_action_recognition_question(
                        self,
                        rgb_b,
                        rgb_a,
                        ee_b,
                        ee_a,
                        move_phase,
                        step_idx,
                        pair_gap_substeps=gap,
                    )
            except Exception as e:  # noqa: BLE001
                print(f"    [WARN] Q6 two-frame hook: {e}")

        return _hook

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

        # Prepare image with candidates
        camera_data = self.get_camera_data()
        annotated = self._annotate_grasp_candidates(
            camera_data["rgb"], candidates
        )

        labels = ['A', 'B', 'C', 'D']
        prompt = self._build_q1_prompt(question_text, candidates)

        # Query VLM
        response = self._query_vlm(annotated, prompt)

        # Parse response
        import re
        match = re.search(r'Answer:\s*([A-Da-d])', response)
        if match:
            choice = match.group(1).upper()
            selected_idx = {'A': 0, 'B': 1, 'C': 2, 'D': 3}.get(choice, 0)
        else:
            # Fallback
            for letter in ['A', 'B', 'C', 'D']:
                if letter in response.upper():
                    selected_idx = {'A': 0, 'B': 1, 'C': 2, 'D': 3}[letter]
                    break
            else:
                selected_idx = 0

        result = {
            "question_type": "grasp_selection",
            "selected_idx": selected_idx,
            "selected_label": labels[selected_idx],
            "raw_response": response,
            "timestamp": time.time()
        }

        self.question_history.append(result)
        print(f"  → Selected: {result['selected_label']} (candidate #{selected_idx})")

        # Save annotated image
        self._save_image(annotated, f"grasp_selection_{self.current_step}")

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

Which tile should the object be placed in?

Return exactly one line in this format:
Answer: <tile>
Example: Answer: d3"""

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

Return only valid JSON, no prose, no markdown, no code fences. All keys are required.
Example:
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

Return only valid JSON, no prose, no markdown, no code fences. All keys are required.
Example:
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

    def _draw_grid_only(self, image: np.ndarray) -> np.ndarray:
        """Draw only the 5x5 grid on image."""
        h, w = image.shape[:2]
        annotated = image.copy()

        # Grid lines
        for i in range(1, 5):
            x = i * w // 5
            cv2.line(annotated, (x, 0), (x, h), (255, 255, 255), 1)
            y = i * h // 5
            cv2.line(annotated, (0, y), (w, y), (255, 255, 255), 1)

        # Grid labels
        col_labels = ['a', 'b', 'c', 'd', 'e']
        for i in range(5):
            x = i * w // 5 + w // 10
            cv2.putText(annotated, col_labels[i], (x, h - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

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
        q_points = [(int(x), int(y)) for y, x, _d in candidates]
        q_labels = [f"Q{i}" for i in range(len(candidates))]
        q_origins = self._compute_compact_label_origins(annotated.shape, q_points, q_labels)
        for i, (y, x, d) in enumerate(candidates):
            _ = d
            cv2.circle(annotated, (int(x), int(y)), 10, (0, 90, 255), -1)
            cv2.circle(annotated, (int(x), int(y)), 6, (255, 255, 255), -1)
            self._draw_text_with_plate(
                annotated,
                f"Q{i}",
                q_origins[i],
                font_scale=0.45,
                color=(0, 90, 255),
            )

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
            p_points = [(int(x), int(y)) for y, x in obj_candidates]
            p_labels = [f"P{i}" for i in range(len(obj_candidates))]
            p_origins = self._compute_compact_label_origins(annotated.shape, p_points, p_labels)
            for i, (y, x) in enumerate(obj_candidates):
                cv2.circle(annotated, (int(x), int(y)), 10, (255, 0, 0), -1)
                cv2.circle(annotated, (int(x), int(y)), 6, (255, 255, 255), -1)
                self._draw_text_with_plate(
                    annotated,
                    f"P{i}",
                    p_origins[i],
                    font_scale=0.45,
                    color=(255, 0, 0),
                )

        # Draw Q points in target tile (BLUE) - target keypoint candidates
        q_points = [(int(x), int(y)) for y, x, _d in target_candidates]
        q_labels = [f"Q{i}" for i in range(len(target_candidates))]
        q_origins = self._compute_compact_label_origins(annotated.shape, q_points, q_labels)
        for i, (y, x, d) in enumerate(target_candidates):
            _ = d
            cv2.circle(annotated, (int(x), int(y)), 10, (0, 90, 255), -1)
            cv2.circle(annotated, (int(x), int(y)), 6, (255, 255, 255), -1)
            self._draw_text_with_plate(
                annotated,
                f"Q{i}",
                q_origins[i],
                font_scale=0.45,
                color=(0, 90, 255),
            )

        return annotated

    def _extract_tile_from_response(self, response: str) -> str:
        """Extract tile label (e.g., 'c3') from VLM response."""
        import re
        answer_match = re.search(r'answer\s*:\s*["\']?([a-e][1-5])["\']?', response.lower())
        if answer_match:
            return answer_match.group(1)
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
            placement_mode = str(waypoint_answer.get("placement_mode", "ee")).lower()
            pure_render_mode = placement_mode in (
                "pure_render",
                "pure_render_overlap",
                "pure_render_com_xy_ground",
            )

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
                hold_ok = bool(self.manip.holding_is_success(position_threshold=0.20)[0].item())
            except Exception:
                hold_ok = False
            print(f"  [INFO] Pre-place hold check: dist={hold_dist:.4f}m, hold_ok={hold_ok}")
            # Elongated / offset-COM grasps: COM can sit far from the EE and still be held.
            # Only hard-abort when the object is **clearly** on/near the table (very low COM z)
            # **and** the EE–COM gap is large.
            if (not hold_ok) and hold_dist > 0.24:
                if obj_now[2] < 0.055:
                    if pure_render_mode:
                        print(
                            "  [WARN] Object likely dropped, but pure-render placement "
                            "is enabled; continuing with direct object placement."
                        )
                    elif getattr(self, "heuristic_manip_reported_success", False):
                        print(
                            "  [WARN] Hold geometry ambiguous (low COM + far EE) but "
                            "heuristic grasp pipeline reported success; continuing placement."
                        )
                    else:
                        print(
                            "  [ERROR] Object likely dropped (COM very low + far from EE); "
                            "aborting placement."
                        )
                        return False
                else:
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
            if self.transform_suspect and not pure_render_mode:
                print("  [ERROR] Transform self-check marked this state as inconsistent. Aborting placement.")
                return False
            if self.transform_suspect and pure_render_mode:
                print(
                    "  [WARN] Transform self-check marked this state as inconsistent, "
                    "but pure-render placement is enabled; continuing with direct object placement."
                )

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
            if placement_mode in ("pure_render", "pure_render_overlap", "pure_render_com_xy_ground"):
                print("  [PURE_RENDER] Bypassing EE motion; placing object directly.")
                if self.temporal_order_vqa_enabled:
                    self.capture_temporal_order_frame("action_mid_1")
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
                for step_idx in range(40):
                    self.object_prim.write_root_pose_to_sim(obj_state, env_ids=env_ids)
                    self.object_prim.write_data_to_sim()
                    self.manip.step()
                    if step_idx == 4 and self.temporal_order_vqa_enabled:
                        self.capture_temporal_order_frame("action_mid_2")

                if self.temporal_order_vqa_enabled:
                    self.capture_temporal_order_frame("post_place")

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
                video_saved = True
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
            # ``BaseSimulator.move_to`` / ``_move_to_ik_impl`` treat (pos, quat) as **world** frame
            # and convert to the robot base frame internally. Do not pre-subtract here.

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

            def _refresh_ee_quat() -> None:
                nonlocal ee_quat_current
                _, q_now = self.get_ee_pose()
                ee_quat_current = torch.tensor(
                    q_now, dtype=torch.float32, device=device
                ).unsqueeze(0)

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
                print(f"  [MOVE] {tag}: {goal_world[:3]}")
                q6_hook = self._make_action_recognition_substep_hook(tag)
                if q6_hook is not None:
                    self.manip.set_post_apply_actions_hook(q6_hook, reset_index=True)
                try:
                    _res = self.manip.move_to(goal_t_b, ee_quat_b, gripper_open=gripper_open)
                finally:
                    if q6_hook is not None:
                        self.manip.clear_post_apply_actions_hook()
                if isinstance(_res, tuple) and len(_res) == 2:
                    _jp, _success = _res
                    if torch.any(_success == False):
                        return False
                self.manip.wait(gripper_open=gripper_open, steps=int(wait_steps))
                return True

            # Stage A: approach above target first to improve MP success.
            approach = gripper_target.copy()
            approach[2] = max(float(ee_pos[2]), float(gripper_target[2] + 0.12))

            _q9_hook_active = False
            if bool(self.forward_dynamics_flag):
                from benchmark.forward_dynamics_question import make_forward_dynamics_approach_hook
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

            # Q7: "mid" frame 1 — stable over goal (avoid mid-trajectory FOV when object can leave the frame)
            if self.temporal_order_vqa_enabled:
                self.capture_temporal_order_frame("action_mid_1")

            # Stage B: single descend step (requested).
            if not _move_world(gripper_target, "descend_final", wait_steps=6):
                print("  [ERROR] Descend-to-release failed; aborting placement.")
                return False

            ee_after_desc, _ = self.get_ee_pose()
            descend_err = float(np.linalg.norm(ee_after_desc - gripper_target[:3]))
            if descend_err > 0.022:
                print(
                    f"  [INFO] Descend position error {descend_err*1000:.1f}mm — "
                    "IK-only refine toward put-down pose."
                )
                was_mp = bool(self.manip.enable_motion_planning)
                self.manip.enable_motion_planning = False
                try:
                    _refresh_ee_quat()
                    if not _move_world(
                        gripper_target, "refine_putdown", gripper_open=False, wait_steps=8
                    ):
                        print("  [WARN] refine_putdown did not converge; continuing.")
                finally:
                    self.manip.enable_motion_planning = was_mp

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

            # Q7: "mid" frame 2 — object on table, gripper still closed (before FOV/empty-table artifacts from mid-trajectory)
            if self.temporal_order_vqa_enabled:
                self.capture_temporal_order_frame("action_mid_2")

            # Step 3: Release object
            print(f"  [2/2] Releasing object...")
            self.manip.wait(gripper_open=True, steps=24)

            # Wait after gripper opens, then lift/retreat.
            wait_after_release_steps = int(waypoint_answer.get("wait_after_release_steps", 35))
            if wait_after_release_steps > 0:
                print(f"  [WAIT] after_release_steps={wait_after_release_steps}")
                self.manip.wait(gripper_open=True, steps=wait_after_release_steps)

            # Step 4: Post-contact retreat — refresh EE, lift clear, then exit waypoint.
            _refresh_ee_quat()
            ee_after_rel, _ = self.get_ee_pose()
            lift_clear = ee_after_rel.copy()
            lift_clear[2] = max(
                float(lift_clear[2] + 0.12),
                float(gripper_target[2]) + 0.10,
            )
            if not _move_world(
                lift_clear, "post_lift_clear", gripper_open=True, wait_steps=12
            ):
                print("  [WARN] Post vertical lift failed; attempting exit anyway.")

            _refresh_ee_quat()
            ee_for_exit, _ = self.get_ee_pose()
            post_retreat = post_gripper_target.copy()
            post_retreat[2] = max(
                float(post_retreat[2] + 0.10),
                float(gripper_target[2] + 0.08),
                float(ee_for_exit[2]) + 0.05,
            )
            if not _move_world(post_retreat, "post_contact", gripper_open=True):
                was_mp2 = bool(self.manip.enable_motion_planning)
                try:
                    self.manip.enable_motion_planning = False
                    if not _move_world(
                        post_retreat, "post_contact_ik", gripper_open=True, wait_steps=12
                    ):
                        print("  [WARN] Post-contact retreat failed after release.")
                finally:
                    self.manip.enable_motion_planning = was_mp2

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

    # ============ VLM Communication ============

    def _query_vlm(self, image: np.ndarray, prompt: str) -> str:
        """Query VLM server with image and prompt."""
        import time
        from datetime import datetime

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        query_idx = len(self.vlm_queries)

        # Save image
        image_path = self.output_dir / f"vlm_query_{query_idx:03d}_{timestamp}.png"
        Image.fromarray(image).save(image_path)

        try:
            import requests

            # Convert image to base64
            pil_img = Image.fromarray(image)
            buffer = BytesIO()
            pil_img.save(buffer, format='PNG')
            image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

            # Send request
            response = requests.post(
                f"{self.vlm_url}/query",
                json={"image_base64": image_base64, "prompt": prompt},
                timeout=60
            )

            if response.status_code == 200:
                result = response.json().get("response", "")
            else:
                print(f"  [Warning] VLM error: {response.status_code}")
                result = f"ERROR: HTTP {response.status_code}"

        except Exception as e:
            print(f"  [Warning] VLM query failed: {e}")
            result = f"ERROR: {str(e)}"

        # Log query
        self.vlm_queries.append({
            "timestamp": timestamp,
            "prompt": prompt,
            "response": result,
            "image_path": str(image_path)
        })

        # Save to JSON file
        self._save_vlm_log()

        return result

    def _save_vlm_log(self) -> None:
        """Save VLM query log to JSON file."""
        import json
        log_path = self.output_dir / "vlm_queries.json"
        with open(log_path, 'w') as f:
            json.dump(self.vlm_queries, f, indent=2)

    def _query_vlm_simple(self, image: np.ndarray, task: str, num_candidates: int) -> Dict:
        """Query VLM server with simple_select endpoint."""
        import time
        from datetime import datetime

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        query_idx = len(self.vlm_queries)

        # Save image
        image_path = self.output_dir / f"vlm_simple_{query_idx:03d}_{timestamp}.png"
        Image.fromarray(image).save(image_path)

        prompt = f"Select waypoint for task: {task} (num_candidates={num_candidates})"

        try:
            import requests

            pil_img = Image.fromarray(image)
            buffer = BytesIO()
            pil_img.save(buffer, format='PNG')
            image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

            response = requests.post(
                f"{self.vlm_url}/simple_select",
                json={"image_base64": image_base64, "task": task},
                timeout=60
            )

            if response.status_code == 200:
                result = response.json()
            else:
                # Fallback
                result = self._fallback_waypoint_selection(task)
                result = {**result, "_fallback": True, "_error": f"HTTP {response.status_code}"}

        except Exception as e:
            print(f"  [Warning] VLM query failed: {e}, using fallback")
            result = self._fallback_waypoint_selection(task)
            result = {**result, "_fallback": True, "_error": str(e)}

        # Log query
        self.vlm_queries.append({
            "timestamp": timestamp,
            "prompt": prompt,
            "response": result,
            "image_path": str(image_path),
            "endpoint": "simple_select"
        })

        # Save to JSON file
        self._save_vlm_log()

        return result

    def _fallback_waypoint_selection(self, task: str) -> Dict:
        """Rule-based fallback for waypoint selection."""
        task_lower = task.lower()
        if 'right' in task_lower:
            target = 'd3'
            pre = 'c3'
            post = 'e3'
        elif 'left' in task_lower:
            target = 'b3'
            pre = 'a3'
            post = 'c3'
        else:
            target = 'c3'
            pre = 'b3'
            post = 'd3'

        return {
            "target": target,
            "function_idx": 1,
            "pre_contact_tile": pre,
            "post_contact_tile": post
        }

    # ============ Annotation Helpers ============

    @staticmethod
    def _draw_text_with_plate(
        image: np.ndarray,
        text: str,
        origin: Tuple[int, int],
        *,
        font_scale: float,
        color: Tuple[int, int, int],
        thickness: int = 2,
    ) -> None:
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        x, y = origin
        cv2.rectangle(image, (x - 3, y - th - 4), (x + tw + 3, y + base + 3), (0, 0, 0), -1)
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)

    @staticmethod
    def _compute_compact_label_origins(
        image_shape: Tuple[int, int, int],
        points_xy: List[Tuple[int, int]],
        labels: List[str],
        *,
        font_scale: float = 0.45,
        thickness: int = 2,
        pad: int = 4,
    ) -> List[Tuple[int, int]]:
        h, w = image_shape[:2]
        n = len(points_xy)
        if n == 0:
            return []
        order = sorted(range(n), key=lambda idx: (points_xy[idx][0], points_xy[idx][1]))
        origins: List[Tuple[int, int]] = [(0, 0)] * n
        placed_boxes: List[Tuple[int, int, int, int]] = []
        for rank, idx in enumerate(order):
            x, y = points_xy[idx]
            label = labels[idx]
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            prefer_top = (rank % 2 == 0)
            top_y = y - 12
            bot_y = y + th + 14
            x_center = x - (tw // 2)
            primary_y = top_y if prefer_top else bot_y
            secondary_y = bot_y if prefer_top else top_y
            candidates: List[Tuple[int, int, int]] = []
            for dx in (0, 6, -6, 10, -10):
                candidates.append((x_center + dx, primary_y, 0))
            for dx in (0, 6, -6, 10, -10):
                candidates.append((x_center + dx, secondary_y, 20))

            best_origin = (
                int(np.clip(x_center, 0, max(0, w - tw - pad))),
                int(np.clip(primary_y, th + pad, max(th + pad, h - base - pad))),
            )
            best_score = float("inf")
            for tx_raw, ty_raw, lane_penalty in candidates:
                tx = int(np.clip(tx_raw, 0, max(0, w - tw - pad)))
                ty = int(np.clip(ty_raw, th + pad, max(th + pad, h - base - pad)))
                box = (tx - pad, ty - th - pad, tx + tw + pad, ty + base + pad)
                overlap = 0
                for bx0, by0, bx1, by1 in placed_boxes:
                    ix0, iy0 = max(box[0], bx0), max(box[1], by0)
                    ix1, iy1 = min(box[2], bx1), min(box[3], by1)
                    if ix1 > ix0 and iy1 > iy0:
                        overlap += (ix1 - ix0) * (iy1 - iy0)
                score = overlap * 1_000_000.0 + lane_penalty + abs(tx - x_center)
                if score < best_score:
                    best_score = score
                    best_origin = (tx, ty)
            tx, ty = best_origin
            placed_boxes.append((tx - pad, ty - th - pad, tx + tw + pad, ty + base + pad))
            origins[idx] = best_origin
        return origins

    @staticmethod
    def _compute_label_origins(
        image_shape: tuple[int, int, int],
        points_xy: List[Tuple[int, int]],
        labels: List[str],
        *,
        font_scale: float = 0.9,
        thickness: int = 2,
        pad: int = 7,
    ) -> List[Tuple[int, int]]:
        """Place text labels around points while minimizing overlap."""
        h, w = image_shape[:2]
        placed_boxes: List[Tuple[int, int, int, int]] = []
        origins: List[Tuple[int, int]] = []
        offsets: List[Tuple[int, int]] = [
            (22, -18),
            (22, 18),
            (-42, -18),
            (-42, 18),
            (26, 0),
            (-46, 0),
            (0, -24),
            (0, 24),
        ]

        for (x, y), label in zip(points_xy, labels):
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            best_origin = (
                int(np.clip(x + 22, 0, max(0, w - tw - pad))),
                int(np.clip(y - 18, th + pad, max(th + pad, h - base - pad))),
            )
            best_score = float("inf")
            for ox, oy in offsets:
                tx = int(np.clip(x + ox, 0, max(0, w - tw - pad)))
                ty = int(np.clip(y + oy, th + pad, max(th + pad, h - base - pad)))
                box = (tx - pad, ty - th - pad, tx + tw + pad, ty + base + pad)
                overlap = 0
                for bx0, by0, bx1, by1 in placed_boxes:
                    ix0, iy0 = max(box[0], bx0), max(box[1], by0)
                    ix1, iy1 = min(box[2], bx1), min(box[3], by1)
                    if ix1 > ix0 and iy1 > iy0:
                        overlap += (ix1 - ix0) * (iy1 - iy0)
                score = overlap * 1_000_000.0 + abs(ox) + 0.35 * abs(oy)
                if score < best_score:
                    best_score = score
                    best_origin = (tx, ty)

            tx, ty = best_origin
            placed_boxes.append((tx - pad, ty - th - pad, tx + tw + pad, ty + base + pad))
            origins.append(best_origin)

        return origins

    @staticmethod
    def _build_q1_prompt(question_text: str, candidates: List[Dict]) -> str:
        prompt = (
            "You are selecting the best robot grasp candidate from the image.\n"
            "Choose the single option that most likely succeeds in grasping the manipulated object.\n\n"
            f"Question: {question_text}\n\n"
            "Options:"
        )
        labels = ['A', 'B', 'C', 'D']
        for i, cand in enumerate(candidates):
            pos = cand.get('position', 'unknown')
            desc = cand.get('description', f"Position at {pos}")
            prompt += f"\n{labels[i]}. {desc}"
        prompt += (
            "\n\nReturn exactly one line in this format:\n"
            "Answer: <A|B|C|D>\n"
            "Example: Answer: B"
        )
        return prompt

    def _annotate_grasp_candidates(self, image: np.ndarray, candidates: List[Dict]) -> np.ndarray:
        """Annotate image with grasp candidates (A, B, C, D)."""
        annotated = image.copy()
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
        labels = ['A', 'B', 'C', 'D']
        points: List[Tuple[int, int]] = []

        for i, cand in enumerate(candidates):
            pos = cand.get('position', [0, 0])
            if isinstance(pos, (list, tuple, np.ndarray)):
                x, y = int(pos[0]), int(pos[1])
                points.append((x, y))
                cv2.circle(annotated, (x, y), 15, colors[i], -1)

        origins = self._compute_label_origins(
            annotated.shape,
            points,
            labels[: len(points)],
            font_scale=0.9,
            thickness=2,
            pad=7,
        )
        for i, (tx, ty) in enumerate(origins):
            cv2.putText(
                annotated,
                labels[i],
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                colors[i],
                2,
            )

        return annotated

    def _annotate_waypoint_selection(
        self,
        image: np.ndarray,
        candidates: List[Tuple[int, int]]
    ) -> np.ndarray:
        """Annotate image with grid and waypoint candidates."""
        annotated = image.copy()
        h, w = image.shape[:2]

        # Draw grid
        rows, cols = 5, 5
        col_labels = ['a', 'b', 'c', 'd', 'e']
        row_labels = ['5', '4', '3', '2', '1']

        # Grid lines
        for i in range(1, cols):
            x = i * w // cols
            cv2.line(annotated, (x, 0), (x, h), (128, 128, 128), 1)
        for i in range(1, rows):
            y = i * h // rows
            cv2.line(annotated, (0, y), (w, y), (128, 128, 128), 1)

        # Grid labels
        for i in range(cols):
            x = i * w // cols + w // cols // 2
            cv2.putText(annotated, col_labels[i], (x - 5, h - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        # Candidates
        for i, (y, x) in enumerate(candidates):
            cv2.circle(annotated, (x, y), 12, (0, 200, 255), -1)
            cv2.circle(annotated, (x, y), 8, (255, 255, 255), -1)
            cv2.putText(annotated, str(i + 1), (x - 5, y + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

        return annotated

    def _annotate_table_waypoints(
        self,
        image: np.ndarray,
        table_candidates: List[Tuple[int, int, float]]
    ) -> np.ndarray:
        """
        Annotate image with grid and table surface keypoints (MOKA-style).

        Candidates are labeled as Q[i] similar to MOKA's target object keypoints.

        Args:
            image: RGB image
            table_candidates: List of (y, x, depth) tuples

        Returns:
            Annotated image with grid and Q[i] labels
        """
        annotated = image.copy()
        h, w = image.shape[:2]

        # Draw 5x5 grid
        rows, cols = 5, 5
        col_labels = ['a', 'b', 'c', 'd', 'e']
        row_labels = ['5', '4', '3', '2', '1']

        # Grid lines
        for i in range(1, cols):
            x = i * w // cols
            cv2.line(annotated, (x, 0), (x, h), (255, 255, 255), 1)
        for i in range(1, rows):
            y = i * h // rows
            cv2.line(annotated, (0, y), (w, y), (255, 255, 255), 1)

        # Grid labels (columns at bottom, rows on left)
        for i in range(cols):
            x = i * w // cols + w // cols // 2
            cv2.putText(annotated, col_labels[i], (x - 5, h - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        # Draw Q keypoints (blue like MOKA)
        q_points = [(int(x), int(y)) for y, x, _d in table_candidates]
        q_labels = [f"Q{i}" for i in range(len(table_candidates))]
        q_origins = self._compute_compact_label_origins(annotated.shape, q_points, q_labels)
        for i, (y, x, d) in enumerate(table_candidates):
            _ = d
            # Outer circle (blue)
            cv2.circle(annotated, (int(x), int(y)), 10, (0, 90, 255), -1)
            # Inner circle (white)
            cv2.circle(annotated, (int(x), int(y)), 6, (255, 255, 255), -1)
            # Label
            self._draw_text_with_plate(
                annotated,
                f"Q{i}",
                q_origins[i],
                font_scale=0.45,
                color=(0, 90, 255),
            )

        return annotated

    def _generate_fps_keypoints(
        self,
        segmask: np.ndarray,
        num_samples: int = 8
    ) -> List[Tuple[int, int]]:
        """Generate keypoints using Farthest Point Sampling on object region."""
        # Squeeze extra dimensions
        segmask = segmask.squeeze()
        if len(segmask.shape) == 1:
            segmask = segmask.reshape(-1, 1)
        obj_pixels = np.argwhere(segmask > 0)

        # If segmask is too small, generate points in circle around center
        if len(obj_pixels) < 100:
            # Use center of small segmask
            center = tuple(obj_pixels.mean(axis=0).astype(int)) if len(obj_pixels) > 0 else (segmask.shape[0]//2, segmask.shape[1]//2)
            cy, cx = center

            # Generate points in a circle pattern
            candidates = []
            radius = 15  # pixels
            for i in range(num_samples):
                angle = 2 * np.pi * i / num_samples
                y = int(cy + radius * np.sin(angle))
                x = int(cx + radius * np.cos(angle))
                # Clamp to image bounds
                y = max(0, min(segmask.shape[0]-1, y))
                x = max(0, min(segmask.shape[1]-1, x))
                candidates.append((y, x))
            return candidates

        # Original FPS for large masks
        if len(obj_pixels) > 5000:
            indices = np.random.choice(len(obj_pixels), 5000, replace=False)
            obj_pixels = obj_pixels[indices]

        # Center + FPS
        center = tuple(obj_pixels.mean(axis=0).astype(int))
        candidates = [center]

        selected = [0]
        distances = np.full(len(obj_pixels), np.inf)

        for _ in range(1, min(num_samples, len(obj_pixels))):
            last = selected[-1]
            new_dists = np.sum((obj_pixels - obj_pixels[last])**2, axis=1)
            distances = np.minimum(distances, new_dists)
            farthest = np.argmax(distances)
            selected.append(farthest)
            candidates.append(tuple(obj_pixels[farthest].astype(int)))

        return candidates

    def _world_to_camera(self, point_world: np.ndarray) -> np.ndarray:
        """Transform point from world frame to camera frame."""
        camera_pos = self.camera.data.pos_w[0].cpu().numpy()
        if hasattr(self.camera.data, "quat_w_opengl"):
            camera_quat = self.camera.data.quat_w_opengl[0].cpu().numpy()
        else:
            camera_quat = self.camera.data.quat_w_world[0].cpu().numpy()

        from scipy.spatial.transform import Rotation
        R = Rotation.from_quat([camera_quat[1], camera_quat[2], camera_quat[3], camera_quat[0]]).as_matrix()

        # OpenGL camera convention (validated against segmask projection checks).
        point_cam = R.T @ (point_world - camera_pos)
        return point_cam

    def _generate_table_keypoints(
        self,
        depth: np.ndarray,
        num_samples: int = 8,
        table_height_range: Tuple[float, float] = (0.0, 0.1)
    ) -> List[Tuple[int, int, float]]:
        """
        Generate candidate keypoints on the table surface using depth data.

        Samples points on the table surface (where depth is valid and within
        the expected table height range) using FPS for uniform distribution.

        Args:
            depth: 2D depth array
            num_samples: Number of keypoints to generate
            table_height_range: Expected table height range in camera frame (m)

        Returns:
            List of (y, x, depth) tuples for table surface keypoints
        """
        h, w = depth.shape

        # Find valid table pixels (valid depth, not too far)
        valid_mask = (depth > 0.3) & (depth < 1.5) & np.isfinite(depth)
        table_pixels = np.argwhere(valid_mask)

        if len(table_pixels) < num_samples:
            # Fallback: sample from center region
            center_y, center_x = h // 2, w // 2
            return [(center_y, center_x, depth[center_y, center_x])]

        # Subsample if too many
        if len(table_pixels) > 10000:
            indices = np.random.choice(len(table_pixels), 10000, replace=False)
            table_pixels = table_pixels[indices]

        # FPS for uniform distribution
        candidates = []
        selected = [0]  # Start with center-ish point

        # Find approximate center
        center_idx = np.argmin(np.sum((table_pixels - np.array([h//2, w//2]))**2, axis=1))
        selected[0] = center_idx
        candidates.append(tuple(table_pixels[center_idx]) + (depth[table_pixels[center_idx][0], table_pixels[center_idx][1]],))

        distances = np.full(len(table_pixels), np.inf)

        for _ in range(1, min(num_samples, len(table_pixels))):
            last = selected[-1]
            # Euclidean distance in pixel space
            new_dists = np.sum((table_pixels - table_pixels[last])**2, axis=1)
            distances = np.minimum(distances, new_dists)
            farthest = np.argmax(distances)
            selected.append(farthest)
            y, x = table_pixels[farthest]
            candidates.append((int(y), int(x), float(depth[y, x])))

        return candidates

    def _sample_waypoint_in_tile(
        self,
        tile: str,
        rgb_shape: Tuple[int, int, int],
        depth: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """
        Randomly sample a waypoint within a tile (MOKA-style).

        Args:
            tile: Tile identifier (e.g., "c3")
            rgb_shape: Shape of RGB image for grid calculation
            depth: Depth array for getting depth at sampled point

        Returns:
            (pixel_coords, depth_value) where pixel_coords is [x, y]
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

        # Sample center of tile instead of random (more predictable)
        x = (x_min + x_max) / 2
        y = (y_min + y_max) / 2
        print(f"[DEBUG] Sampled center of tile {tile}: pixel=({x:.1f}, {y:.1f})")

        # Get depth at sampled point
        ix, iy = int(x), int(y)
        if 0 <= ix < w and 0 <= iy < h:
            d = depth[iy, ix]
            if d <= 0 or not np.isfinite(d):
                # Use median depth of tile if invalid
                tile_depths = depth[y_min:y_max, x_min:x_max]
                valid = tile_depths[(tile_depths > 0) & np.isfinite(tile_depths)]
                d = np.median(valid) if len(valid) > 0 else 0.6
        else:
            d = 0.6

        return np.array([x, y]), d

    def _save_image(self, image: np.ndarray, name: str) -> None:
        """Save image to output directory."""
        path = self.output_dir / f"{name}.png"
        if len(image.shape) == 3 and image.shape[2] == 3:
            cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        else:
            cv2.imwrite(str(path), image)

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
