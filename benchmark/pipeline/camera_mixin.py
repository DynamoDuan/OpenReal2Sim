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
from PIL import Image

class CameraMixin:
    def _manipulated_prim_name(self) -> Optional[str]:
        """Prim name (e.g. 'object_01') of the manipulated object, from object_prim.

        Used to key the object segmentation mask to the *manipulated* object
        rather than the first/largest 'object' instance.
        """
        import re as _re
        try:
            op = getattr(self, "object_prim", None)
            prim_path = getattr(getattr(op, "cfg", None), "prim_path", None)
            if prim_path:
                m = _re.search(r"object_\d+", str(prim_path))
                if m:
                    return m.group(0)
        except Exception:  # noqa: BLE001
            pass
        return None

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
        fg_mask = None  # robot + objects, for real-background compositing
        robot_mask = None

        # Try different possible keys
        for seg_key in ["instance_id_segmentation_fast", "segmask", "instance_segmentation"]:
            if seg_key in self.camera.data.output:
                segmask_raw = self.camera.data.output[seg_key][e].cpu().numpy()
                segmask_2d = segmask_raw.squeeze() if segmask_raw.ndim == 3 else segmask_raw

                # Get object instance ID from camera info (must index **this** env when B>1).
                obj_id = None
                # Manipulated object's prim name (e.g. "object_01"). When known, the
                # segmask must be *that* object only — empty if it is occluded — and
                # must never silently substitute a different object (which gave Q3 a
                # wrong-object GT when the held object was hidden in the gripper).
                target_obj = self._manipulated_prim_name()
                fg_ids = []       # robot + all objects (everything that is NOT background)
                object_ids = []   # object instances only (no robot, no background)
                robot_ids = []    # robot instances only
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
                        # idToLabels is GLOBAL across all envs, but segmask_2d is only
                        # THIS env's image. Restrict to this env's instances, else we
                        # match another env's "object_01" (0 px here) -> empty mask.
                        env_tag = f"/env_{e}/"
                        any_env_tagged = any(
                            env_tag in str(
                                (lv.get("label", "") if isinstance(lv, dict) else lv)
                            ).lower()
                            for lv in id_to_labels.values()
                        )
                        obj_id_fallback = None
                        for id_val, label_info in id_to_labels.items():
                            label = (
                                label_info.get("label", "unknown")
                                if isinstance(label_info, dict)
                                else str(label_info)
                            )
                            low = str(label).lower()
                            # Skip other envs' instances when env paths are present.
                            if any_env_tagged and env_tag not in low:
                                continue
                            if ("object" in low or "robot" in low) and "background" not in low:
                                fg_ids.append(id_val)
                            if "robot" in low and "background" not in low:
                                robot_ids.append(id_val)
                            is_object = (
                                "object" in low
                                and "robot" not in low
                                and "background" not in low
                            )
                            if is_object:
                                object_ids.append(id_val)
                                if target_obj and target_obj in low:
                                    obj_id = id_val  # this env's manipulated object
                                elif obj_id_fallback is None:
                                    obj_id_fallback = id_val
                        # Only substitute another object when we *don't know* which
                        # is the manipulated one. If target_obj is known but unmatched
                        # (occluded), leave obj_id None -> empty mask -> caller skips.
                        if obj_id is None and not target_obj:
                            obj_id = obj_id_fallback
                # Foreground mask (robot + objects) for real-background compositing.
                fg_id_set = set()
                for fid in fg_ids:
                    fg_id_set.add(fid)
                    try:
                        fg_id_set.add(int(fid))
                    except (TypeError, ValueError):
                        pass
                fg_mask = (
                    np.isin(segmask_2d, list(fg_id_set))
                    if fg_id_set
                    else np.zeros(segmask_2d.shape, dtype=bool)
                )

                robot_id_set = set()
                for rid in robot_ids:
                    robot_id_set.add(rid)
                    try:
                        robot_id_set.add(int(rid))
                    except (TypeError, ValueError):
                        pass
                robot_mask = (
                    np.isin(segmask_2d, list(robot_id_set)).astype(np.uint8)
                    if robot_id_set
                    else np.zeros(segmask_2d.shape, dtype=np.uint8)
                )

                # Use the object ID we found
                segmask = np.zeros((segmask_2d.shape[0], segmask_2d.shape[1]), dtype=np.uint8)
                if obj_id is not None:
                    segmask = (segmask_2d == obj_id).astype(np.uint8)
                    if int(np.count_nonzero(segmask)) == 0:
                        # id/dtype mismatch across numpy vs USD (e.g. str vs int keys)
                        try:
                            oid = int(obj_id)
                        except (TypeError, ValueError):
                            oid = obj_id
                        segmask = (segmask_2d == oid).astype(np.uint8)
                if int(np.count_nonzero(segmask)) == 0 and not target_obj:
                    # Manipulated object unknown: best-effort largest *object* instance
                    # (never background/robot). When the manipulated object IS known
                    # but occluded, we intentionally leave the mask empty so callers
                    # skip rather than label the wrong object.
                    cand_ids = set()
                    for oid_v in object_ids:
                        cand_ids.add(oid_v)
                        try:
                            cand_ids.add(int(oid_v))
                        except (TypeError, ValueError):
                            pass
                    best_c = -1
                    best_u = None
                    for u in cand_ids:
                        c = int(np.count_nonzero(segmask_2d == u))
                        if c > best_c:
                            best_c = c
                            best_u = u
                    if best_u is not None and best_c > 0:
                        segmask = (segmask_2d == best_u).astype(np.uint8)
                        obj_id = best_u
                break
        else:
            # Create dummy mask
            segmask = np.zeros((rgb.shape[0], rgb.shape[1]), dtype=np.uint8)

        if robot_mask is None:
            robot_mask = np.zeros((rgb.shape[0], rgb.shape[1]), dtype=np.uint8)

        # Replace the simulated background with the real captured photo so the
        # VLM sees a photorealistic image (sim robot+objects over real bg).
        rgb_raw = rgb
        bg_rgb = self._get_background_rgb()
        if bg_rgb is not None and fg_mask is not None and fg_mask.any():
            if bg_rgb.shape[:2] != rgb.shape[:2]:
                bg_rgb = cv2.resize(
                    bg_rgb, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA
                )
            rgb = np.where(fg_mask[..., None], rgb, bg_rgb).astype(rgb.dtype)

        return {
            "rgb": rgb,
            "rgb_raw": rgb_raw,
            "depth": depth,
            "segmask": segmask,
            "robot_mask": robot_mask,
        }

    def _get_background_rgb(self) -> Optional[np.ndarray]:
        """Real captured background photo (RGB uint8), cached. None if unavailable.

        The eval path stores the raw task.json as ``settle_task_config`` (a dict)
        whose ``background_cfg.background_rgb_path`` is a docker path
        (``/app/tasks/<key>/bg_rgb.jpg``) that must be resolved to the local
        ``ok_task``/``tasks`` dir.
        """
        cached = getattr(self, "_bg_rgb_cache", "unset")
        if not isinstance(cached, str):
            return cached

        bg = None
        try:
            raw_path = None
            key = ""
            tc = getattr(self, "settle_task_config", None)
            if isinstance(tc, dict):
                key = str(tc.get("task_key", "") or "")
                raw_path = (tc.get("background_cfg") or {}).get("background_rgb_path")
            if not raw_path:
                # generation path: manip.task_cfg is a TaskCfg object
                mtc = getattr(getattr(self, "manip", None), "task_cfg", None)
                if mtc is not None:
                    raw_path = mtc.background_cfg.background_rgb_path

            candidates = []
            if raw_path:
                try:
                    from benchmark.sim_env.sim_utils_demo.demo_sim_utils import resolve_docker_path
                    candidates.append(resolve_docker_path(raw_path, key))
                except Exception:  # noqa: BLE001
                    pass
                candidates.append(raw_path)

            for p in candidates:
                if p and Path(p).is_file():
                    bg = np.asarray(Image.open(p).convert("RGB"))
                    break
            if bg is None:
                print(f"[WARNING] background compositing disabled: bg_rgb not found "
                      f"(raw={raw_path!r})")
        except Exception as exc:  # noqa: BLE001
            print(f"[WARNING] background photo load failed: {exc}")
            bg = None
        self._bg_rgb_cache = bg
        return bg

    def save_execution_video(self, video_name: str = "execution") -> str:
        """Save execution video from manip's collected frames."""
        if self.manip is None or "rgb" not in self.manip.save_dict:
            print("[WARNING] No RGB frames to save")
            return None

        import imageio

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

        # Save video
        video_path = self.output_dir / f"{video_name}.mp4"
        imageio.mimsave(str(video_path), frames, fps=10)
        print(f"[BenchmarkPipeline] Saved video to {video_path} ({len(frames)} frames)")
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
