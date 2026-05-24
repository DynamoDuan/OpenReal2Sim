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

# Shared choice colors for the grasp MCQ (Q1). Index order is the single source
# of truth: candidate i is drawn in GRASP_CHOICE_COLORS[i] and answered by that
# color name. RGB tuples (images are RGB-ordered at annotation time).
GRASP_CHOICE_COLORS: List[Tuple[str, Tuple[int, int, int]]] = [
    ("red", (220, 30, 30)),
    ("green", (30, 180, 30)),
    ("blue", (40, 90, 240)),
    ("yellow", (240, 210, 30)),
]


class VisualizerMixin:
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
    # ============ Annotation Helpers ============

    def _annotate_grasp_candidates(self, image: np.ndarray, candidates: List[Dict]) -> np.ndarray:
        """Annotate grasp candidates as colored dots + grasp-direction arrows.

        Each candidate ``i`` is drawn in ``GRASP_CHOICE_COLORS[i]``. ``arrow_end``
        (precomputed by projecting the approach axis into the image) gives the
        grasp/approach direction. White halos keep dots/arrows visible over
        textured backgrounds.
        """
        annotated = image.copy()
        colors = [c for _, c in GRASP_CHOICE_COLORS]

        for i, cand in enumerate(candidates):
            pos = cand.get('position', [0, 0])
            if not isinstance(pos, (list, tuple, np.ndarray)):
                continue
            x, y = float(pos[0]), float(pos[1])
            col = colors[i % len(colors)]

            # bar_end gives the gripper *opening* (jaw / finger-closing) direction
            # on screen = the projected finger axis. The crossbar (palm) aligns
            # with it; the fingers + wrist stem run perpendicular.
            end = cand.get('bar_end')
            if isinstance(end, (list, tuple, np.ndarray)) and len(end) == 2:
                jx, jy = float(end[0]) - x, float(end[1]) - y
            else:
                jx, jy = 1.0, 0.0
            n = float(np.hypot(jx, jy)) or 1.0
            jx, jy = jx / n, jy / n          # unit jaw axis (crossbar)
            dx, dy = -jy, jx                 # unit finger/stem axis (perp to jaw)

            self._draw_gripper_icon(annotated, x, y, dx, dy, jx, jy, col)

        return annotated

    def _draw_gripper_icon(self, img, x, y, dx, dy, px, py, col,
                           half_w: int = 10, finger_len: int = 11, stem_len: int = 11) -> None:
        """Parallel-jaw gripper glyph: two fingers + palm bar + wrist stem.

        Mouth (open side) is centered at (x, y) and faces the approach direction
        (dx, dy); the stem trails back toward the wrist. (px, py) is the jaw-width
        axis. Drawn with a white halo for contrast.
        """
        def P(ax, ay):
            return (int(round(ax)), int(round(ay)))

        # Fingertips at the mouth (straddling the grasp point along the jaw axis).
        t1 = (x + half_w * px, y + half_w * py)
        t2 = (x - half_w * px, y - half_w * py)
        # Finger backs / palm corners (one finger length back along -approach).
        b1 = (t1[0] - finger_len * dx, t1[1] - finger_len * dy)
        b2 = (t2[0] - finger_len * dx, t2[1] - finger_len * dy)
        palm_mid = (x - finger_len * dx, y - finger_len * dy)
        stem_end = (palm_mid[0] - stem_len * dx, palm_mid[1] - stem_len * dy)

        segments = [
            (P(*t1), P(*b1)),   # finger 1
            (P(*t2), P(*b2)),   # finger 2
            (P(*b1), P(*b2)),   # palm bar
            (P(*palm_mid), P(*stem_end)),  # wrist stem
        ]
        for a, b in segments:  # white halo
            cv2.line(img, a, b, (255, 255, 255), 5, cv2.LINE_AA)
        for a, b in segments:  # colored glyph
            cv2.line(img, a, b, col, 2, cv2.LINE_AA)
        # Mark the grasp point.
        cv2.circle(img, P(x, y), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, P(x, y), 2, col, -1, cv2.LINE_AA)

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
        for i, (y, x, d) in enumerate(table_candidates):
            # Outer circle (blue)
            cv2.circle(annotated, (int(x), int(y)), 10, (255, 0, 0), -1)
            # Inner circle (white)
            cv2.circle(annotated, (int(x), int(y)), 6, (255, 255, 255), -1)
            # Label
            cv2.putText(annotated, f"Q{i}", (int(x) + 12, int(y) + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 2)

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
