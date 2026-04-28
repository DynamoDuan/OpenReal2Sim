"""
Standalone position VQA — minimal dependencies.

Supports six cardinal directions in the camera frame (up/down/left/right/front/back).
Random questions may be sampled during simulation.
"""

import torch
import random
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from enum import Enum


class Direction(Enum):
    """Six cardinal directions."""
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"
    FRONT = "front"
    BACK = "back"


@dataclass
class PositionQuestion:
    """Relative position question."""
    question: str
    obj1: str  # Query object (display name)
    obj2: str  # Reference object (display name)
    direction: Optional[Direction] = None  # Expected direction when sampling for training


@dataclass
class PositionAnswer:
    """Ground-truth relative pose answer."""
    direction: Direction
    confidence: float
    obj1_position: torch.Tensor  # Position in camera frame
    obj2_position: torch.Tensor  # Position in camera frame
    vector: torch.Tensor  # Relative vector obj1 - obj2


class SimplePositionVQA:
    """
    Relative-position VQA without PDDL.

    - Six cardinal directions in the camera frame
    - Random question generation
    """

    QUESTION_TYPE = "simple_position_vqa"

    def __init__(self, scene, camera_name: str = "camera", object_name_mapping: dict = None):
        """
        Args:
            scene: Isaac Lab interactive scene.
            camera_name: Camera prim name.
            object_name_mapping: Scene key -> display name, e.g. {'object_00': 'apple'}.
        """
        self.scene = scene
        self.camera_name = camera_name
        self.object_name_mapping = object_name_mapping or {}

        # Camera extrinsics
        self.camera_position = None
        self.camera_rotation = None
        self._extract_camera_extrinsics()

        # Objects usable for QA
        self.available_objects = self._get_available_objects()

        # Prompt templates
        self.question_templates = [
            "What is the position of {obj1} relative to {obj2}?",
            "Where is {obj1} compared to {obj2}?",
            "Is {obj1} above, below, left, right, in front of, or behind {obj2}?",
        ]

    def _extract_camera_extrinsics(self):
        """Read camera extrinsics (position + orientation)."""
        # Isaac Lab scene access pattern
        camera = None
        if hasattr(self.scene, '__getitem__'):
            try:
                camera = self.scene[self.camera_name]
            except KeyError:
                pass

        if camera is None:
            raise ValueError(f"Camera '{self.camera_name}' not found in scene")

        # Camera position in world frame
        if hasattr(camera.data, 'pos_w'):
            self.camera_position = camera.data.pos_w[0].cpu()
        else:
            raise ValueError("Cannot extract camera position")

        # Camera orientation quaternion
        if hasattr(camera.data, 'quat_w_ros'):
            self.camera_rotation = camera.data.quat_w_ros[0].cpu()
        elif hasattr(camera.data, 'quat_w'):
            self.camera_rotation = camera.data.quat_w[0].cpu()
        else:
            raise ValueError("Cannot extract camera rotation")

    @staticmethod
    def _to_xyz_tensor(value: torch.Tensor) -> torch.Tensor:
        """Normalize position-like tensors to shape (3,)."""
        tensor = value.detach().cpu() if isinstance(value, torch.Tensor) else torch.as_tensor(value).cpu()
        # Flatten batch-like dims while preserving last coordinate dim
        if tensor.dim() == 0:
            raise ValueError("Position tensor is scalar")
        if tensor.dim() == 1:
            if tensor.shape[0] < 3:
                raise ValueError(f"Position tensor has invalid shape: {tuple(tensor.shape)}")
            return tensor[:3]
        # For shapes like [N,3], [N,1,3], ...
        tensor = tensor.reshape(-1, tensor.shape[-1])
        if tensor.shape[-1] < 3:
            raise ValueError(f"Position tensor has invalid last dim: {tuple(tensor.shape)}")
        return tensor[0, :3]

    def _get_available_objects(self) -> List[str]:
        """Collect usable object display names from the scene."""
        objects = []
        seen_display_names = set()

        def _maybe_add_object(raw_key) -> None:
            key_str = str(raw_key)
            if not key_str.startswith("object"):
                return
            display_name = self.object_name_mapping.get(key_str, key_str)
            if display_name in seen_display_names:
                return
            seen_display_names.add(display_name)
            objects.append(display_name)
            # Ensure reverse lookup display name -> scene key works later
            if key_str not in self.object_name_mapping:
                self.object_name_mapping[key_str] = display_name

        try:
            # Prefer Isaac Lab entity list when present
            if hasattr(self.scene, "available_entities"):
                for key in self.scene.available_entities:
                    _maybe_add_object(key)

            # Fallback: iterate scene keys (sometimes more complete)
            if hasattr(self.scene, "keys"):
                for key in self.scene.keys():
                    _maybe_add_object(key)
        except Exception as e:
            print(f"Warning: Could not get scene objects: {e}")

        # Include robot end effector as a pseudo-object
        objects.append("end_effector")
        return objects

    def _get_object_position(self, obj_name: str) -> torch.Tensor:
        """World-frame COM/root position for an object."""
        if obj_name == 'end_effector':
            return self._get_end_effector_position()

        # Resolve display name -> scene key
        scene_key = obj_name
        for key, display_name in self.object_name_mapping.items():
            if display_name == obj_name:
                scene_key = str(key)
                break

        # Isaac Lab scene access (supports multiple key conventions)
        obj = None
        if hasattr(self.scene, "__getitem__"):
            candidate_keys = [scene_key]

            # object_XX may map to 0-based index or 1-based oid across components
            if isinstance(scene_key, str) and scene_key.startswith("object_"):
                try:
                    index_0_based = int(scene_key.split("_", 1)[1])
                    oid_1_based = index_0_based + 1
                    candidate_keys.extend(
                        [
                            str(index_0_based),
                            index_0_based,
                            str(oid_1_based),
                            oid_1_based,
                        ]
                    )
                except ValueError:
                    pass

            # Try scene[key]
            for key in candidate_keys:
                try:
                    obj = self.scene[key]
                    break
                except Exception:
                    continue

            # Fallback: scene["objects"][key]
            if obj is None:
                try:
                    objects_container = self.scene["objects"]
                    for key in candidate_keys:
                        try:
                            obj = objects_container[key]
                            break
                        except Exception:
                            continue
                except Exception:
                    pass

        if obj is None:
            raise ValueError(f"Object '{scene_key}' (display name: '{obj_name}') not found in scene")

        # Prefer COM fields; naming differs across asset types
        candidate_fields = [
            "com_w",
            "root_com_pos_w",
            "root_pos_w",
            "pos_w",
        ]
        for field_name in candidate_fields:
            if hasattr(obj.data, field_name):
                return self._to_xyz_tensor(getattr(obj.data, field_name))
        raise ValueError(f"Cannot get position for object '{scene_key}'")

    def _get_end_effector_position(self) -> torch.Tensor:
        """End-effector COM / EE pose in world frame."""
        # Candidate robot prim names
        robot_names = ['robot', 'robot_arm', 'franka', 'panda']
        robot = None

        scene_keys = set(self.scene.keys()) if hasattr(self.scene, "keys") else set()
        for name in robot_names:
            if name in scene_keys:
                try:
                    robot = self.scene[name]
                    break
                except Exception:
                    continue

        if robot is None:
            raise ValueError("Robot not found in scene")

        # Prefer gripper/hand COM from body_state_w
        if hasattr(robot.data, 'ee_com_w'):
            return self._to_xyz_tensor(robot.data.ee_com_w)
        elif hasattr(robot.data, 'ee_pos_w'):
            return self._to_xyz_tensor(robot.data.ee_pos_w)
        elif hasattr(robot.data, 'body_state_w'):
            body_state_w = robot.data.body_state_w
            # Typical shape [B, N_bodies, 13]; pick panda_hand explicitly, not body 0
            if body_state_w.dim() >= 3 and hasattr(robot, "body_names"):
                body_names = list(getattr(robot, "body_names"))
                hand_idx = None
                # Prefer exact Franka hand name
                if "panda_hand" in body_names:
                    hand_idx = body_names.index("panda_hand")
                else:
                    # Else match bodies containing hand/ee
                    for i, name in enumerate(body_names):
                        name_lower = str(name).lower()
                        if "hand" in name_lower or "ee" in name_lower:
                            hand_idx = i
                            break
                if hand_idx is not None:
                    return self._to_xyz_tensor(body_state_w[:, hand_idx, :3])
            # Final fallback: first body slice (legacy behavior)
            return self._to_xyz_tensor(body_state_w[..., :3])
        else:
            raise ValueError("Cannot find end effector position")

    def _world_to_camera_frame(self, world_pos: torch.Tensor) -> torch.Tensor:
        """World coordinates -> camera frame."""
        # Quaternion -> rotation matrix
        from scipy.spatial.transform import Rotation

        # Quaternion layout may be [w,x,y,z] or [x,y,z,w]
        quat = self.camera_rotation.numpy()
        if len(quat) == 4:
            # Try both conventions
            try:
                rotation = Rotation.from_quat(quat[[1, 2, 3, 0]])  # [x, y, z, w]
            except:
                rotation = Rotation.from_quat(quat)
        else:
            rotation = Rotation.from_quat(quat)

        rotation_matrix = torch.from_numpy(rotation.as_matrix()).float()

        # p_cam = R^T (p_world - t_cam)
        world_pos_3d = world_pos[:3] if world_pos.dim() > 1 else world_pos
        relative_pos = world_pos_3d - self.camera_position[:3]
        camera_pos = rotation_matrix.T @ relative_pos

        return camera_pos

    @staticmethod
    def _bbox_iou(
        bbox1: Tuple[int, int, int, int],
        bbox2: Tuple[int, int, int, int],
    ) -> float:
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        inter_w = max(0, inter_x_max - inter_x_min + 1)
        inter_h = max(0, inter_y_max - inter_y_min + 1)
        inter_area = float(inter_w * inter_h)
        area1 = float(max(0, x1_max - x1_min + 1) * max(0, y1_max - y1_min + 1))
        area2 = float(max(0, x2_max - x2_min + 1) * max(0, y2_max - y2_min + 1))
        union = area1 + area2 - inter_area + 1e-8
        return inter_area / union

    def _get_instance_mask(self, display_name: str) -> Optional[np.ndarray]:
        """Get instance segmentation mask for a display object name."""
        camera = self.scene[self.camera_name]
        if "instance_id_segmentation_fast" not in camera.data.output:
            return None
        seg = camera.data.output["instance_id_segmentation_fast"][0].detach().cpu().numpy()
        if seg.ndim == 3:
            seg = seg[..., 0]
        if seg.ndim != 2:
            return None

        try:
            id_to_labels = camera.data.info[0]["instance_id_segmentation_fast"]["idToLabels"]
        except Exception:
            return None

        target_scene_key = self._get_scene_key(display_name)
        target_name = str(display_name).lower()
        target_key = str(target_scene_key).lower()

        matched_ids: List[int] = []
        for raw_id, raw_label in id_to_labels.items():
            label = str(raw_label).lower()
            try:
                seg_id = int(raw_id)
            except Exception:
                continue

            if display_name == "end_effector":
                # End effector should bind to panda hand, not whole robot.
                if ("panda_hand" in label) or ("hand" in label and "robot" in label):
                    matched_ids.append(seg_id)
            else:
                if target_key in label or target_name in label:
                    matched_ids.append(seg_id)

        if not matched_ids:
            return None
        mask = np.isin(seg, matched_ids)
        if not mask.any():
            return None
        return mask

    @staticmethod
    def _mask_to_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        ys, xs = np.where(mask)
        if ys.size == 0 or xs.size == 0:
            return None
        return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

    def _get_direction(
        self,
        vec: torch.Tensor,
        obj1_name: Optional[str] = None,
        obj2_name: Optional[str] = None,
        obj1_cam: Optional[torch.Tensor] = None,
        obj2_cam: Optional[torch.Tensor] = None,
    ) -> Tuple[Direction, float]:
        """
        Infer dominant cardinal direction from relative vector.

        Args:
            vec: Relative vector (obj1 - obj2) in camera frame.

        Returns:
            (direction, confidence).
        """
        # Unit vector along relative displacement
        vec_norm = vec / (torch.norm(vec) + 1e-8)

        # Six axis directions (camera frame: x right, y down, z forward)
        directions = {
            Direction.RIGHT: torch.tensor([1.0, 0.0, 0.0]),
            Direction.LEFT: torch.tensor([-1.0, 0.0, 0.0]),
            Direction.DOWN: torch.tensor([0.0, 1.0, 0.0]),
            Direction.UP: torch.tensor([0.0, -1.0, 0.0]),
            Direction.FRONT: torch.tensor([0.0, 0.0, 1.0]),
            Direction.BACK: torch.tensor([0.0, 0.0, -1.0]),
        }

        # Optional bbox-aware axes: down-weight depth when masks overlap (pinching/occlusion).
        if (
            obj1_name is not None
            and obj2_name is not None
            and obj1_cam is not None
            and obj2_cam is not None
        ):
            mask1 = self._get_instance_mask(obj1_name)
            mask2 = self._get_instance_mask(obj2_name)
            if mask1 is not None and mask2 is not None:
                bbox1 = self._mask_to_bbox(mask1)
                bbox2 = self._mask_to_bbox(mask2)
                if bbox1 is not None and bbox2 is not None:
                    h, w = mask1.shape
                    c1x = 0.5 * (bbox1[0] + bbox1[2])
                    c1y = 0.5 * (bbox1[1] + bbox1[3])
                    c2x = 0.5 * (bbox2[0] + bbox2[2])
                    c2y = 0.5 * (bbox2[1] + bbox2[3])
                    dx_img = float((c1x - c2x) / max(1.0, float(w)))
                    dy_img = float((c1y - c2y) / max(1.0, float(h)))

                    z1 = float(obj1_cam[2].item())
                    z2 = float(obj2_cam[2].item())
                    dz_cam = z1 - z2
                    dz_norm = dz_cam / (abs(z1) + abs(z2) + 1e-8)

                    overlap = self._bbox_iou(bbox1, bbox2)
                    z_weight = 0.35 if overlap > 0.10 else 1.0

                    axis_scores = {
                        "x": abs(dx_img),
                        "y": abs(dy_img),
                        "z": abs(dz_norm) * z_weight,
                    }
                    best_axis = max(axis_scores, key=axis_scores.get)
                    total = axis_scores["x"] + axis_scores["y"] + axis_scores["z"] + 1e-8
                    confidence = float(axis_scores[best_axis] / total)

                    if best_axis == "x":
                        return (Direction.RIGHT if dx_img >= 0 else Direction.LEFT), confidence
                    if best_axis == "y":
                        # image y grows downward
                        return (Direction.DOWN if dy_img >= 0 else Direction.UP), confidence
                    return (Direction.FRONT if dz_cam >= 0 else Direction.BACK), confidence

        # Fallback: cosine similarity vs axis vectors in 3D
        best_direction = Direction.FRONT
        best_confidence = -1.0

        for direction, direction_vec in directions.items():
            similarity = torch.dot(vec_norm, direction_vec).item()
            if similarity > best_confidence:
                best_confidence = similarity
                best_direction = direction

        # Clamp similarity to non-negative confidence
        confidence = max(0.0, best_confidence)

        return best_direction, confidence

    def answer(self, obj1: str, obj2: str) -> PositionAnswer:
        """
        Relative pose of obj1 with respect to obj2 (display names).

        Args:
            obj1: Query object display name.
            obj2: Reference object display name.

        Returns:
            PositionAnswer with directions and tensors in camera frame.
        """
        # World-frame COM positions
        obj1_world = self._get_object_position(obj1)
        obj2_world = self._get_object_position(obj2)

        # Transform into camera frame
        obj1_cam = self._world_to_camera_frame(obj1_world)
        obj2_cam = self._world_to_camera_frame(obj2_world)

        # Relative vector and dominant direction
        relative_vector = obj1_cam - obj2_cam

        direction, confidence = self._get_direction(
            relative_vector,
            obj1_name=obj1,
            obj2_name=obj2,
            obj1_cam=obj1_cam,
            obj2_cam=obj2_cam,
        )

        return PositionAnswer(
            direction=direction,
            confidence=confidence,
            obj1_position=obj1_cam,
            obj2_position=obj2_cam,
            vector=relative_vector
        )

    def _get_scene_key(self, display_name: str) -> str:
        """Map display label back to scene key when needed."""
        # Display name already matches a scene key
        if display_name == "end_effector":
            return display_name
        if hasattr(self.scene, "keys") and display_name in self.scene.keys():
            return display_name

        # Lookup by mapping table
        for key, mapped_name in self.object_name_mapping.items():
            if mapped_name == display_name:
                return str(key)

        # Passthrough if unknown
        return display_name

    def generate_random_question(self) -> PositionQuestion:
        """Sample obj pair + random template."""
        if len(self.available_objects) < 2:
            raise ValueError("Need at least 2 objects to generate a question")

        # Two distinct objects (display names)
        obj1_display, obj2_display = random.sample(self.available_objects, 2)

        # Random template string
        template = random.choice(self.question_templates)

        # Prompt text uses display names
        question_text = template.format(obj1=obj1_display, obj2=obj2_display)

        # Ground-truth direction for debugging / training
        answer = self.answer(obj1_display, obj2_display)

        return PositionQuestion(
            question=question_text,
            obj1=obj1_display,
            obj2=obj2_display,
            direction=answer.direction
        )

    def ask_question(self, question: str = None) -> Dict:
        """
        Answer one question; if `question` is None, sample randomly.

        Args:
            question: Optional prompt text.

        Returns:
            Dict with question fields and numeric tensors serialized as lists.
        """
        if question is None:
            # Random QA pair
            q = self.generate_random_question()
            answer = self.answer(q.obj1, q.obj2)
        else:
            # Lightweight parsing for fixed English templates (extend as needed)
            q = self._parse_question(question)
            answer = self.answer(q.obj1, q.obj2)

        # Natural-language answer string
        direction_names = {
            Direction.UP: 'above',
            Direction.DOWN: 'below',
            Direction.LEFT: 'to the left of',
            Direction.RIGHT: 'to the right of',
            Direction.FRONT: 'in front of',
            Direction.BACK: 'behind',
        }

        answer_text = f"{q.obj1} is {direction_names[answer.direction]} {q.obj2}"

        return {
            'question': q.question if question is None else question,
            'obj1': q.obj1,
            'obj2': q.obj2,
            'answer_direction': answer.direction.value,
            'answer_text': answer_text,
            'confidence': float(answer.confidence),
            'obj1_position': answer.obj1_position.tolist(),
            'obj2_position': answer.obj2_position.tolist(),
            'vector': answer.vector.tolist()
        }

    def _parse_question(self, question: str) -> PositionQuestion:
        """Minimal English template parser."""
        import re

        question_lower = question.lower().strip()

        # Regex templates (English-only prompts)
        match = re.search(r'where is\s+(\w+)\s+relative to\s+(\w+)', question_lower)
        if match:
            obj1 = match.group(1)
            obj2 = match.group(2)
            return PositionQuestion(question=question, obj1=obj1, obj2=obj2)

        # Pattern 2:
        match = re.search(r'position of\s+(\w+)\s+.*?relative to\s+(\w+)', question_lower)
        if match:
            obj1 = match.group(1)
            obj2 = match.group(2)
            return PositionQuestion(question=question, obj1=obj1, obj2=obj2)

        # Pattern 3:
        match = re.search(r'where is\s+(\w+)\s+compared to\s+(\w+)', question_lower)
        if match:
            obj1 = match.group(1)
            obj2 = match.group(2)
            return PositionQuestion(question=question, obj1=obj1, obj2=obj2)

        # Pattern 4:
        match = re.search(
            r'is\s+(\w+)\s+above,\s*below,\s*left,\s*right,\s*in front of,\s*or behind\s+(\w+)\??',
            question_lower
        )
        if match:
            obj1 = match.group(1)
            obj2 = match.group(2)
            return PositionQuestion(question=question, obj1=obj1, obj2=obj2)

        # Parser failure
        raise ValueError(f"Cannot parse question: {question}")

    def get_multiple_choice_options(self) -> List[str]:
        """Six verbal direction labels."""
        return [
            "above",
            "below",
            "to the left of",
            "to the right of",
            "in front of",
            "behind"
        ]

    def validate_answer(self, question: PositionQuestion,
                       predicted_direction: Direction) -> bool:
        """
        Compare predicted enum with Ground Truth.

        Args:
            question: Parsed structure containing obj ids.
            predicted_direction: Model prediction.

        Returns:
            True if directions match.
        """
        answer = self.answer(question.obj1, question.obj2)
        return answer.direction == predicted_direction


# Convenience factory
def create_position_vqa(scene, camera_name: str = "camera") -> SimplePositionVQA:
    """Build a SimplePositionVQA with default settings."""
    return SimplePositionVQA(scene, camera_name)


if __name__ == "__main__":
    # Smoke printout
    print("Simple Position VQA Module")
    print("=" * 50)
    print("This is an independent position VQA module")
    print("Supports 6 basic directions: up, down, left, right, front, back")
    print("Works in camera coordinate system")
    print("=" * 50)