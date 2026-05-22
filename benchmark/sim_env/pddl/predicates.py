"""
PDDL 谓词检查器 - 实现每个谓词的具体检查逻辑

支持相机外参转换，将世界坐标系转换为相机坐标系进行方向判断
"""

import torch
import numpy as np
from typing import Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass


@dataclass
class ObjectState:
    """物体状态信息"""
    position: torch.Tensor  # [B, 3] 世界坐标系位置
    bbox_min: Optional[torch.Tensor] = None  # [B, 3] 包围盒最小值
    bbox_max: Optional[torch.Tensor] = None  # [B, 3] 包围盒最大值
    is_held: bool = False  # 是否被抓取
    # Optional orientation as wxyz quaternion (world frame). Needed for rotation
    # predicates (RotatedClockwise / RotatedCounterclockwise).
    quaternion: Optional[torch.Tensor] = None  # [B, 4] wxyz, world frame


@dataclass
class CameraExtrinsics:
    """相机外参"""
    position: torch.Tensor  # [3] 相机位置
    quaternion: torch.Tensor  # [4] 相机朝向 (wxyz)
    rotation_matrix: Optional[torch.Tensor] = None  # [3, 3] 旋转矩阵 (可选)


class PredicateChecker:
    """
    谓词检查器 - 检查各种空间关系谓词

    支持相机外参转换，在相机坐标系中判断方���（前、后、左、右等）
    """

    def __init__(self,
                 tolerance: float = 0.05,
                 near_threshold: float = 0.15,
                 camera_extrinsics: Optional[CameraExtrinsics] = None,
                 use_camera_frame: bool = True):
        """
        Args:
            tolerance: 位置判断的容差 (米)
            near_threshold: "靠近"的阈值 (米)
            camera_extrinsics: 相机外参（用于坐标转换）
            use_camera_frame: 是否使用相机坐标系（如果 True，需要提供 camera_extrinsics）
        """
        self.tolerance = tolerance
        self.near_threshold = near_threshold
        self.use_camera_frame = use_camera_frame
        self.camera_extrinsics = camera_extrinsics

        # 如果提供了外参，预计算旋转矩阵
        if self.camera_extrinsics is not None and self.camera_extrinsics.rotation_matrix is None:
            self.camera_extrinsics.rotation_matrix = self._quaternion_to_rotation_matrix(
                self.camera_extrinsics.quaternion
            )

        # 相机坐标系中的方向向量
        # 假设相机沿 -Z 轴看，+Y 是上，+X 是右
        # front = -Z (远离相机), back = +Z (靠近相机)
        # left = -X, right = +X
        self.front_dir = torch.tensor([0, 0, -1], dtype=torch.float32)
        self.back_dir = torch.tensor([0, 0, 1], dtype=torch.float32)
        self.left_dir = torch.tensor([-1, 0, 0], dtype=torch.float32)
        self.right_dir = torch.tensor([1, 0, 0], dtype=torch.float32)

        # 对角线方向
        self.front_left_dir = (self.front_dir + self.left_dir)
        self.front_left_dir = self.front_left_dir / torch.norm(self.front_left_dir)
        self.front_right_dir = (self.front_dir + self.right_dir)
        self.front_right_dir = self.front_right_dir / torch.norm(self.front_right_dir)
        self.back_left_dir = (self.back_dir + self.left_dir)
        self.back_left_dir = self.back_left_dir / torch.norm(self.back_left_dir)
        self.back_right_dir = (self.back_dir + self.right_dir)
        self.back_right_dir = self.back_right_dir / torch.norm(self.back_right_dir)

    def _quaternion_to_rotation_matrix(self, q: torch.Tensor) -> torch.Tensor:
        """
        将四元数转换为旋转矩阵

        Args:
            q: [4] 四元数 (wxyz)

        Returns:
            [3, 3] 旋转矩阵
        """
        w, x, y, z = q[0], q[1], q[2], q[3]

        R = torch.tensor([
            [1 - 2*(y**2 + z**2), 2*(x*y - z*w),     2*(x*z + y*w)],
            [2*(x*y + z*w),     1 - 2*(x**2 + z**2), 2*(y*z - x*w)],
            [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x**2 + y**2)]
        ], dtype=torch.float32)

        return R

    def _world_to_camera_frame(self, world_pos: torch.Tensor) -> torch.Tensor:
        """
        将世界坐标系的位置转换到相机坐标系

        Args:
            world_pos: [B, 3] 世界坐标系位置

        Returns:
            [B, 3] 相机坐标系位置
        """
        if not self.use_camera_frame or self.camera_extrinsics is None:
            return world_pos

        B = world_pos.shape[0]
        device = world_pos.device

        # 获取相机外参
        cam_pos = self.camera_extrinsics.position.to(device)  # [3]
        R = self.camera_extrinsics.rotation_matrix.to(device)  # [3, 3]

        # 平移：相对于相机位置
        relative_pos = world_pos - cam_pos.view(1, -1)  # [B, 3]

        # 旋转：转换到相机坐标系
        # R_wc 是从相机到世界的旋转，世界到相机是 R_wc^T
        camera_pos = torch.matmul(relative_pos, R.T)  # [B, 3]

        return camera_pos

    def set_camera_extrinsics(self, position: Union[torch.Tensor, np.ndarray],
                             quaternion: Union[torch.Tensor, np.ndarray]):
        """
        设置相机外参

        Args:
            position: [3] 相机位置
            quaternion: [4] 相机朝向 (wxyz)
        """
        if isinstance(position, np.ndarray):
            position = torch.from_numpy(position).float()
        if isinstance(quaternion, np.ndarray):
            quaternion = torch.from_numpy(quaternion).float()

        self.camera_extrinsics = CameraExtrinsics(
            position=position,
            quaternion=quaternion
        )
        self.camera_extrinsics.rotation_matrix = self._quaternion_to_rotation_matrix(quaternion)

    def _get_object_state(self, obj_name: str, scene_objects: Dict[str, ObjectState]) -> ObjectState:
        """获取物体状态"""
        if obj_name not in scene_objects:
            raise ValueError(f"Object {obj_name} not found in scene")
        return scene_objects[obj_name]

    def _is_direction(self, obj_pos: torch.Tensor, target_pos: torch.Tensor,
                     direction: torch.Tensor) -> torch.Tensor:
        """
        检查物体是否在目标的指定方向上

        支持相机坐标系转换：先将位置转换到相机坐标系，再判断方向

        Args:
            obj_pos: [B, 3] 物体位置（世界坐标系）
            target_pos: [B, 3] 目标位置（世界坐标系）
            direction: [3] 方向向量（相机坐标系）

        Returns:
            [B] bool tensor
        """
        # 转换到相机坐标系
        obj_pos_cam = self._world_to_camera_frame(obj_pos)   # [B, 3]
        target_pos_cam = self._world_to_camera_frame(target_pos)  # [B, 3]

        # 计算差向量（相机坐标系）
        diff = obj_pos_cam - target_pos_cam  # [B, 3]
        direction = direction.to(diff.device).float()

        # 归一化
        diff_norm = torch.norm(diff, dim=-1, keepdim=True).clamp(min=1e-6)
        diff_normalized = diff / diff_norm

        # 计算方向相似度 (点积)
        dot_product = torch.sum(diff_normalized * direction.view(1, -1), dim=-1)

        # 如果点积 > 0.5 (约60度范围内)，认为在该方向
        return dot_product > 0.5

    def check_holding(self, obj_name: str, scene_objects: Dict[str, ObjectState],
                     robot_state: Optional[Dict] = None) -> bool:
        """检查机器人是否抓着物体"""
        obj_state = self._get_object_state(obj_name, scene_objects)
        return obj_state.is_held

    def check_gripper_closed(self, robot_state: Dict) -> bool:
        """检查夹爪是否闭合"""
        gripper_pos = robot_state.get('gripper_pos', 1.0)
        return gripper_pos < 0.02  # 假设闭合时小于 0.02

    def check_in_front_of(self, obj_name: str, target_name: str,
                         scene_objects: Dict[str, ObjectState],
                         reference_frame: str = 'camera') -> torch.Tensor:
        """检查物体是否在目标前方"""
        obj_state = self._get_object_state(obj_name, scene_objects)
        target_state = self._get_object_state(target_name, scene_objects)
        return self._is_direction(obj_state.position, target_state.position, self.front_dir)

    def check_behind(self, obj_name: str, target_name: str,
                    scene_objects: Dict[str, ObjectState]) -> torch.Tensor:
        """检查物体是否在目标后方"""
        obj_state = self._get_object_state(obj_name, scene_objects)
        target_state = self._get_object_state(target_name, scene_objects)
        return self._is_direction(obj_state.position, target_state.position, self.back_dir)

    def check_left_of(self, obj_name: str, target_name: str,
                     scene_objects: Dict[str, ObjectState]) -> torch.Tensor:
        """检查物体是否在目标左侧"""
        obj_state = self._get_object_state(obj_name, scene_objects)
        target_state = self._get_object_state(target_name, scene_objects)
        return self._is_direction(obj_state.position, target_state.position, self.left_dir)

    def check_right_of(self, obj_name: str, target_name: str,
                      scene_objects: Dict[str, ObjectState]) -> torch.Tensor:
        """检查物体是否在目标右侧"""
        obj_state = self._get_object_state(obj_name, scene_objects)
        target_state = self._get_object_state(target_name, scene_objects)
        return self._is_direction(obj_state.position, target_state.position, self.right_dir)

    def check_front_left_of(self, obj_name: str, target_name: str,
                           scene_objects: Dict[str, ObjectState]) -> torch.Tensor:
        """检查物体是否在目标左前方（对角线方向）"""
        obj_state = self._get_object_state(obj_name, scene_objects)
        target_state = self._get_object_state(target_name, scene_objects)
        return self._is_direction(obj_state.position, target_state.position, self.front_left_dir)

    def check_front_right_of(self, obj_name: str, target_name: str,
                            scene_objects: Dict[str, ObjectState]) -> torch.Tensor:
        """检查物体是否在目标右前方（对角线方向）"""
        obj_state = self._get_object_state(obj_name, scene_objects)
        target_state = self._get_object_state(target_name, scene_objects)
        return self._is_direction(obj_state.position, target_state.position, self.front_right_dir)

    def check_back_left_of(self, obj_name: str, target_name: str,
                          scene_objects: Dict[str, ObjectState]) -> torch.Tensor:
        """检查物体是否在目标左后方（对角线方向）"""
        obj_state = self._get_object_state(obj_name, scene_objects)
        target_state = self._get_object_state(target_name, scene_objects)
        return self._is_direction(obj_state.position, target_state.position, self.back_left_dir)

    def check_back_right_of(self, obj_name: str, target_name: str,
                           scene_objects: Dict[str, ObjectState]) -> torch.Tensor:
        """检查物体是否在目标右后方（对角线方向）"""
        obj_state = self._get_object_state(obj_name, scene_objects)
        target_state = self._get_object_state(target_name, scene_objects)
        return self._is_direction(obj_state.position, target_state.position, self.back_right_dir)

    def check_near(self, obj_name: str, target_name: str,
                  scene_objects: Dict[str, ObjectState]) -> torch.Tensor:
        """检查物体是否靠近目标"""
        obj_state = self._get_object_state(obj_name, scene_objects)
        target_state = self._get_object_state(target_name, scene_objects)
        distance = torch.norm(obj_state.position - target_state.position, dim=-1)
        return distance < self.near_threshold

    def check_far_from(self, obj_name: str, target_name: str,
                      scene_objects: Dict[str, ObjectState],
                      initial_distance: Optional[float] = None) -> torch.Tensor:
        """
        检查物体是否远离目标

        Args:
            initial_distance: 如果提供，检查是否比初始距离更远
        """
        obj_state = self._get_object_state(obj_name, scene_objects)
        target_state = self._get_object_state(target_name, scene_objects)
        distance = torch.norm(obj_state.position - target_state.position, dim=-1)

        if initial_distance is not None:
            return distance > (initial_distance + self.tolerance)
        else:
            # 默认：距离大于 near_threshold 就算"远"
            return distance > (self.near_threshold * 2)

    def check_closer_to(self, obj_name: str, target_name: str,
                       scene_objects: Dict[str, ObjectState],
                       initial_distance: float) -> torch.Tensor:
        """检查物体是否比初始位置更靠近目标"""
        obj_state = self._get_object_state(obj_name, scene_objects)
        target_state = self._get_object_state(target_name, scene_objects)
        current_distance = torch.norm(obj_state.position - target_state.position, dim=-1)
        return current_distance < (initial_distance - self.tolerance)

    def check_between(self, obj_name: str, obj1_name: str, obj2_name: str,
                     scene_objects: Dict[str, ObjectState]) -> torch.Tensor:
        """
        检查物体是否在两个物体之间

        算法：检查物体是否位于以 obj1 和 obj2 为端点的线段附近
        """
        obj_state = self._get_object_state(obj_name, scene_objects)
        obj1_state = self._get_object_state(obj1_name, scene_objects)
        obj2_state = self._get_object_state(obj2_name, scene_objects)

        # 计算到线段的距离
        # 线段向量
        seg_vec = obj2_state.position - obj1_state.position  # [B, 3]
        # 物体到 obj1 的向量
        obj_vec = obj_state.position - obj1_state.position  # [B, 3]

        seg_len = torch.norm(seg_vec, dim=-1, keepdim=True).clamp(min=1e-6)
        seg_unit = seg_vec / seg_len

        # 投影长度
        proj_len = torch.sum(obj_vec * seg_unit, dim=-1, keepdim=True)

        # 投影点
        proj_point = obj1_state.position + proj_len * seg_unit

        # 检查投影点是否在线段上
        on_segment = (proj_len >= 0) & (proj_len <= seg_len.squeeze(-1))

        # 到投影点的距离
        dist_to_line = torch.norm(obj_state.position - proj_point, dim=-1)

        # 在线段上且距离小于阈值
        return on_segment & (dist_to_line < self.near_threshold)

    def check_on_top_of(self, obj_name: str, target_name: str,
                       scene_objects: Dict[str, ObjectState]) -> torch.Tensor:
        """
        检查物体是否在目标上面

        简化版：只检查物体在目标正上方且高度更高
        """
        obj_state = self._get_object_state(obj_name, scene_objects)
        target_state = self._get_object_state(target_name, scene_objects)

        # 水平距离
        horizontal_dist = torch.norm(
            obj_state.position[:, :2] - target_state.position[:, :2], dim=-1
        )

        # 高度差 (物体应该更高)
        height_diff = obj_state.position[:, 2] - target_state.position[:, 2]

        # 水平距离小且高度更高
        return (horizontal_dist < self.tolerance) & (height_diff > 0)

    # ─────────────────────── Rotation predicates ─────────────────────────
    def _yaw_about_camera_z_deg(self, quat_wxyz: torch.Tensor) -> torch.Tensor:
        """Compute object's yaw angle about the camera's image-plane axis (camera-z).
        Given an object's world-frame wxyz quaternion, return the in-image rotation
        angle in degrees. Sign convention: positive = counter-clockwise in image.

        If camera_extrinsics is None, falls back to world-z yaw.
        """
        q = quat_wxyz
        if q.dim() == 1:
            q = q.unsqueeze(0)
        # Convert wxyz quat to 3x3 rotation matrix (world frame, R_wo: object → world)
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        B = q.shape[0]
        R = torch.stack([
            1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y),
            2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x),
            2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y),
        ], dim=-1).reshape(B, 3, 3).to(q.device)

        # Project the object's local-x axis into the world, then into the camera frame,
        # then look at its (x_img, y_img) components → yaw in image plane.
        obj_x_world = R[:, :, 0]  # [B, 3]
        if self.use_camera_frame and self.camera_extrinsics is not None:
            R_cam_from_world = self.camera_extrinsics.rotation_matrix.to(q.device).T  # world→cam
            obj_x_cam = obj_x_world @ R_cam_from_world.T  # apply rotation
        else:
            obj_x_cam = obj_x_world  # fall back to world frame
        # Image-plane angle of the object's local-x axis as the viewer sees it.
        # OpenCV camera frame: +x_cam = image right, +y_cam = image DOWN.
        # We want the angle of the projected axis with the convention
        # "viewer-CCW is positive" — i.e., right→up→left→down. That means we
        # compute atan2 using (-y_cam) so up is positive.
        yaw_rad = torch.atan2(-obj_x_cam[:, 1], obj_x_cam[:, 0])
        return torch.rad2deg(yaw_rad)

    def check_rotated_clockwise(self, obj_name: str,
                                scene_objects: Dict[str, ObjectState],
                                initial_quat: Optional[torch.Tensor] = None,
                                min_angle_deg: float = 30.0) -> torch.Tensor:
        """True if obj has rotated CLOCKWISE in the image plane by ≥ min_angle_deg
        compared to its initial orientation. initial_quat (wxyz) must be supplied
        (typically captured at episode start)."""
        obj_state = self._get_object_state(obj_name, scene_objects)
        if obj_state.quaternion is None or initial_quat is None:
            return torch.zeros(1, dtype=torch.bool, device=obj_state.position.device)
        yaw_now = self._yaw_about_camera_z_deg(obj_state.quaternion)
        yaw_0 = self._yaw_about_camera_z_deg(initial_quat)
        delta = yaw_now - yaw_0
        # Normalize to (-180, 180]
        delta = ((delta + 180.0) % 360.0) - 180.0
        # CW in image = negative yaw delta (with our +CCW convention)
        return delta <= -min_angle_deg

    def check_rotated_counterclockwise(self, obj_name: str,
                                        scene_objects: Dict[str, ObjectState],
                                        initial_quat: Optional[torch.Tensor] = None,
                                        min_angle_deg: float = 30.0) -> torch.Tensor:
        """True if obj has rotated COUNTERCLOCKWISE in image plane by ≥ min_angle_deg."""
        obj_state = self._get_object_state(obj_name, scene_objects)
        if obj_state.quaternion is None or initial_quat is None:
            return torch.zeros(1, dtype=torch.bool, device=obj_state.position.device)
        yaw_now = self._yaw_about_camera_z_deg(obj_state.quaternion)
        yaw_0 = self._yaw_about_camera_z_deg(initial_quat)
        delta = yaw_now - yaw_0
        delta = ((delta + 180.0) % 360.0) - 180.0
        return delta >= min_angle_deg

    def check_on_table(self, obj_name: str, scene_objects: Dict[str, ObjectState],
                      table_height: float = 0.0) -> torch.Tensor:
        """检查物体是否在桌面上"""
        obj_state = self._get_object_state(obj_name, scene_objects)
        # 高度接近桌面高度
        height_diff = torch.abs(obj_state.position[:, 2] - table_height)
        return height_diff < self.tolerance


def _prim_quat_wxyz(prim) -> Optional[torch.Tensor]:
    """Try to extract a [B, 4] wxyz quaternion from an Isaac Lab prim. Returns
    None if the field isn't available — rotation predicates simply won't fire
    for that object."""
    data = getattr(prim, "data", None)
    if data is None:
        return None
    # Isaac Lab's RigidObjectData typically exposes root_quat_w as (w, x, y, z)
    for attr in ("root_quat_w", "root_state_w"):
        v = getattr(data, attr, None)
        if v is None:
            continue
        if attr == "root_state_w":
            # root_state_w is [B, 13]: pos(3), quat(4), lin_vel(3), ang_vel(3) — quat starts at index 3
            return v[:, 3:7]
        return v[:, :4]
    return None


def create_scene_objects_from_sim(sim) -> Dict[str, ObjectState]:
    """
    从仿真场景创建物体状态字典

    Args:
        sim: BaseSimulator 实例

    Returns:
        Dict[str, ObjectState]: 物体名称到状态的映射
    """
    scene_objects = {}

    # 获取主物体
    if hasattr(sim, 'object_prim'):
        obj_pos = sim.object_prim.data.root_com_pos_w[:, :3]  # [B, 3]
        obj_quat = _prim_quat_wxyz(sim.object_prim)
        scene_objects['object_00'] = ObjectState(position=obj_pos, quaternion=obj_quat)

    # 获取其他物体
    if hasattr(sim, 'other_object_prims'):
        for i, prim in enumerate(sim.other_object_prims):
            obj_pos = prim.data.root_com_pos_w[:, :3]  # [B, 3]
            obj_quat = _prim_quat_wxyz(prim)
            scene_objects[f'object_{i+1:02d}'] = ObjectState(position=obj_pos, quaternion=obj_quat)

    # 获取桌面中心 (作为参考)
    if hasattr(sim, 'background_prim'):
        table_pos = sim.background_prim.data.root_com_pos_w[:, :3]  # [B, 3]
        scene_objects['table_center'] = ObjectState(position=table_pos)

    return scene_objects
