"""
IsaacLab 集成工具 - 连接 PDDL 系统与 IsaacLab 场景

提供从 IsaacLab 场景自动提取物体信息的功能
"""

import torch
from typing import Dict, List, Optional, Union
from dataclasses import dataclass

from isaaclab.sim import SimulationContext
from isaaclab.scene import InteractiveScene
from isaaclab.assets import RigidObject

from .predicates import ObjectState


@dataclass
class IsaacLabObjectMapping:
    """IsaacLab 物体映射配置"""
    pddl_name: str          # PDDL 中的名称
    scene_key: str          # IsaacLab scene 中的 key
    object_type: str        # 'manipulated', 'target', 'table', 'other'


class IsaacLabPDDLBridge:
    """
    IsaacLab 与 PDDL 系统的桥梁

    负责在 IsaacLab 场景和 PDDL 系统之间建立映射和转换
    """

    def __init__(self, scene: InteractiveScene):
        """
        Args:
            scene: IsaacLab InteractiveScene 实例
        """
        self.scene = scene
        self.object_mappings: Dict[str, IsaacLabObjectMapping] = {}

        # ��动发现场景中的物体
        self._auto_discover_objects()

    def _auto_discover_objects(self):
        """自动发现场景中的物体"""
        for key, asset in self.scene.items():
            # 检查是否是 RigidObject
            if hasattr(asset, 'data') and hasattr(asset.data, 'root_state_w'):
                # 根据命名规则确定类型
                obj_type = self._infer_object_type(key)
                pddl_name = self._key_to_pddl_name(key, obj_type)

                self.object_mappings[pddl_name] = IsaacLabObjectMapping(
                    pddl_name=pddl_name,
                    scene_key=key,
                    object_type=obj_type
                )

    def _infer_object_type(self, key: str) -> str:
        """根据 key 推断物体类型"""
        key_lower = key.lower()

        if 'background' in key_lower or 'table' in key_lower or 'ground' in key_lower:
            return 'table'
        elif 'object_00' in key_lower:
            return 'manipulated'
        elif 'object' in key_lower:
            return 'other'
        else:
            # 其他物体默认作为 target
            return 'target'

    def _key_to_pddl_name(self, key: str, obj_type: str) -> str:
        """将 IsaacLab scene key 转换为 PDDL 名称"""
        # 如果已经是 object_XX 格式，保持不变
        if 'object_' in key and key.replace('object_', '').replace('_', '').isdigit():
            return key

        # 其他物体，生成标准名称
        key_clean = key.lower().replace(' ', '_')
        return f"{key_clean}_01"

    def add_object_mapping(self, pddl_name: str, scene_key: str, object_type: str = 'other'):
        """手动添加物体映射"""
        self.object_mappings[pddl_name] = IsaacLabObjectMapping(
            pddl_name=pddl_name,
            scene_key=scene_key,
            object_type=object_type
        )

    def get_scene_object(self, pddl_name: str) -> Optional[RigidObject]:
        """根据 PDDL 名称获取 IsaacLab 物体"""
        if pddl_name not in self.object_mappings:
            return None

        mapping = self.object_mappings[pddl_name]
        return self.scene.get(mapping.scene_key, None)

    def create_scene_objects(self) -> Dict[str, ObjectState]:
        """
        从 IsaacLab 场景创建 PDDL 系统使用的物体状态字典

        Returns:
            Dict[str, ObjectState]: PDDL 名称到物体状态的映射
        """
        scene_objects = {}

        for pddl_name, mapping in self.object_mappings.items():
            asset = self.scene.get(mapping.scene_key)
            if asset is None:
                continue

            # 获取物体位置
            if hasattr(asset.data, 'root_com_pos_w'):
                position = asset.data.root_com_pos_w[:, :3]  # [B, 3]
            elif hasattr(asset.data, 'root_state_w'):
                position = asset.data.root_state_w[:, :3]   # [B, 3]
            else:
                continue

            # 创建 ObjectState
            scene_objects[pddl_name] = ObjectState(position=position)

        return scene_objects

    def get_manipulated_object(self) -> Optional[str]:
        """获取被操作物体的 PDDL 名称"""
        for pddl_name, mapping in self.object_mappings.items():
            if mapping.object_type == 'manipulated':
                return pddl_name
        return None

    def get_target_objects(self) -> List[str]:
        """获取所有目标物体的 PDDL 名称"""
        return [
            pddl_name for pddl_name, mapping in self.object_mappings.items()
            if mapping.object_type == 'target'
        ]

    def print_mapping(self):
        """打印当前映射关系"""
        print("=== IsaacLab to PDDL Object Mapping ===")
        for pddl_name, mapping in self.object_mappings.items():
            print(f"  {pddl_name:20s} <- {mapping.scene_key:20s} ({mapping.object_type})")
        print("=" * 50)


def create_scene_objects_from_isaaclab(scene: InteractiveScene,
                                       custom_mappings: Optional[Dict[str, str]] = None
                                       ) -> Dict[str, ObjectState]:
    """
    便捷函数：从 IsaacLab 场景直接创建物体状态字典

    Args:
        scene: IsaacLab InteractiveScene
        custom_mappings: 自定义映射 {pddl_name: scene_key}

    Returns:
        Dict[str, ObjectState]
    """
    bridge = IsaacLabPDDLBridge(scene)

    # 添加自定义映射
    if custom_mappings:
        for pddl_name, scene_key in custom_mappings.items():
            obj_type = 'target' if scene_key not in ['background', 'table'] else 'table'
            bridge.add_object_mapping(pddl_name, scene_key, obj_type)

    return bridge.create_scene_objects()


# 兼容旧代码的别名
def create_scene_objects_from_sim(sim) -> Dict[str, ObjectState]:
    """
    从仿真器创建物体状态字典 (兼容旧代码)

    自动检测是 IsaacLab 场景还是 BaseSimulator
    """
    # 检查是否是 IsaacLab scene
    if hasattr(sim, 'scene_registry') or hasattr(sim, '_all_assets'):
        return create_scene_objects_from_isaaclab(sim)

    # 否则使用旧逻辑 (BaseSimulator)
    scene_objects = {}

    if hasattr(sim, 'object_prim'):
        obj_pos = sim.object_prim.data.root_com_pos_w[:, :3]
        scene_objects['object_00'] = ObjectState(position=obj_pos)

    if hasattr(sim, 'other_object_prims'):
        for i, prim in enumerate(sim.other_object_prims):
            obj_pos = prim.data.root_com_pos_w[:, :3]
            scene_objects[f'object_{i+1:02d}'] = ObjectState(position=obj_pos)

    if hasattr(sim, 'background_prim'):
        table_pos = sim.background_prim.data.root_com_pos_w[:, :3]
        scene_objects['table_center'] = ObjectState(position=table_pos)

    return scene_objects
