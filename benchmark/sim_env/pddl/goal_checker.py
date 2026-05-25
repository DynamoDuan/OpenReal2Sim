"""
PDDL 目标检查器 - 在运行时检查 PDDL 目标是否满足
"""

import torch
import numpy as np
from typing import Dict, Any, Optional, Union
from dataclasses import dataclass

from .parser import PDDLProblem, PDDLGoal
from .predicates import PredicateChecker, ObjectState, create_scene_objects_from_sim


@dataclass
class GoalCheckResult:
    """目标检查结果"""
    success: bool
    details: Dict[str, bool]  # 每个子谓词的检查结果
    message: str = ""


class PDDLGoalChecker:
    """
    PDDL 目标检查器

    用法:
        checker = PDDLGoalChecker(problem)
        checker.set_camera_extrinsics(position, quaternion)  # 设置相机外参
        result = checker.check_goal(scene_objects, robot_state)
    """

    def __init__(self, problem: PDDLProblem,
                 tolerance: float = 0.05,
                 near_threshold: float = 0.15,
                 use_camera_frame: bool = True):
        """
        Args:
            problem: PDDL 问题定义
            tolerance: 位置判断容差 (米)
            near_threshold: "靠近"阈值 (米)
            use_camera_frame: 是否使用相机坐标系（需要相机外参）
        """
        self.problem = problem
        self.predicate_checker = PredicateChecker(
            tolerance=tolerance,
            near_threshold=near_threshold,
            use_camera_frame=use_camera_frame
        )
        self.tolerance = tolerance
        self.near_threshold = near_threshold

        # 初始距离 (用于 CloserTo/FarFrom)
        self.initial_distances: Dict[tuple, float] = {}

        # Initial orientation per object (用于 RotatedClockwise/CounterClockwise)
        # Captured at episode start via set_initial_quaternions(scene_objects).
        self.initial_quaternions: Dict[str, torch.Tensor] = {}

    def set_camera_extrinsics(self, position: Union[torch.Tensor, np.ndarray],
                             quaternion: Union[torch.Tensor, np.ndarray]):
        """
        设置相机外参（用于坐标转换）

        Args:
            position: [3] 相机位置（世界坐标系）
            quaternion: [4] 相机朝向四元数 (wxyz)
        """
        self.predicate_checker.set_camera_extrinsics(position, quaternion)

    def get_camera_extrinsics_from_sim(self, sim):
        """
        从仿真器自动提取相机外参

        Args:
            sim: BaseSimulator 或 IsaacLab scene
        """
        # 尝试从 IsaacLab camera 获取
        if hasattr(sim, 'camera'):
            camera = sim.camera
            if hasattr(camera.data, 'pos_w'):
                position = camera.data.pos_w[0].cpu()  # [3]
            elif hasattr(camera.data, 'position_w'):
                position = camera.data.position_w[0].cpu()
            else:
                return False

            if hasattr(camera.data, 'quat_w_ros'):
                quaternion = camera.data.quat_w_ros[0].cpu()  # [4] wxyz
            elif hasattr(camera.data, 'orientation_w'):
                quaternion = camera.data.orientation_w[0].cpu()
            else:
                return False

            self.set_camera_extrinsics(position, quaternion)
            return True

        return False

    def set_initial_quaternions(self, scene_objects: Dict[str, ObjectState]):
        """Snapshot each object's wxyz quaternion at episode start. Required for
        RotatedClockwise / RotatedCounterclockwise predicates."""
        self.initial_quaternions = {}
        for name, st in scene_objects.items():
            if st.quaternion is not None:
                self.initial_quaternions[name] = st.quaternion.detach().clone()

    def set_initial_distances(self, scene_objects: Dict[str, ObjectState]):
        """
        设置初始距离 (在任务开始时调用)

        Args:
            scene_objects: 物体状态字典
        """
        self.initial_distances = {}

        # 计算所有物体对之间的距离
        obj_names = list(scene_objects.keys())
        for i, obj1 in enumerate(obj_names):
            for obj2 in obj_names[i+1:]:
                pos1 = scene_objects[obj1].position
                pos2 = scene_objects[obj2].position
                dist = torch.norm(pos1 - pos2, dim=-1, keepdim=True)
                # 取第一个环境的距离
                self.initial_distances[(obj1, obj2)] = dist[0].item()
                self.initial_distances[(obj2, obj1)] = dist[0].item()

    def check_goal(self, scene_objects: Dict[str, ObjectState],
                   robot_state: Optional[Dict] = None,
                   env_idx: int = 0) -> GoalCheckResult:
        """
        检查目标是否满足

        Args:
            scene_objects: 物体状态字典
            robot_state: 机器人状态 (包含 gripper_pos 等)
            env_idx: 环境索引 (默认 0)

        Returns:
            GoalCheckResult
        """
        if self.problem.goal is None:
            return GoalCheckResult(success=True, details={}, message="No goal defined")

        result = self._check_goal_node(
            self.problem.goal,
            scene_objects,
            robot_state,
            env_idx
        )

        return result

    def _check_goal_node(self, goal: PDDLGoal,
                        scene_objects: Dict[str, ObjectState],
                        robot_state: Optional[Dict],
                        env_idx: int) -> GoalCheckResult:
        """递归检查目标节点"""
        if goal.type == 'atom':
            return self._check_atom(goal, scene_objects, robot_state, env_idx)

        elif goal.type == 'and':
            details = {}
            messages = []
            all_success = True

            for subgoal in goal.subgoals:
                result = self._check_goal_node(subgoal, scene_objects, robot_state, env_idx)
                details[subgoal.predicate or f"subgoal_{len(details)}"] = result.success
                messages.append(result.message or str(subgoal))
                if not result.success:
                    all_success = False

            return GoalCheckResult(
                success=all_success,
                details=details,
                message=f"AND: {', '.join(messages)}"
            )

        elif goal.type == 'or':
            details = {}
            messages = []
            any_success = False

            for subgoal in goal.subgoals:
                result = self._check_goal_node(subgoal, scene_objects, robot_state, env_idx)
                details[subgoal.predicate or f"subgoal_{len(details)}"] = result.success
                messages.append(result.message or str(subgoal))
                if result.success:
                    any_success = True

            return GoalCheckResult(
                success=any_success,
                details=details,
                message=f"OR: {', '.join(messages)}"
            )

        elif goal.type == 'not':
            if not goal.subgoals:
                return GoalCheckResult(success=False, details={}, message="NOT: empty subgoal")

            result = self._check_goal_node(goal.subgoals[0], scene_objects, robot_state, env_idx)
            return GoalCheckResult(
                success=not result.success,
                details={'negated': result.success},
                message=f"NOT: {result.message}"
            )

        elif goal.type == 'forall':
            # forall 暂不实现
            return GoalCheckResult(
                success=True,
                details={},
                message="FORALL: not implemented, assuming success"
            )

        else:
            return GoalCheckResult(
                success=False,
                details={},
                message=f"Unknown goal type: {goal.type}"
            )

    def _check_atom(self, goal: PDDLGoal,
                   scene_objects: Dict[str, ObjectState],
                   robot_state: Optional[Dict],
                   env_idx: int) -> GoalCheckResult:
        """检查原子谓词"""
        predicate = goal.predicate
        args = goal.arguments

        if not args:
            return GoalCheckResult(
                success=False,
                details={},
                message=f"Empty arguments for predicate: {predicate}"
            )

        # 处理不同谓词
        try:
            if predicate == 'Holding':
                obj_name = args[0]
                success = self.predicate_checker.check_holding(obj_name, scene_objects, robot_state)
                return GoalCheckResult(
                    success=success,
                    details={predicate: success},
                    message=f"Holding({obj_name}): {success}"
                )

            elif predicate == 'GripperClosed':
                if robot_state is None:
                    return GoalCheckResult(
                        success=False,
                        details={predicate: False},
                        message="GripperClosed: no robot state"
                    )
                success = self.predicate_checker.check_gripper_closed(robot_state)
                return GoalCheckResult(
                    success=success,
                    details={predicate: success},
                    message=f"GripperClosed: {success}"
                )

            elif predicate == 'InFrontOf':
                obj_name, target_name = args[0], args[1]
                success_tensor = self.predicate_checker.check_in_front_of(
                    obj_name, target_name, scene_objects
                )
                success = bool(success_tensor[env_idx] if env_idx < len(success_tensor) else success_tensor[0])
                return GoalCheckResult(
                    success=success,
                    details={predicate: success},
                    message=f"InFrontOf({obj_name}, {target_name}): {success}"
                )

            elif predicate == 'Behind':
                obj_name, target_name = args[0], args[1]
                success_tensor = self.predicate_checker.check_behind(
                    obj_name, target_name, scene_objects
                )
                success = bool(success_tensor[env_idx] if env_idx < len(success_tensor) else success_tensor[0])
                return GoalCheckResult(
                    success=success,
                    details={predicate: success},
                    message=f"Behind({obj_name}, {target_name}): {success}"
                )

            elif predicate == 'LeftOf':
                obj_name, target_name = args[0], args[1]
                success_tensor = self.predicate_checker.check_left_of(
                    obj_name, target_name, scene_objects
                )
                success = bool(success_tensor[env_idx] if env_idx < len(success_tensor) else success_tensor[0])
                return GoalCheckResult(
                    success=success,
                    details={predicate: success},
                    message=f"LeftOf({obj_name}, {target_name}): {success}"
                )

            elif predicate == 'RightOf':
                obj_name, target_name = args[0], args[1]
                success_tensor = self.predicate_checker.check_right_of(
                    obj_name, target_name, scene_objects
                )
                success = bool(success_tensor[env_idx] if env_idx < len(success_tensor) else success_tensor[0])
                return GoalCheckResult(
                    success=success,
                    details={predicate: success},
                    message=f"RightOf({obj_name}, {target_name}): {success}"
                )

            elif predicate == 'FrontLeftOf':
                obj_name, target_name = args[0], args[1]
                success_tensor = self.predicate_checker.check_front_left_of(
                    obj_name, target_name, scene_objects
                )
                success = bool(success_tensor[env_idx] if env_idx < len(success_tensor) else success_tensor[0])
                return GoalCheckResult(
                    success=success,
                    details={predicate: success},
                    message=f"FrontLeftOf({obj_name}, {target_name}): {success}"
                )

            elif predicate == 'FrontRightOf':
                obj_name, target_name = args[0], args[1]
                success_tensor = self.predicate_checker.check_front_right_of(
                    obj_name, target_name, scene_objects
                )
                success = bool(success_tensor[env_idx] if env_idx < len(success_tensor) else success_tensor[0])
                return GoalCheckResult(
                    success=success,
                    details={predicate: success},
                    message=f"FrontRightOf({obj_name}, {target_name}): {success}"
                )

            elif predicate == 'BackLeftOf':
                obj_name, target_name = args[0], args[1]
                success_tensor = self.predicate_checker.check_back_left_of(
                    obj_name, target_name, scene_objects
                )
                success = bool(success_tensor[env_idx] if env_idx < len(success_tensor) else success_tensor[0])
                return GoalCheckResult(
                    success=success,
                    details={predicate: success},
                    message=f"BackLeftOf({obj_name}, {target_name}): {success}"
                )

            elif predicate == 'BackRightOf':
                obj_name, target_name = args[0], args[1]
                success_tensor = self.predicate_checker.check_back_right_of(
                    obj_name, target_name, scene_objects
                )
                success = bool(success_tensor[env_idx] if env_idx < len(success_tensor) else success_tensor[0])
                return GoalCheckResult(
                    success=success,
                    details={predicate: success},
                    message=f"BackRightOf({obj_name}, {target_name}): {success}"
                )

            elif predicate == 'Near':
                obj_name, target_name = args[0], args[1]
                success_tensor = self.predicate_checker.check_near(
                    obj_name, target_name, scene_objects
                )
                success = bool(success_tensor[env_idx] if env_idx < len(success_tensor) else success_tensor[0])
                return GoalCheckResult(
                    success=success,
                    details={predicate: success},
                    message=f"Near({obj_name}, {target_name}): {success}"
                )

            elif predicate == 'FarFrom':
                obj_name, target_name = args[0], args[1]
                # 尝试获取初始距离
                initial_dist = self.initial_distances.get((obj_name, target_name))
                success_tensor = self.predicate_checker.check_far_from(
                    obj_name, target_name, scene_objects, initial_dist
                )
                success = bool(success_tensor[env_idx] if env_idx < len(success_tensor) else success_tensor[0])
                return GoalCheckResult(
                    success=success,
                    details={predicate: success},
                    message=f"FarFrom({obj_name}, {target_name}): {success}"
                )

            elif predicate == 'CloserTo':
                obj_name, target_name = args[0], args[1]
                # 获取初始距离
                initial_dist = self.initial_distances.get((obj_name, target_name))
                if initial_dist is None:
                    return GoalCheckResult(
                        success=False,
                        details={predicate: False},
                        message=f"CloserTo({obj_name}, {target_name}): no initial distance"
                    )
                success_tensor = self.predicate_checker.check_closer_to(
                    obj_name, target_name, scene_objects, initial_dist
                )
                success = bool(success_tensor[env_idx] if env_idx < len(success_tensor) else success_tensor[0])
                return GoalCheckResult(
                    success=success,
                    details={predicate: success},
                    message=f"CloserTo({obj_name}, {target_name}): {success}"
                )

            elif predicate == 'Between':
                obj_name, obj1_name, obj2_name = args[0], args[1], args[2]
                success_tensor = self.predicate_checker.check_between(
                    obj_name, obj1_name, obj2_name, scene_objects
                )
                success = bool(success_tensor[env_idx] if env_idx < len(success_tensor) else success_tensor[0])
                return GoalCheckResult(
                    success=success,
                    details={predicate: success},
                    message=f"Between({obj_name}, {obj1_name}, {obj2_name}): {success}"
                )

            elif predicate == 'OnTopOf':
                obj_name, target_name = args[0], args[1]
                success_tensor = self.predicate_checker.check_on_top_of(
                    obj_name, target_name, scene_objects
                )
                success = bool(success_tensor[env_idx] if env_idx < len(success_tensor) else success_tensor[0])
                return GoalCheckResult(
                    success=success,
                    details={predicate: success},
                    message=f"OnTopOf({obj_name}, {target_name}): {success}"
                )

            elif predicate == 'OnTable':
                obj_name = args[0]
                success_tensor = self.predicate_checker.check_on_table(obj_name, scene_objects)
                success = bool(success_tensor[env_idx] if env_idx < len(success_tensor) else success_tensor[0])
                return GoalCheckResult(
                    success=success,
                    details={predicate: success},
                    message=f"OnTable({obj_name}): {success}"
                )

            elif predicate == 'RotatedClockwise':
                obj_name = args[0]
                init_q = self.initial_quaternions.get(obj_name) if hasattr(self, 'initial_quaternions') else None
                success_tensor = self.predicate_checker.check_rotated_clockwise(
                    obj_name, scene_objects, initial_quat=init_q
                )
                success = bool(success_tensor[env_idx] if env_idx < len(success_tensor) else success_tensor[0])
                return GoalCheckResult(
                    success=success,
                    details={predicate: success},
                    message=f"RotatedClockwise({obj_name}): {success}"
                )

            elif predicate == 'RotatedCounterclockwise':
                obj_name = args[0]
                init_q = self.initial_quaternions.get(obj_name) if hasattr(self, 'initial_quaternions') else None
                success_tensor = self.predicate_checker.check_rotated_counterclockwise(
                    obj_name, scene_objects, initial_quat=init_q
                )
                success = bool(success_tensor[env_idx] if env_idx < len(success_tensor) else success_tensor[0])
                return GoalCheckResult(
                    success=success,
                    details={predicate: success},
                    message=f"RotatedCounterclockwise({obj_name}): {success}"
                )

            elif predicate == 'PickedAndPlaced':
                # Object was picked up and placed at the goal position.
                # Primary criterion: gripper is open (object was released).
                # Secondary: object not held (not floating mid-air being gripped).
                # We do NOT require Z≈0 because table heights vary across scenes.
                obj_name = args[0] if args else 'object_00'
                gripper_open = not robot_state.get('gripper_closed', True)
                # Optionally check the object is not currently held
                not_holding = not self.predicate_checker.check_holding(
                    obj_name, scene_objects, robot_state
                ) if robot_state else True
                success = gripper_open and not_holding
                return GoalCheckResult(
                    success=success,
                    details={predicate: success},
                    message=f"PickedAndPlaced({obj_name}): gripper_open={gripper_open}, not_holding={not_holding}"
                )

            else:
                return GoalCheckResult(
                    success=False,
                    details={predicate: False},
                    message=f"Unknown predicate: {predicate}"
                )

        except (KeyError, ValueError, IndexError) as e:
            return GoalCheckResult(
                success=False,
                details={predicate: False},
                message=f"Error checking {predicate}: {str(e)}"
            )


class SimulatorGoalChecker(PDDLGoalChecker):
    """
    集成到 BaseSimulator 的目标检查器

    用法:
        checker = SimulatorGoalChecker.from_problem_file(problem_path)
        checker.initialize_from_sim(sim)  # 设置初始距离
        result = checker.check_from_sim(sim)  # 检查目标
    """

    @classmethod
    def from_problem_file(cls, problem_path: str,
                         tolerance: float = 0.05,
                         near_threshold: float = 0.15) -> 'SimulatorGoalChecker':
        """从 problem 文件创建检查器"""
        from .parser import PDDLParser
        parser = PDDLParser()
        problem = parser.parse_problem(problem_path)
        return cls(problem, tolerance, near_threshold)

    def initialize_from_sim(self, sim):
        """
        从仿真器初始化

        1. 提取相机外参并设置
        2. 设置初始距离
        """
        # 自动提取相机外参
        self.get_camera_extrinsics_from_sim(sim)

        # 设置初始距离 + 初始姿态 (后者用于 Rotated{Clockwise,Counterclockwise})
        scene_objects = create_scene_objects_from_sim(sim)
        self.set_initial_distances(scene_objects)
        self.set_initial_quaternions(scene_objects)

    def check_from_sim(self, sim, env_idx: int = 0) -> GoalCheckResult:
        """从仿真器检查目标"""
        scene_objects = create_scene_objects_from_sim(sim)

        # 构建机器人状态
        robot_state = {
            'gripper_pos': sim.robot.data.joint_pos[:, sim.robot_gripper_cfg.joint_ids]
        }

        return self.check_goal(scene_objects, robot_state, env_idx)
