"""
IsaacLab 中使用 PDDL 系统的示例

展示如何在 IsaacLab 环境中集成 PDDL 任务定义和目标检查
"""

from benchmark.sim_env.pddl import (
    PDDLParser,
    SimulatorGoalChecker,
    IsaacLabPDDLBridge,
    generate_pddl_from_description
)


# ============ 示例 1: 基础用法 ============

def example_basic_usage(sim, scene):
    """
    基础用法：使用 PDDL 定义任务并在仿真中检查

    Args:
        sim: SimulationContext
        scene: InteractiveScene
    """
    # 1. 创建 PDDL problem 文件 (从任务描述)
    task_description = "picking up mouse and placing it near keyboard"
    pddl_path = generate_pddl_from_description(
        description=task_description,
        problem_name="mouse_near_keyboard"
    )
    print(f"Generated PDDL file: {pddl_path}")

    # 2. 解析 PDDL 并创建检查器
    checker = SimulatorGoalChecker.from_problem_file(str(pddl_path))

    # 3. 建立 IsaacLab 场景与 PDDL 的映射
    bridge = IsaacLabPDDLBridge(scene)
    bridge.print_mapping()

    # 如果需要自定义映射：
    # bridge.add_object_mapping("mouse_01", "object_00", "manipulated")
    # bridge.add_object_mapping("keyboard_01", "keyboard_asset", "target")

    # 4. 任务开始时初始化
    scene_objects = bridge.create_scene_objects()
    checker.set_initial_distances(scene_objects)

    # ... 执行任务 ...

    # 5. 每步检查目标是否达成
    scene_objects = bridge.create_scene_objects()
    robot_state = {
        'gripper_pos': scene['robot'].data.joint_pos[:, -2:]  # 示例
    }
    result = checker.check_goal(scene_objects, robot_state, env_idx=0)

    if result.success:
        print("Task completed! 🎉")
        print(f"Details: {result.details}")
    else:
        print(f"Task not done. {result.message}")


# ============ 示例 2: 与 BaseSimulator 集成 ============

class PDDLTaskWrapper:
    """
    将 PDDL 系统集成到 BaseSimulator 的包装类

    用法:
        wrapper = PDDLTaskWrapper.from_task_description(sim, "pick and place left")
        wrapper.initialize()
        while not wrapper.is_success():
            # 执行控制
            ...
    """

    def __init__(self, sim, problem_path: str):
        """
        Args:
            sim: BaseSimulator 实例
            problem_path: PDDL problem 文件路径
        """
        self.sim = sim
        self.checker = SimulatorGoalChecker.from_problem_file(problem_path)
        self.bridge = None
        self.initialized = False

    @classmethod
    def from_task_description(cls, sim, task_description: str, problem_name: str = None):
        """从任务描述创建"""
        pddl_path = generate_pddl_from_description(task_description, problem_name)
        return cls(sim, str(pddl_path))

    def initialize(self):
        """初始化（任务开始时调用）"""
        # 对于 IsaacLab scene
        if hasattr(self.sim, 'scene'):
            self.bridge = IsaacLabPDDLBridge(self.sim.scene)
        else:
            self.bridge = None

        # 设置初始距离
        from benchmark.sim_env.pddl import create_scene_objects_from_isaaclab
        scene_objects = create_scene_objects_from_isaaclab(self.sim.scene)
        self.checker.set_initial_distances(scene_objects)
        self.initialized = True

    def is_success(self, env_idx: int = 0) -> bool:
        """检查任务是否完成"""
        if not self.initialized:
            self.initialize()

        from benchmark.sim_env.pddl import create_scene_objects_from_isaaclab
        scene_objects = create_scene_objects_from_isaaclab(self.sim.scene)

        robot_state = {
            'gripper_pos': self.sim.robot.data.joint_pos[:, -2:]
        }

        result = self.checker.check_goal(scene_objects, robot_state, env_idx)
        return result.success


# ============ 示例 3: 批量处理任务 ============

def batch_check_tasks(sim, scene, task_descriptions: list) -> dict:
    """
    批量检查多个任务

    Returns:
        Dict mapping task index to success status
    """
    results = {}

    for i, desc in enumerate(task_descriptions):
        print(f"\n--- Checking task {i}: {desc} ---")

        # 生成 PDDL
        pddl_path = generate_pddl_from_description(desc, f"task_{i:03d}")

        # 创建检查器
        checker = SimulatorGoalChecker.from_problem_file(str(pddl_path))

        # 获取场景物体
        scene_objects = create_scene_objects_from_isaaclab(scene)
        checker.set_initial_distances(scene_objects)

        # 检查
        robot_state = {'gripper_pos': scene['robot'].data.joint_pos[:, -2:]}
        result = checker.check_goal(scene_objects, robot_state)

        results[i] = {
            'description': desc,
            'success': result.success,
            'message': result.message
        }

    return results


# ============ 示例 4: 自定义物体映射 ============

def example_custom_mapping(sim, scene):
    """展示如何自定义物体映射"""
    # 手动定义映射
    custom_mappings = {
        'manipulated_object': 'franka_hand',      # PDDL 名称 -> IsaacLab key
        'target_object': 'target_cube',
        'reference_object': 'reference_sphere',
    }

    # 使用自定义映射创建物体状态
    from benchmark.sim_env.pddl import create_scene_objects_from_isaaclab
    scene_objects = create_scene_objects_from_isaaclab(scene, custom_mappings)

    print("Scene objects with custom mapping:")
    for name, state in scene_objects.items():
        print(f"  {name}: position={state.position}")


# ============ 在 run_benchmark.py 中集成 ============

"""
在 run_benchmark.py 中添加 PDDL 支持的建议：

1. 在任务配置中添加 PDDL 文件路径：
   task_cfg.pddl_file = "pddl_files/problems/task_001.pddl"

2. 在 BaseSimulator 中添加 PDDL 检查器：
   from benchmark.sim_env.pddl import SimulatorGoalChecker

   class BaseSimulator:
       def __init__(self, ..., pddl_file=None):
           ...
           if pddl_file:
               self.pddl_checker = SimulatorGoalChecker.from_problem_file(pddl_file)
           else:
               self.pddl_checker = None

       def reset(self, ...):
           ...
           if self.pddl_checker:
               # 设置初始距离
               scene_objects = create_scene_objects_from_isaaclab(self.scene)
               self.pddl_checker.set_initial_distances(scene_objects)

       def is_success(self):
           if self.pddl_checker:
               scene_objects = create_scene_objects_from_isaaclab(self.scene)
               robot_state = {...}
               result = self.pddl_checker.check_goal(scene_objects, robot_state)
               return result.success
           else:
               # 使用原来的检查方式
               return self._legacy_is_success()
"""
