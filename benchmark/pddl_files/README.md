# PDDL 任务定义

本目录包含 PDDL (Planning Domain Definition Language) 文件，用于定义机器人操作任务的目标条件。

## 目录结构

```
pddl_files/
├── domain.pddl          # 领域定义 (谓词定义)
└── problems/            # 具体任务定义
    ├── example_place_left.pddl
    ├── example_near_keyboard.pddl
    └── ...
```

## 支持的谓词

### 基础状态
- `(Holding robot object)` - 机器人抓着物体
- `(GripperClosed robot)` - 夹爪闭合

### 空间关系 - 主方向 (相对观察者视角)
- `(InFrontOf obj target)` - 在目标前方 (远离相机)
- `(Behind obj target)` - 在目标后方 (靠近相机)
- `(LeftOf obj target)` - 在目标左侧
- `(RightOf obj target)` - 在目标右侧

### 空间关系 - 对角线方向
- `(FrontLeftOf obj target)` - 左前方
- `(FrontRightOf obj target)` - 右前方
- `(BackLeftOf obj target)` - 左后方
- `(BackRightOf obj target)` - 右后方

### 空间关系 - 相对距离
- `(Near obj target)` - 靠近目标
- `(FarFrom obj target)` - 远离目标
- `(CloserTo obj target)` - 比初始位置更靠近

### 空间关系 - 复杂
- `(Between obj obj1 obj2)` - 在两个物体之间
- `(OnTopOf obj target)` - 在目标上面
- `(OnTable obj)` - 在桌面上

## 任务描述到 PDDL 目标的映射

| 任务描述 | PDDL Goal |
|----------|-----------|
| picking up mouse and placing it on the left | `(LeftOf mouse_01 table_center)` |
| picking up mouse and placing it diagonally left upward | `(FrontLeftOf mouse_01 table_center)` |
| picking up mouse and placing it downward from the viewer | `(Behind mouse_01 table_center)` |
| picking up marker and placing it near keyboard | `(Near marker_01 keyboard_01)` |
| placing pencil case between keyboard and stationary objects | `(Between pencilcase_01 keyboard_01 stationery_group)` |
| picking up ipad and placing it on the mouse pad | `(OnTopOf ipad_01 mousepad_01)` |
| picking up pen and placing it closer to the pencil case | `(CloserTo pen_01 pencilcase_01)` |
| picking up black pen and placing further away from the port | `(FarFrom pen_01 port_01)` |

## 使用示例

```python
from benchmark.sim_env.pddl import PDDLParser, SimulatorGoalChecker

# 1. 解析 problem 文件
parser = PDDLParser()
problem = parser.parse_problem('pddl_files/problems/example_place_left.pddl')

# 2. 创建检查器
checker = SimulatorGoalChecker(problem)

# 3. 在仿真器中使用
checker.initialize_from_sim(sim)  # 任务开始时调用一次
result = checker.check_from_sim(sim)  # 每步检查

if result.success:
    print("Task completed!")
```

## 创建新的任务

1. 在 `problems/` 目录下创建新的 `.pddl` 文件
2. 使用模板:

```lisp
(define (problem your_problem_name)
  (:domain openreal2sim)
  (:objects
    object_00 - object
    table_center - target
  )
  (:init
    (OnTable object_00)
  )
  (:goal
    (LeftOf object_00 table_center)
  )
)
```
