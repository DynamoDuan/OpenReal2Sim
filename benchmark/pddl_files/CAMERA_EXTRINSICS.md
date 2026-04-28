# PDDL 相机外参说明

## 为什么需要相机外参？

在桌面操作场景中，任务描述的方向（前、后、左、右等）是相对于**观察者视角**的，而不是世界坐标系。

- **世界坐标系**：IsaacLab 仿真环境使用的坐标系
- **相机坐标系**：相机视角的坐标系，与图像方向对齐

只有 **Z 轴（垂直方向）** 是自然对齐的，**X 和 Y 轴** 需要根据相机外参进行转换。

## 坐标转换

```
世界坐标系位置 (X_w, Y_w, Z_w)
        ↓
   应用相机外参变换
        ↓
相机坐标系位置 (X_c, Y_c, Z_c)
        ↓
   判断方向关系（前/后/左/右）
```

## 相机坐标系定义

在相机坐标系中：
- **+X**: 右（图像右侧）
- **+Y**: 下（图像下侧）
- **+Z**: 前（远离相机的方向）

## 方向谓词映射

| 谓词 | 相机坐标系方向 | 描述 |
|------|---------------|------|
| `InFrontOf` | -Z | 远离相机（图像深处） |
| `Behind` | +Z | 靠近相机（图像近处） |
| `LeftOf` | -X | 图像左侧 |
| `RightOf` | +X | 图像右侧 |
| `FrontLeftOf` | (-X, -Z) | 左前方（对角线） |
| `FrontRightOf` | (+X, -Z) | 右前方（对角线） |
| `BackLeftOf` | (-X, +Z) | 左后方（对角线） |
| `BackRightOf` | (+X, +Z) | 右后方（对角线） |

## 使用方法

### 方法 1：自动提取（推荐）

```python
from benchmark.sim_env.pddl import SimulatorGoalChecker

checker = SimulatorGoalChecker.from_problem_file("problem.pddl")
checker.initialize_from_sim(sim)  # 自动提取相机外参

result = checker.check_from_sim(sim)
```

### 方法 2：手动设置

```python
from benchmark.sim_env.pddl import PDDLGoalChecker
import torch

checker = PDDLGoalChecker(problem)

# 设置相机外参
camera_position = torch.tensor([0.5, 0.0, 0.8])  # [3]
camera_quaternion = torch.tensor([0.707, 0, 0, 0.707])  # [4] wxyz
checker.set_camera_extrinsics(camera_position, camera_quaternion)
```

### 方法 3：从 IsaacLab camera 获取

```python
# 假设 scene 中有 camera
camera = scene['camera']

position = camera.data.pos_w[0].cpu()  # [3]
quaternion = camera.data.quat_w_ros[0].cpu()  # [4] wxyz

checker.set_camera_extrinsics(position, quaternion)
```

## 禁用相机坐标系转换

如果不需要相机坐标系转换（例如使用世界坐标系）：

```python
checker = PDDLGoalChecker(problem, use_camera_frame=False)
```

## 示例：任务描述与坐标系统

```
任务描述: "placing mouse on the left"

世界坐标系:              相机坐标系:
    Y                       相机视角
    |                        |
    |___X                   (图像)
   /                         |
  Z                          |
                         ----+----
                         |  左  右 |
                         |        |
                         |   上   |
                         ----------
```

## 注意事项

1. **四元数格式**: 使用 `wxyz` 格式，不是 `xyzw`
2. **外参一致性**: 确保相机外参与场景中的相机一致
3. **批量环境**: 相机外参通常对所有环境相同（使用第一个环境的值）
