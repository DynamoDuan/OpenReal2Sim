"""
PDDL 生成器 - 根据任务描述自动生成 PDDL 文件

支持从自然语言任务描述生成 PDDL problem 文件
"""

import re
from pathlib import Path
from typing import Optional, Dict, List


class PDDLGenerator:
    """PDDL 文件生成器"""

    # 任务描述模式到 PDDL 目标的映射
    PATTERNS = {
        # 方向模式
        r'placing\s+(?:it\s+)?on\s+the\s+left': 'LeftOf',
        r'placing\s+(?:it\s+)?on\s+the\s+right': 'RightOf',
        r'placing\s+(?:it\s+)?on\s+the\s+front': 'InFrontOf',
        r'placing\s+(?:it\s+)?(?:in\s+)?front': 'InFrontOf',
        r'placing\s+(?:it\s+)?(?:in\s+)?back': 'Behind',
        r'placing\s+(?:it\s+)?downward': 'Behind',

        # 对角线方向
        r'diagonally\s+left\s+upward': 'FrontLeftOf',
        r'diagonally\s+right\s+upward': 'FrontRightOf',
        r'left\s+upward': 'FrontLeftOf',
        r'right\s+upward': 'FrontRightOf',
        r'left\s+downward': 'BackLeftOf',
        r'right\s+downward': 'BackRightOf',
        r'on\s+the\s+left\s+downward': 'BackLeftOf',
        r'on\s+the\s+right\s+downward': 'BackRightOf',

        # 8方向
        r'\bnorth\b': 'InFrontOf',
        r'\bsouth\b': 'Behind',
        r'\beast\b': 'RightOf',
        r'\bwest\b': 'LeftOf',
        r'\bnortheast\b': 'FrontRightOf',
        r'\bnorthwest\b': 'FrontLeftOf',
        r'\bsoutheast\b': 'BackRightOf',
        r'\bsouthwest\b': 'BackLeftOf',
        r'\bon\s+north': 'InFrontOf',
        r'\bon\s+south': 'Behind',
        r'\bon\s+east': 'RightOf',
        r'\bon\s+west': 'LeftOf',
        r'\bon\s+northeast': 'FrontRightOf',
        r'\bon\s+northwest': 'FrontLeftOf',
        r'\bon\s+southeast': 'BackRightOf',
        r'\bon\s+southwest': 'BackLeftOf',

        # Rotation predicates (camera image-plane rotation).
        # Place these early so they aren't masked by translation patterns.
        # Use .*? so intervening words like "it" or "the object" are skipped.
        r'\brotat\w*.*?counter[\s-]?clockwise\b': 'RotatedCounterclockwise',
        r'\brotat\w*.*?ccw\b': 'RotatedCounterclockwise',
        r'\brotat\w*.*?clockwise\b': 'RotatedClockwise',
        r'\bturn\w*.*?counter[\s-]?clockwise\b': 'RotatedCounterclockwise',
        r'\bturn\w*.*?clockwise\b': 'RotatedClockwise',

        # Generic pick-and-place (no direction) — for cases where the trajectory
        # has no meaningful horizontal displacement; the object is picked up
        # and placed back at (roughly) the same spot.
        r'\bplace\s+(?:it\s+)?on\s+the\s+same\s+spot\b': 'PickedAndPlaced',
        r'\bplace\s+(?:it\s+)?back\b': 'PickedAndPlaced',
        r'\bplace\s+(?:it\s+)?down\b': 'PickedAndPlaced',

        # Natural camera-relative phrasings — MUST come before the generic
        # near/closer/further patterns below, since otherwise "closer to the camera"
        # would be matched by `closer\s+to\s+(\w+)` and capture "the" as target.
        # Semantics: InFrontOf=-z_cam (closer to camera), Behind=+z_cam (further).
        r'(?:to\s+the\s+)?left\s+(?:and\s+)?(?:closer|nearer)\s+to\s+(?:the\s+)?camera': 'FrontLeftOf',
        r'(?:to\s+the\s+)?right\s+(?:and\s+)?(?:closer|nearer)\s+to\s+(?:the\s+)?camera': 'FrontRightOf',
        r'(?:to\s+the\s+)?left\s+(?:and\s+)?(?:further|farther)\s+(?:away\s+)?from\s+(?:the\s+)?camera': 'BackLeftOf',
        r'(?:to\s+the\s+)?right\s+(?:and\s+)?(?:further|farther)\s+(?:away\s+)?from\s+(?:the\s+)?camera': 'BackRightOf',
        r'(?:closer|nearer)\s+to\s+(?:the\s+)?camera': 'InFrontOf',
        r'(?:further|farther)\s+(?:away\s+)?from\s+(?:the\s+)?camera': 'Behind',
        # "front-left / back-right" shorthand diagonal patterns
        r'front[\s-]?left': 'FrontLeftOf',
        r'front[\s-]?right': 'FrontRightOf',
        r'back[\s-]?left': 'BackLeftOf',
        r'back[\s-]?right': 'BackRightOf',
        # "to the left/right of [object]" — multi-object relative.
        # MUST come before the plain camera-relative patterns below, because
        # `place it to the left\b` word boundary fires even inside
        # "place it to the left of the perfume".
        r'to\s+the\s+left\s+of\s+(?:the\s+)?(\w+)': 'LeftOf',
        r'to\s+the\s+right\s+of\s+(?:the\s+)?(\w+)': 'RightOf',
        # "to the left" / "to the right" without "on the" — natural English variant
        r'(?:placing|place)\s+(?:it\s+)?to\s+the\s+left\b': 'LeftOf',
        r'(?:placing|place)\s+(?:it\s+)?to\s+the\s+right\b': 'RightOf',
        # plain "move/place to the left/right" (no "placing" verb)
        r'\bto\s+the\s+left\s+of\s+(?:the\s+)?camera\b': 'LeftOf',
        r'\bto\s+the\s+right\s+of\s+(?:the\s+)?camera\b': 'RightOf',
        r'\bin\s+front\s+of\s+(?:the\s+)?camera\b': 'InFrontOf',
        r'\bbehind\b': 'Behind',
        r'\bin\s+front\b': 'InFrontOf',

        # 相对距离
        r'near\s+(?:the\s+)?(\w+)': 'Near',
        r'nearer\s+to\s+(?:the\s+)?(\w+)': 'CloserTo',
        r'closer\s+to\s+(?:the\s+)?(\w+)': 'CloserTo',
        r'further\s+from\s+(?:the\s+)?(\w+)': 'FarFrom',
        r'further?\s+away\s+from\s+(?:the\s+)?(\w+)': 'FarFrom',
        r'far\s+away\s+from\s+(?:the\s+)?(\w+)': 'FarFrom',
        r'farther\s+from\s+(?:the\s+)?(\w+)': 'FarFrom',
        r'on\s+top\s+of\s+(?:the\s+)?(\w+(?:_\w+)*)': 'OnTopOf',

        # 复杂关系
        r'between\s+(\w+)\s+and\s+(\w+)': 'Between',
        r'on\s+the\s+(\w+(?:\s+\w+)?)\s*$': 'OnTopOf',
        r'on\s+the\s+mouse\s+pad': 'OnTopOf',
        r'onto\s+the\s+mouse\s+pad': 'OnTopOf',
    }

    # 物体名称标准化
    OBJECT_MAPPING = {
        'mouse': 'object_00',
        'keyboard': 'keyboard_01',
        'pencil case': 'pencilcase_01',
        'marker': 'object_00',
        'pen': 'object_00',
        'ipad': 'object_00',
        'apple pencil': 'object_00',
        'cup': 'object_00',
        'glass': 'object_00',
        'bowl': 'object_00',
        'bottle': 'bottle_01',
        'mouse pad': 'mousepad_01',
        'charging port': 'port_01',
        'port': 'port_01',
        'laptop': 'laptop_01',
        'table': 'table_center',
        'desk': 'table_center',
        'viewer': 'table_center',
    }

    def __init__(self, domain_name: str = 'openreal2sim'):
        self.domain_name = domain_name

    def extract_manipulated_object(self, description: str) -> Optional[str]:
        """
        从任务描述中提取被操作的物体 (manipulated object)

        模式匹配:
        - "picking up [object]"
        - "pick up [object]"
        - "picking [object]"
        - "placing [object]"
        """
        description = description.lower()

        # 模式列表
        patterns = [
            r'picking\s+up\s+(?:the\s+)?(\w+(?:\s+\w+)?)',  # picking up [object]
            r'pick\s+up\s+(?:the\s+)?(\w+(?:\s+\w+)?)',     # pick up [object]
            r'picking\s+(?:the\s+)?(\w+(?:\s+\w+)?)',        # picking [object]
            r'place\s+(?:the\s+)?(\w+(?:\s+\w+)?)',          # place [object]
        ]

        for pattern in patterns:
            match = re.search(pattern, description)
            if match:
                obj_name = match.group(1).strip()
                # 标准化物体名称
                return self._normalize_object_name(obj_name)

        return None

    def extract_target_objects(self, description: str) -> List[str]:
        """
        从任务描述中提取所有参考物体 (target objects)

        支持的情况:
        - 单个: "near keyboard" -> ['keyboard_01']
        - 两个: "between keyboard and mouse" -> ['keyboard_01', 'mouse_01']
        - 多个: "near bottle and two other cans" -> ['bottle_01', 'can_01', 'can_02']
        - 无: "placing it on the left" -> []
        """
        description = description.lower()
        targets = []

        # 1. 先检查 between 模式
        between_match = re.search(r'between\s+(\w+(?:\s+\w+)?)\s+and\s+(\w+(?:\s+\w+)?)', description)
        if between_match:
            obj1 = self._normalize_object_name(between_match.group(1))
            obj2 = self._normalize_object_name(between_match.group(2))
            return [obj1, obj2]

        # 2. 检查 "near X and Y" 或类似模式 (多个目标)
        # 匹配: "near [obj1] and [obj2] (and [obj3]...)"
        near_match = re.search(r'near\s+(?:the\s+)?(\w+(?:\s+\w+)?)((?:\s+and\s+(?:the\s+)?(\w+(?:\s+\w+)?))*)', description)
        if near_match:
            # 第一个物体
            obj1 = self._normalize_object_name(near_match.group(1))
            targets.append(obj1)

            # 处理 "and X" 部分的多个物体
            and_part = near_match.group(2) if near_match.lastindex >= 2 else ''
            if and_part:
                # 提取所有 "and X" 中的物体
                and_objects = re.findall(r'\band\s+(?:the\s+)?(\w+(?:\s+\w+)?)', and_part)
                for obj in and_objects:
                    targets.append(self._normalize_object_name(obj))

            return targets

        # 3. 检查单个目标的模式
        single_patterns = [
            (r'\snear\s+(\w+(?:\s+\w+)?)', 'near'),
            (r'\son\s+(\w+(?:\s+\w+)?)', 'on'),
            (r'\sto\s+(\w+(?:\s+\w+)?)', 'to'),
            (r'\sfrom\s+(\w+(?:\s+\w+)?)', 'from'),
        ]

        for pattern, context in single_patterns:
            match = re.search(pattern, description)
            if match:
                obj = self._normalize_object_name(match.group(1))
                return [obj]

        # 没有找到目标物体
        return targets  # 返回空列表

    def extract_target_object(self, description: str) -> Optional[str]:
        """
        从任务描述中提取参考物体 (target object)

        为了向后兼容，保留此方法。建议使用 extract_target_objects 代替。

        返回:
        - 单个目标物体名称
        - 如果是多个，返回列表
        - 如果没有，返回 None
        """
        targets = self.extract_target_objects(description)
        if len(targets) == 0:
            return None
        elif len(targets) == 1:
            return targets[0]
        else:
            return targets  # 返回列表

    def parse_task_description(self, description: str) -> Optional[Dict]:
        """
        解析任务描述，提取目标信息

        Returns:
            Dict with keys: predicate, obj, target (optional)
        """
        description = description.lower().strip()

        # 尝试匹配每个模式
        for pattern, predicate in self.PATTERNS.items():
            match = re.search(pattern, description)
            if match:
                result = {'predicate': predicate}

                if predicate == 'Near':
                    target_name = match.group(1)
                    result['target'] = self._normalize_object_name(target_name)
                    result['obj'] = 'object_00'  # 默认

                elif predicate == 'CloserTo':
                    target_name = match.group(1)
                    result['target'] = self._normalize_object_name(target_name)
                    result['obj'] = 'object_00'

                elif predicate == 'FarFrom':
                    target_name = match.group(1)
                    result['target'] = self._normalize_object_name(target_name)
                    result['obj'] = 'object_00'

                elif predicate == 'Between':
                    obj1_name = match.group(1)
                    obj2_name = match.group(2)
                    result['obj1'] = self._normalize_object_name(obj1_name)
                    result['obj2'] = self._normalize_object_name(obj2_name)
                    result['obj'] = 'object_00'

                elif predicate == 'OnTopOf':
                    target_match = match
                    if target_match:
                        target_name = target_match.group(1).strip()
                        result['target'] = self._normalize_object_name(target_name)
                        result['obj'] = 'object_00'

                elif predicate == 'PickedAndPlaced':
                    # Unary predicate — no target object needed
                    result['obj'] = 'object_00'

                elif predicate in ('LeftOf', 'RightOf'):
                    result['obj'] = 'object_00'
                    # capture group 1 is the ref-object name (if matched by multi-obj pattern)
                    if match.lastindex and match.lastindex >= 1 and match.group(1):
                        ref = match.group(1).lower().strip()
                        if ref in ('camera', 'the', 'it'):
                            result['target'] = 'table_center'
                        else:
                            result['target'] = self._normalize_object_name(ref)
                    else:
                        result['target'] = 'table_center'

                else:
                    # 默认方向谓词
                    result['obj'] = 'object_00'
                    result['target'] = 'table_center'

                return result

        return None

    def _normalize_object_name(self, name: str) -> str:
        """标准化物体名称"""
        name = name.lower().strip()

        # 直接匹配
        for key, value in self.OBJECT_MAPPING.items():
            if key in name:
                return value

        # 没找到，生成一个新名称
        return name.replace(' ', '_') + '_01'

    def has_target_object(self, description: str) -> bool:
        """
        检查任务描述是否包含明确的 target object

        返回 False 的情况:
        - "placing it on the left" (只有方向，没有参考物体)
        - "placing it north" (只有方向)
        - "placing it upward" (只有方向)

        返回 True 的情况:
        - "placing it near keyboard" (有参考物体 keyboard)
        - "placing it on the mouse pad" (有参考物体 mouse pad)
        """
        description = description.lower()

        # 检查是否有目标物体的模式
        target_patterns = [
            r'\s+near\s+',          # near [object]
            r'\s+on\s+(?:the\s+)?\w+',  # on [object]
            r'\s+to\s+(?:the\s+)?\w+',   # closer to [object]
            r'\s+from\s+(?:the\s+)?\w+', # far from [object]
            r'\s+between\s+',       # between [obj1] and [obj2]
        ]

        for pattern in target_patterns:
            if re.search(pattern, description):
                return True

        return False

    def generate_problem(self,
                        problem_name: str,
                        task_description: str,
                        obj_name: Optional[str] = None,
                        target_name: Optional[str] = None) -> str:
        """
        生成 PDDL problem 文件内容

        Args:
            problem_name: 问题名称
            task_description: 任务描述
            obj_name: 操作物体名称 (如果 None，自动从描述中提取)
            target_name: 目标物体名称 (如果 None，自动从描述中提取)

        Returns:
            PDDL 文件内容
        """
        # 自动提取被操作物体
        if obj_name is None:
            obj_name = self.extract_manipulated_object(task_description)
            if obj_name is None:
                obj_name = 'object_00'  # 默认

        # 自动提取目标物体（支持多个）
        if target_name is None:
            targets = self.extract_target_objects(task_description)
            if len(targets) == 0:
                target_name = 'table_center'  # 默认
            else:
                target_name = targets  # 保持列表

        parsed = self.parse_task_description(task_description)

        if parsed is None:
            raise ValueError(f"Cannot parse task description: {task_description}")

        predicate = parsed['predicate']
        obj = obj_name

        # 构建目标
        if predicate == 'Between':
            if isinstance(target_name, list) and len(target_name) >= 2:
                obj1, obj2 = target_name[0], target_name[1]
            else:
                obj1 = parsed.get('obj1', 'object_01')
                obj2 = parsed.get('obj2', 'object_02')
            goal = f"    (Between {obj} {obj1} {obj2})"

            objects = f"""    {obj} - object
    {obj1} - object
    {obj2} - object
"""

        elif predicate in ['Near', 'CloserTo', 'FarFrom', 'OnTopOf']:
            # 支持多个目标物体
            if isinstance(target_name, list) and len(target_name) > 0:
                # 多个目标：用 AND 连接
                goals = [f"    ({predicate} {obj} {t})" for t in target_name]
                if len(goals) > 1:
                    goal = "  (And\n" + "\n".join(goals) + "\n  )"
                else:
                    goal = goals[0]

                # 构建所有物体的声明
                obj_decls = [f"    {obj} - object"]
                for t in target_name:
                    obj_decls.append(f"    {t} - target")
                objects = "\n".join(obj_decls) + "\n"
            else:
                # 单个目标
                target = target_name if isinstance(target_name, str) else 'table_center'
                goal = f"    ({predicate} {obj} {target})"

                objects = f"""    {obj} - object
    {target} - target
"""
        else:
            # 方向谓词
            target = target_name if isinstance(target_name, str) else 'table_center'
            goal = f"    ({predicate} {obj} {target})"

            objects = f"""    {obj} - object
    {target} - target
"""

        pddl_content = f"""(define (problem {problem_name})
  (:domain {self.domain_name})
  (:objects
{objects}  )
  (:init
    (OnTable {obj})
  )
  (:goal
{goal}
  )
)
"""

        return pddl_content

    def generate_problem_file(self,
                             problem_name: str,
                             task_description: str,
                             output_path: Optional[Path] = None,
                             obj_name: str = 'object_00',
                             target_name: Optional[str] = None) -> Path:
        """
        生成 PDDL problem 文件

        Args:
            problem_name: 问题名称
            task_description: 任务描述
            output_path: 输出路径 (如果为 None，使用默认路径)
            obj_name: 操作物体名称
            target_name: 目标物体名称

        Returns:
            生成的文件路径
        """
        content = self.generate_problem(
            problem_name, task_description, obj_name, target_name
        )

        if output_path is None:
            output_path = Path(__file__).parent.parent.parent / 'pddl_files' / 'problems' / f'{problem_name}.pddl'

        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            f.write(content)

        return output_path

    def batch_generate_from_descriptions(self,
                                        descriptions: List[str],
                                        output_dir: Optional[Path] = None) -> List[Path]:
        """
        批量从任务描述生成 PDDL 文件

        Args:
            descriptions: 任务描述列表
            output_dir: 输出目录

        Returns:
            生成的文件路径列表
        """
        if output_dir is None:
            output_dir = Path(__file__).parent.parent.parent / 'pddl_files' / 'problems'

        output_dir.mkdir(parents=True, exist_ok=True)

        paths = []
        for i, desc in enumerate(descriptions):
            # 生成问题名称
            problem_name = self._sanitize_name(desc)[:50]
            if len(problem_name) < 5:
                problem_name = f"task_{i:03d}"

            try:
                path = self.generate_problem_file(
                    problem_name=problem_name,
                    task_description=desc,
                    output_path=output_dir / f'{problem_name}.pddl'
                )
                paths.append(path)
            except ValueError as e:
                print(f"Warning: Failed to generate PDDL for: {desc}")
                print(f"  Error: {e}")

        return paths

    def _sanitize_name(self, name: str) -> str:
        """将名称转换为合法的文件名"""
        # 移除特殊字符，只保留字母数字和下划线
        name = name.lower()
        name = re.sub(r'[^\w\s]', '_', name)
        name = re.sub(r'\s+', '_', name)
        return name


# 便捷函数
def generate_pddl_from_description(description: str,
                                   problem_name: Optional[str] = None,
                                   output_path: Optional[Path] = None) -> Path:
    """
    从任务描述生成 PDDL 文件

    Args:
        description: 任务描述
        problem_name: 问题名称 (如果为 None，自动生成)
        output_path: 输出路径 (如果为 None，使用默认路径)

    Returns:
        生成的文件路径
    """
    generator = PDDLGenerator()

    if problem_name is None:
        problem_name = generator._sanitize_name(description)[:50]

    return generator.generate_problem_file(
        problem_name=problem_name,
        task_description=description,
        output_path=output_path
    )
