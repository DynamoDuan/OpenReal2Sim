"""
PDDL 解析器 - 解析 PDDL domain 和 problem 文件

简化版 PDDL 解析器，支持 OpenReal2Sim 需要的子集
"""

import re
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field


@dataclass
class PDDLAction:
    """PDDL 动作定义"""
    name: str
    parameters: Dict[str, str]  # 变量名 -> 类型
    preconditions: List[str] = field(default_factory=list)
    effects: List[str] = field(default_factory=list)


@dataclass
class PDDLPredicate:
    """PDDL 谓词定义"""
    name: str
    parameters: List[str]  # 参数列表


@dataclass
class PDDLDomain:
    """PDDL 领域定义"""
    name: str
    requirements: List[str] = field(default_factory=list)
    types: List[str] = field(default_factory=list)
    predicates: Dict[str, PDDLPredicate] = field(default_factory=dict)
    actions: Dict[str, PDDLAction] = field(default_factory=dict)


@dataclass
class PDDLGoal:
    """PDDL 目标条件"""
    type: str  # 'atom', 'and', 'or', 'not', 'forall', 'exists'
    predicate: Optional[str] = None
    arguments: List[str] = field(default_factory=list)
    subgoals: List['PDDLGoal'] = field(default_factory=list)

    def __str__(self):
        if self.type == 'atom':
            return f"({self.predicate} {' '.join(self.arguments)})"
        elif self.type == 'and':
            return f"(And {' '.join(str(g) for g in self.subgoals)})"
        elif self.type == 'or':
            return f"(Or {' '.join(str(g) for g in self.subgoals)})"
        elif self.type == 'not':
            return f"(Not {str(self.subgoals[0]) if self.subgoals else ''})"
        elif self.type == 'forall':
            return f"(forall ({' '.join(self.arguments)}) {str(self.subgoals[0]) if self.subgoals else ''})"
        else:
            return str(self.subgoals)


@dataclass
class PDDLInit:
    """PDDL 初始状态"""
    facts: List[str] = field(default_factory=list)


@dataclass
class PDDLProblem:
    """PDDL 问题定义"""
    name: str
    domain: str
    objects: Dict[str, str] = field(default_factory=dict)  # 对象名 -> 类型
    init: PDDLInit = field(default_factory=PDDLInit)
    goal: Optional[PDDLGoal] = None
    initial_object_distances: Dict[tuple, float] = field(default_factory=dict)  # 用于 CloserTo/FarFrom


class PDDLParser:
    """PDDL 文件解析器"""

    def __init__(self):
        self.domain_cache: Dict[str, PDDLDomain] = {}

    def parse_domain(self, domain_path: Union[str, Path]) -> PDDLDomain:
        """解析 domain.pddl 文件"""
        domain_path = Path(domain_path)
        cache_key = str(domain_path)

        if cache_key in self.domain_cache:
            return self.domain_cache[cache_key]

        with open(domain_path, 'r') as f:
            content = f.read()

        # 预处理：移除注释
        content = re.sub(r';.*$', '', content, flags=re.MULTILINE)

        # 解析 domain 名称
        domain_match = re.search(r'\(define \(domain\s+(\S+)\)', content)
        if not domain_match:
            raise ValueError("Invalid PDDL domain file: missing domain name")
        domain_name = domain_match.group(1)

        # 解析 requirements
        requirements = re.findall(r':requirements\s+([^\)]+)', content)
        requirements = requirements[0].split() if requirements else []

        # 解析 types
        types_match = re.search(r':types\s+([^\)]+)', content)
        types = types_match.group(1).split() if types_match else []

        # 解析 predicates
        predicates = self._parse_predicates(content)

        # 解析 actions (如果有的话)
        actions = self._parse_actions(content)

        domain = PDDLDomain(
            name=domain_name,
            requirements=requirements,
            types=types,
            predicates=predicates,
            actions=actions
        )

        self.domain_cache[cache_key] = domain
        return domain

    def _parse_predicates(self, content: str) -> Dict[str, PDDLPredicate]:
        """解析 predicates 部分（平衡括号截取 :predicates 块，避免嵌套 () 被截断）"""
        predicates: Dict[str, PDDLPredicate] = {}
        pos = content.find(":predicates")
        if pos < 0:
            return predicates
        # Match the opening paren of the `(:predicates ...)` s-expression, not `(Holding ...`.
        lb = content.rfind("(", 0, pos + len(":predicates"))
        i = lb
        if i < 0:
            return predicates
        depth = 0
        end = -1
        for j in range(i, len(content)):
            if content[j] == "(":
                depth += 1
            elif content[j] == ")":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end < 0:
            return predicates
        inner = content[i + 1 : end]

        for pred_def in re.finditer(r"\(([^\(\)]+)\)", inner):
            parts = pred_def.group(1).split()
            if len(parts) < 1:
                continue

            pred_name = parts[0]
            params = []
            for param in parts[1:]:
                if "-" in param:
                    param = param.split("-")[0].strip()
                if param.startswith("?"):
                    param = param[1:]
                params.append(param)

            predicates[pred_name] = PDDLPredicate(name=pred_name, parameters=params)

        return predicates

    def _parse_actions(self, content: str) -> Dict[str, PDDLAction]:
        """解析 actions 部分 (暂不实现)"""
        return {}

    def parse_problem(self, problem_path: Union[str, Path],
                      domain: Optional[PDDLDomain] = None) -> PDDLProblem:
        """
        解析 problem.pddl 文件

        Args:
            problem_path: problem 文件路径
            domain: 已解析的 domain (如果为 None，会尝试自动查找)
        """
        problem_path = Path(problem_path)

        with open(problem_path, 'r') as f:
            content = f.read()

        # 预处理：移除注释
        content = re.sub(r';.*$', '', content, flags=re.MULTILINE)

        # 解析 problem 名称
        problem_match = re.search(r'\(define \(problem\s+(\S+)\)', content)
        if not problem_match:
            raise ValueError("Invalid PDDL problem file: missing problem name")
        problem_name = problem_match.group(1)

        # 解析 domain 名称
        domain_match = re.search(r':domain\s+([\w\-]+)', content)
        if not domain_match:
            raise ValueError("Invalid PDDL problem file: missing domain")
        domain_name = domain_match.group(1)

        # 如果没有提供 domain，尝试加载
        if domain is None:
            domain_dir = problem_path.parent.parent
            domain_file = domain_dir / "domain.pddl"
            if domain_file.exists():
                domain = self.parse_domain(domain_file)
            else:
                domain = PDDLDomain(name=domain_name)

        # 解析 objects
        objects = self._parse_objects(content)

        # 解析 init
        init = self._parse_init(content)

        # 解析 goal
        goal = self._parse_goal(content)

        problem = PDDLProblem(
            name=problem_name,
            domain=domain_name,
            objects=objects,
            init=init,
            goal=goal
        )

        # 记录初始距离 (用于 CloserTo/FarFrom 检查)
        problem.initial_object_distances = self._extract_initial_distances(problem, content)

        return problem

    def _parse_objects(self, content: str) -> Dict[str, str]:
        """解析 objects 部分"""
        objects = {}

        obj_match = re.search(r':objects\s+([^\)]+)', content, re.DOTALL)
        if obj_match:
            obj_content = obj_match.group(1).strip()

            # 解析每个对象声明
            # 格式: obj1 obj2 - type 或 obj1 - type
            lines = obj_content.split('\n')
            current_type = None

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                parts = line.split()
                i = 0
                while i < len(parts):
                    if parts[i] == '-':
                        current_type = parts[i + 1]
                        i += 2
                    else:
                        obj_name = parts[i]
                        # 去掉末尾的 ? 如果有
                        if obj_name.endswith('?'):
                            obj_name = obj_name[:-1]
                        objects[obj_name] = current_type or 'object'
                        i += 1

        return objects

    def _parse_init(self, content: str) -> PDDLInit:
        """解析 init 部分"""
        facts = []

        init_match = re.search(r':init\s+([^\)]+(?:\([^\)]+\)[^\)]*)*)\s*\)', content, re.DOTALL)
        if init_match:
            init_content = init_match.group(1)

            # 提取所有事实
            for fact_match in re.finditer(r'\(([^\)]+)\)', init_content):
                fact = fact_match.group(1).strip()
                if fact:
                    facts.append(fact)

        return PDDLInit(facts=facts)

    def _parse_goal(self, content: str) -> Optional[PDDLGoal]:
        """解析 goal 部分"""
        goal_match = re.search(r':goal\s+\(([^\)]+(?:\([^\)]+\)[^\)]*)*)\s*\)', content, re.DOTALL)
        if not goal_match:
            return None

        goal_content = goal_match.group(1).strip()
        return self._parse_goal_expression(goal_content)

    def _parse_goal_expression(self, expr: str) -> PDDLGoal:
        """递归解析目标表达式"""
        expr = expr.strip()

        # 处理括号表达式
        if expr.startswith('(') and expr.endswith(')'):
            inner = expr[1:-1].strip()

            # 检查逻辑连接词
            if inner.startswith('and'):
                subgoals_str = inner[3:].strip()
                subgoals = self._split_goal_atoms(subgoals_str)
                return PDDLGoal(type='and', subgoals=subgoals)

            elif inner.startswith('or'):
                subgoals_str = inner[2:].strip()
                subgoals = self._split_goal_atoms(subgoals_str)
                return PDDLGoal(type='or', subgoals=subgoals)

            elif inner.startswith('not'):
                subgoal_str = inner[3:].strip()
                subgoal = self._parse_goal_expression(subgoal_str)
                return PDDLGoal(type='not', subgoals=[subgoal])

            elif inner.startswith('forall'):
                # (forall (?obj - object) (predicate ...))
                rest = inner[6:].strip()
                # 提取变量声明
                var_match = re.match(r'\((\S+)\s+[^\)]+\)', rest)
                if var_match:
                    var = var_match.group(1)
                    rest = rest[var_match.end():].strip()
                    subgoal = self._parse_goal_expression(rest)
                    return PDDLGoal(type='forall', arguments=[var], subgoals=[subgoal])

            else:
                # 原子谓词
                return self._parse_atom(inner)

        # 单个原子
        return self._parse_atom(expr)

    def _parse_atom(self, atom_str: str) -> PDDLGoal:
        """解析原子谓词"""
        parts = atom_str.strip().split()
        if not parts:
            raise ValueError(f"Invalid atom: {atom_str}")

        predicate = parts[0]
        arguments = parts[1:] if len(parts) > 1 else []

        return PDDLGoal(type='atom', predicate=predicate, arguments=arguments)

    def _split_goal_atoms(self, s: str) -> List[PDDLGoal]:
        """将字符串分割为多个目标原子"""
        goals = []
        current = ""
        depth = 0

        for char in s:
            if char == '(':
                depth += 1
                current += char
            elif char == ')':
                depth -= 1
                current += char
                if depth == 0:
                    goals.append(self._parse_goal_expression(current))
                    current = ""
            elif char.isspace() and depth == 0:
                if current.strip():
                    goals.append(self._parse_goal_expression(current))
                    current = ""
            else:
                current += char

        if current.strip():
            goals.append(self._parse_goal_expression(current))

        return goals

    def _extract_initial_distances(self, problem: PDDLProblem, content: str) -> Dict[tuple, float]:
        """
        从 init 中提取初始距离信息

        返回: {(obj1, obj2): distance}
        """
        distances = {}

        # 查找类似 (distance obj1 obj2 0.5) 的事实
        for fact in problem.init.facts:
            parts = fact.split()
            if len(parts) >= 4 and parts[0] == 'distance':
                obj1, obj2, dist = parts[1], parts[2], parts[3]
                try:
                    distances[(obj1, obj2)] = float(dist)
                except ValueError:
                    pass

        return distances


# 便捷函数
def parse_problem_file(problem_path: Union[str, Path]) -> PDDLProblem:
    """便捷函数：解析 problem 文件"""
    parser = PDDLParser()
    return parser.parse_problem(problem_path)


def parse_domain_file(domain_path: Union[str, Path]) -> PDDLDomain:
    """便捷函数：解析 domain 文件"""
    parser = PDDLParser()
    return parser.parse_domain(domain_path)
