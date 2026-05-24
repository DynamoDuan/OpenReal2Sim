"""
Left/right placement evaluation as four independent boolean predicates (world +X “right”).

Two distinct success notions (do not conflate):
  - from_initial: object moved left/right relative to its *starting* COM (``*_to_initial``).
  - table_side:   object ended on the left/right *half of the table* (``*_part_of_table``).

``pddl_success_for_instruction`` applies exactly one criterion (or legacy ``both`` = AND).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

import numpy as np

Array = Union[np.ndarray, List[float]]

PlacementCriterion = Literal["from_initial", "table_side", "both"]


@dataclass
class FourPredicates:
    """Four independent checks in world +X (same convention as legacy verdict JSON)."""

    right_to_initial: bool
    right_part_of_table: bool
    left_to_initial: bool
    left_part_of_table: bool


def compute_four_predicates(
    object_com: Array,
    object_com_initial: Array,
    table_center: Array,
    margin_wrt_initial: float = 0.05,
    margin_wrt_table: float = 0.03,
) -> tuple[FourPredicates, Dict[str, float]]:
    """
    World-frame X: +X = “to the right” for horizontal left/right in your experiments.

    - dx_init  = object.x - object_initial.x
    - dx_table = object.x - table_center.x
    """
    o = np.asarray(object_com, dtype=np.float64).reshape(-1)
    o0 = np.asarray(object_com_initial, dtype=np.float64).reshape(-1)
    tc = np.asarray(table_center, dtype=np.float64).reshape(-1)
    dx_init = float(o[0] - o0[0])
    dx_table = float(o[0] - tc[0])

    p = FourPredicates(
        right_to_initial=dx_init > margin_wrt_initial,
        right_part_of_table=dx_table > margin_wrt_table,
        left_to_initial=dx_init < -margin_wrt_initial,
        left_part_of_table=dx_table < -margin_wrt_table,
    )
    details = {
        "dx_init": dx_init,
        "dx_table": dx_table,
    }
    return p, details


def resolve_placement_criterion(
    task_description: str,
    place_direction: str = "right",
) -> PlacementCriterion:
    """
    Pick which predicate family defines placement success for this episode.

    - table_side:   on the correct half of the table / screen (``*_part_of_table``).
    - from_initial: displaced left/right from start (``*_to_initial``).
    - both:         legacy strict AND of the direction-matched pair.
    """
    td = (task_description or "").strip().lower()
    if any(
        k in td
        for k in (
            "other side of the screen",
            "side of the screen",
            "right side of the screen",
            "left side of the screen",
            "side of the table",
        )
    ):
        return "table_side"
    if re.search(r"\b(move|moved|place[d]?)\b.*\bto the (left|right)\b", td):
        return "from_initial"
    if re.search(r"\bto the (left|right)\b", td) and "rotate" not in td:
        return "from_initial"
    # Default aligns with grid goal_region_tiles + screen-relative closed-loop prompts.
    return "table_side"


def predicates_as_dict(p: FourPredicates) -> Dict[str, bool]:
    """Human-readable predicate names (legacy short keys kept for compatibility)."""
    return {
        "moved_right_from_initial": p.right_to_initial,
        "on_right_side_of_table": p.right_part_of_table,
        "moved_left_from_initial": p.left_to_initial,
        "on_left_side_of_table": p.left_part_of_table,
        "right_to_initial": p.right_to_initial,
        "right_part_of_table": p.right_part_of_table,
        "left_to_initial": p.left_to_initial,
        "left_part_of_table": p.left_part_of_table,
    }


def pddl_success_for_instruction(
    direction: str,
    p: FourPredicates,
    criterion: PlacementCriterion = "table_side",
) -> bool:
    d = (direction or "").strip().lower()
    c = (criterion or "table_side").strip().lower()
    if c == "both":
        if d == "right":
            return p.right_to_initial and p.right_part_of_table
        if d == "left":
            return p.left_to_initial and p.left_part_of_table
        raise ValueError(f"direction must be 'left' or 'right', got {direction!r}")
    if c == "from_initial":
        if d == "right":
            return p.right_to_initial
        if d == "left":
            return p.left_to_initial
        raise ValueError(f"direction must be 'left' or 'right', got {direction!r}")
    if c == "table_side":
        if d == "right":
            return p.right_part_of_table
        if d == "left":
            return p.left_part_of_table
        raise ValueError(f"direction must be 'left' or 'right', got {direction!r}")
    raise ValueError(f"unknown placement criterion {criterion!r}")


def resolve_table_center_from_pipeline_image_center(pipeline) -> np.ndarray:
    """
    Fallback: deproject the image center to world using the pipeline’s camera model.
    Use when the scene has no `background` rigid object with a valid world pose.
    """
    camera_data = pipeline.get_camera_data()
    depth = camera_data["depth"]
    if depth.ndim == 3:
        depth = depth.squeeze(-1)
    h, w = depth.shape[:2]
    cy, cx = h // 2, w // 2
    patch = depth[max(0, cy - 2) : min(h, cy + 3), max(0, cx - 2) : min(w, cx + 3)]
    valid = patch[np.isfinite(patch) & (patch > 1e-4)]
    if valid.size == 0:
        d = 0.6
    else:
        d = float(np.median(valid))
    pixel = np.array([float(cx), float(cy)], dtype=np.float32)
    p_cam = pipeline._deproject_pixel_to_3d(pixel, d)  # noqa: SLF001
    return np.array(pipeline._camera_to_world(p_cam), dtype=np.float64)  # noqa: SLF001


def resolve_table_center_world(scene) -> Optional[np.ndarray]:
    """Table (background) world position: XY used for “half of table” style checks."""
    try:
        bg = scene["background"]  # type: ignore[index]
    except (KeyError, TypeError, AttributeError):
        return None
    if bg is None:
        return None
    data = getattr(bg, "data", None)
    if data is None:
        return None
    if hasattr(data, "root_com_pos_w"):
        return data.root_com_pos_w[0, :3].detach().cpu().numpy().copy()
    if hasattr(data, "root_state_w"):
        return data.root_state_w[0, :3].detach().cpu().numpy().copy()
    return None


def build_verdict_dict(
    *,
    place_direction: str,
    object_com_initial: Array,
    object_com_final: Array,
    table_center_world: Array,
    margin_wrt_initial: float = 0.05,
    margin_wrt_table: float = 0.03,
    task_description: str = "",
    placement_criterion: PlacementCriterion | str = "",
) -> Dict[str, Any]:
    p, ddetails = compute_four_predicates(
        object_com_final,
        object_com_initial,
        table_center_world,
        margin_wrt_initial=margin_wrt_initial,
        margin_wrt_table=margin_wrt_table,
    )
    criterion = (
        placement_criterion
        or resolve_placement_criterion(task_description, place_direction)
    )
    ok = pddl_success_for_instruction(place_direction, p, criterion)
    named = predicates_as_dict(p)
    return {
        "place_direction": place_direction,
        "placement_criterion": criterion,
        "task_description": (task_description or "").strip() or None,
        "axis": "world_x_plus_is_right",
        "margins_m": {
            "wrt_object_initial": margin_wrt_initial,
            "wrt_table_center": margin_wrt_table,
        },
        "object_com_initial": [float(x) for x in np.asarray(object_com_initial).reshape(-1)[:3]],
        "object_com_final": [float(x) for x in np.asarray(object_com_final).reshape(-1)[:3]],
        "table_center_world": [float(x) for x in np.asarray(table_center_world).reshape(-1)[:3]],
        "deltas_m": ddetails,
        "predicates": named,
        "pddl_success_for_instruction": ok,
    }


def write_pddl_direction_verdict(
    output_dir: Path | str,
    **kwargs: Any,
) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = build_verdict_dict(**kwargs)
    path = out / "pddl_direction_verdict.json"
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def write_episode_verdict(
    output_dir: Path | str,
    *,
    pddl_verdict_path: Path | str | None,
    question_history: List[Dict[str, Any]],
    main_task: str = "main_two_round_pick_place",
) -> Path:
    """
    Single summary file: main placement vs PDDL-style predicate success + floating VQA log.

    - ``pddl_success_for_instruction`` in ``pddl_direction_verdict.json`` is the canonical
      pass/fail for the instructed left/right placement.
    - Entries in question_history with ``floating: true`` are auxiliary; validate against
      simulator geometry (or human labels), not the PDDL problem file, unless you extend it.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    floating = [q for q in question_history if q.get("floating")]
    data: Dict[str, Any] = {
        "schema": "openreal2sim.benchmark.episode_v1",
        "main_task": main_task,
        "placement_pddl_verdict": str(pddl_verdict_path) if pddl_verdict_path else None,
        "placement_success_field": (
            "pddl_success_for_instruction (uses placement_criterion: from_initial | table_side | both)"
        ),
        "floating_questions": floating,
        "question_type_counts": _count_types(question_history),
    }
    path = out / "episode_verdict.json"
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def _count_types(history: List[Dict[str, Any]]) -> Dict[str, int]:
    c: Dict[str, int] = {}
    for q in history:
        t = str(q.get("question_type", "unknown"))
        c[t] = c.get(t, 0) + 1
    return c
