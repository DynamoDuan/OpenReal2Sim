"""
Left/right *instruction* evaluation as four independent boolean predicates.

This module lives at `benchmark/` (not under `sim_env/pddl/`) so `run_benchmark` can import it
without executing `pddl/__init__.py` (which pulls Isaac/Omni and breaks early startup).

The four T/F values are *not* an AND of the user goal: for instruction "right" the success
is right_to_initial AND right_part_of_table; for "left", left_to_initial AND left_part_of_table.

Frame of reference for "right":
    - If `camera_opencv_to_world` (4x4) is supplied, "right" = +x in the camera's image
      plane (OpenCV convention), so the verdict matches what a viewer sees in the video.
    - If omitted, falls back to the legacy "world +X = right" convention.
The choice is recorded in the JSON's `axis` field for downstream auditing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

Array = Union[np.ndarray, List[float]]


@dataclass
class FourPredicates:
    """Four independent checks in world +X (same convention as legacy verdict JSON)."""

    right_to_initial: bool
    right_part_of_table: bool
    left_to_initial: bool
    left_part_of_table: bool


def _project_to_camera_x(
    p_world: np.ndarray, camera_opencv_to_world: np.ndarray
) -> float:
    """Return the x component of `p_world` in the camera's OpenCV frame.

    OpenCV convention: camera +x = right in the image, +y = down, +z = into scene.
    Only the upper-left 3x3 rotation matters for direction; translation cancels out
    when we take differences of points, but for absolute table_center we still
    want the full 4x4 inverse.
    """
    cw = np.asarray(camera_opencv_to_world, dtype=np.float64)
    if cw.shape != (4, 4):
        raise ValueError(
            f"camera_opencv_to_world must be 4x4, got {cw.shape}"
        )
    wc = np.linalg.inv(cw)  # world -> camera
    p = np.asarray(p_world, dtype=np.float64).reshape(-1)[:3]
    p_h = np.concatenate([p, [1.0]])
    p_cam = wc @ p_h
    return float(p_cam[0])


def compute_four_predicates(
    object_com: Array,
    object_com_initial: Array,
    table_center: Array,
    margin_wrt_initial: float = 0.05,
    margin_wrt_table: float = 0.03,
    camera_opencv_to_world: Optional[Array] = None,
) -> tuple[FourPredicates, Dict[str, float]]:
    """
    Compute the four directional predicates.

    Axis convention:
      - If `camera_opencv_to_world` is supplied, "right" = +x in the camera image
        (what the viewer sees in the rendered video).
      - If omitted, falls back to "world +x = right" (legacy).

    The "x" used in dx_init / dx_table is the chosen axis's coordinate.
    """
    if camera_opencv_to_world is not None:
        cw = np.asarray(camera_opencv_to_world, dtype=np.float64)
        x_of = lambda p: _project_to_camera_x(p, cw)
    else:
        x_of = lambda p: float(np.asarray(p, dtype=np.float64).reshape(-1)[0])

    dx_init = x_of(object_com) - x_of(object_com_initial)
    dx_table = x_of(object_com) - x_of(table_center)

    p = FourPredicates(
        right_to_initial=dx_init > margin_wrt_initial,
        right_part_of_table=dx_table > margin_wrt_table,
        left_to_initial=dx_init < -margin_wrt_initial,
        left_part_of_table=dx_table < -margin_wrt_table,
    )
    details = {
        "dx_init": dx_init,
        "dx_table": dx_table,
        "axis_frame": "camera_opencv_x" if camera_opencv_to_world is not None else "world_x",
    }
    return p, details


def pddl_success_for_instruction(
    direction: str,
    p: FourPredicates,
) -> bool:
    d = (direction or "").strip().lower()
    if d == "right":
        return p.right_to_initial and p.right_part_of_table
    if d == "left":
        return p.left_to_initial and p.left_part_of_table
    raise ValueError(f"direction must be 'left' or 'right', got {direction!r}")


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
    camera_opencv_to_world: Optional[Array] = None,
) -> Dict[str, Any]:
    p, ddetails = compute_four_predicates(
        object_com_final,
        object_com_initial,
        table_center_world,
        margin_wrt_initial=margin_wrt_initial,
        margin_wrt_table=margin_wrt_table,
        camera_opencv_to_world=camera_opencv_to_world,
    )
    ok = pddl_success_for_instruction(place_direction, p)
    return {
        "place_direction": place_direction,
        "axis": "camera_image_x_plus_is_right" if camera_opencv_to_world is not None else "world_x_plus_is_right",
        "margins_m": {
            "wrt_object_initial": margin_wrt_initial,
            "wrt_table_center": margin_wrt_table,
        },
        "object_com_initial": [float(x) for x in np.asarray(object_com_initial).reshape(-1)[:3]],
        "object_com_final": [float(x) for x in np.asarray(object_com_final).reshape(-1)[:3]],
        "table_center_world": [float(x) for x in np.asarray(table_center_world).reshape(-1)[:3]],
        "deltas_m": ddetails,
        "predicates": {
            "right_to_initial": p.right_to_initial,
            "right_part_of_table": p.right_part_of_table,
            "left_to_initial": p.left_to_initial,
            "left_part_of_table": p.left_part_of_table,
        },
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
        "placement_success_field": "pddl_success_for_instruction (inside pddl_direction_verdict.json)",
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
