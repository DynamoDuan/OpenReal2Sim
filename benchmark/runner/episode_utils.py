"""Episode reset helpers for multi-VLM runs in one Isaac process."""

from __future__ import annotations

import re
import zlib
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

_PLACE_WORD_RE = re.compile(r"\bplace(?:d|s|ing)?\b", re.IGNORECASE)


def place_goal_screen_phrase(place_direction: str = "right") -> str:
    """Camera/screen-relative placement goal for VLM prompts (not world-frame left/right)."""
    d = (place_direction or "right").strip().lower()
    if d == "left":
        return "on the other side of the screen (to the left in the image)"
    return "on the other side of the screen (to the right in the image)"


def ensure_place_in_task_description(
    task_description: str,
    *,
    place_direction: str = "right",
    suffix: str | None = None,
) -> str:
    """Append a ground-placement clause when the description lacks any place* word."""
    td = (task_description or "").strip()
    if not td or _PLACE_WORD_RE.search(td):
        return td
    sep = "" if td.endswith((".", "!", "?")) else "."
    if suffix is None:
        goal = place_goal_screen_phrase(place_direction)
        suffix = f" Then place it on the ground {goal}."
    return f"{td}{sep}{suffix}"


def episode_seed(key: str, salt: int = 0) -> int:
    """Deterministic per-scene (+ optional salt for VLM index / tag) seed."""
    payload = f"{key}:{salt}" if salt else str(key)
    return zlib.crc32(payload.encode()) & 0xFFFFFFFF


def model_seed_salt(base_salt: int, model_index: int) -> int:
    """Per-model question seed salt within one multi-VLM scene run."""
    return int(base_salt) + int(model_index)


def clear_pipeline_run_state(pipeline: Any) -> None:
    """Drop per-episode VLM + question state before a rerun on the same sim."""
    pipeline.vlm_conversation_history.clear()
    pipeline.vlm_queries.clear()
    pipeline.question_history.clear()
    pipeline.execution_history.clear()
    pipeline.temporal_order_frames.clear()
    pipeline.grasping_snap = None

    pipeline.q1_rgb = None
    pipeline.q1_segmask = None
    pipeline.q1_depth = None
    pipeline.initial_depth = None
    pipeline.grasp_time_ee_pose = None
    pipeline.function_point_3d = None
    pipeline.placement_debug_points = None
    pipeline.obj_initial_quat = None

    for attr in (
        "grasp_offset_uv",
        "grasp_offset_depth",
        "com_offset",
        "recorded_com_offset",
        "q1_depth",
        "initial_depth",
    ):
        if hasattr(pipeline, attr):
            setattr(pipeline, attr, None)

    try:
        pipeline.manip.clear_mid_move_to_ik_hook()
    except Exception:
        pass


def reset_sim_stack(env: Any, manip: Any, robot_pose: torch.Tensor) -> None:
    """MDP reset + robot/task pose restore (same scene, fresh episode)."""
    try:
        env.reset()
    except Exception as e:
        print(f"    [WARN] env.reset(): {e}")
    manip.set_robot_pose(robot_pose)
    manip.reset()
    for _ in range(3):
        manip.step()


def park_robot_capture_q1_and_initial(
    pipeline: Any,
    manip: Any,
    *,
    robot_pose: torch.Tensor,
) -> None:
    """
    Park robot 20 m above scene for Q1 RGB, then restore pose and capture ``initial``.
    Same sequence as the first pass in ``simple_pick_place.run``.
    """
    _n = manip.num_envs
    _env_ids = torch.arange(_n, device=manip.sim.device, dtype=torch.long)
    _park_root = manip.robot.data.root_state_w[:, :7].clone()
    _park_root[:, 2] += 20.0
    manip.robot.write_root_pose_to_sim(_park_root, env_ids=_env_ids)
    manip.robot.write_root_velocity_to_sim(
        torch.zeros((_n, 6), device=manip.sim.device, dtype=torch.float32),
        env_ids=_env_ids,
    )
    manip.robot.write_data_to_sim()
    for _ in range(3):
        manip.step()

    _q1_cam = pipeline.get_camera_data()
    pipeline.q1_rgb = np.array(_q1_cam["rgb"], copy=True)
    _q1_seg = _q1_cam.get("segmask")
    pipeline.q1_segmask = np.array(_q1_seg, copy=True) if _q1_seg is not None else None
    _q1_dep = _q1_cam.get("depth")
    if _q1_dep is not None:
        _qd = np.array(_q1_dep, copy=True)
        pipeline.q1_depth = _qd.squeeze(-1) if _qd.ndim == 3 else _qd

    manip.reset()
    for _ in range(3):
        manip.step()
    _init_cam = pipeline.get_camera_data()
    pipeline.capture_temporal_order_frame("initial")
    _init_dep = _init_cam.get("depth")
    if _init_dep is not None:
        _id = np.array(_init_dep, copy=True)
        pipeline.initial_depth = _id.squeeze(-1) if _id.ndim == 3 else _id
    manip.set_robot_pose(robot_pose)


def make_vlm_output_dir(
    project_root: Path,
    key: str,
    output_tag: str,
    vlm_tag: str,
) -> Path:
    parts = [key]
    if (output_tag or "").strip():
        parts.append(output_tag.strip())
    if (vlm_tag or "").strip():
        parts.append(vlm_tag.strip())
    out = project_root / "benchmark" / "output" / "_".join(parts)
    out.mkdir(parents=True, exist_ok=True)
    return out


def vlm_tag_from_url(url: str, index: int) -> str:
    """Derive a filesystem-safe tag from a VLM server URL."""
    u = (url or "").strip().rstrip("/")
    if not u:
        return f"vlm{index}"
    host = u.split("://")[-1]
    host = host.replace(":", "_").replace("/", "_")
    return host[:48] or f"vlm{index}"
