# -*- coding: utf-8 -*-
"""
Demo simulation utilities - helper functions for IsaacLab demo scripts.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Any


def get_openreal2sim_root() -> Path:
    """Get the root directory of OpenReal2Sim project."""
    env_root = Path(str(Path.cwd()))
    if (env_root / "benchmark").exists() and (env_root / "openreal2sim").exists():
        return env_root
    return Path(__file__).resolve().parents[3]


def resolve_docker_paths_in_scene_dict(scene_dict: Dict[str, Any], base_dir: Path, key: str = "") -> None:
    """Resolve docker paths in scene dict."""
    for key_name in ["background", "objects"]:
        if key_name not in scene_dict:
            continue
        if key_name == "background":
            for path_key in ["usd", "registered"]:
                if path_key in scene_dict[key_name]:
                    scene_dict[key_name][path_key] = resolve_docker_path(
                        scene_dict[key_name][path_key], base_dir, key
                    )
        elif key_name == "objects":
            for obj_id, obj in scene_dict[key_name].items():
                for path_key in ["usd", "optimized"]:
                    if path_key in obj:
                        obj[path_key] = resolve_docker_path(obj[path_key], base_dir, key)


def resolve_docker_path(path_str: str, base_dir: Path, key: str = "") -> str:
    """Convert docker path to local path with proper file mapping."""
    if not isinstance(path_str, str):
        return path_str

    root = base_dir.resolve()
    path = path_str

    # Normalize absolute paths from other machines/checkouts into this repository root.
    for marker in ("/OpenReal2Sim/", "/VLM/"):
        if marker in path:
            rel = path.split(marker, 1)[1]
            path = str(root / rel)
            break

    if path.startswith("/app/"):
        path = str(root / path.removeprefix("/app/"))

    # Map outputs paths to tasks paths where files actually exist.
    if "/outputs/" in path and key:
        parts = path.split(f"/outputs/{key}/simulation/")
        if len(parts) > 1:
            filename = parts[1].split("/")[-1]
            if "background" in filename.lower():
                path = str(root / "tasks" / key / "background.usd")
            elif "signholder" in filename.lower() or "1_signholder" in filename.lower():
                path = str(root / "tasks" / key / "1_signholder_optimized.usd")
            else:
                if not Path(path).exists():
                    path = str(root / "tasks" / key / filename)

    return path


def load_sim_parameters(base_dir: Path, key: str) -> Dict[str, Any]:
    """
    Load simulation parameters from scene.json and transform to expected format.

    Args:
        base_dir: Base directory of the project
        key: Scene key (e.g., "video_00210")

    Returns:
        Dictionary containing simulation configuration
    """
    # Load scene.json
    scene_json_path = base_dir / "outputs" / key / "simulation" / "scene.json"
    if not scene_json_path.exists():
        raise FileNotFoundError(f"Scene JSON not found: {scene_json_path}")

    with open(scene_json_path, "r") as f:
        scene_dict = json.load(f)

    # Load task.json for robot pose
    task_json_path = base_dir / "tasks" / key / "task.json"
    if task_json_path.exists():
        with open(task_json_path, "r") as f:
            task_dict = json.load(f)
    else:
        task_dict = {}

    # Resolve docker paths in scene_dict
    resolve_docker_paths_in_scene_dict(scene_dict, base_dir, key)

    # Extract camera info
    camera = scene_dict.get("camera", {})
    cam_cfg = {
        "width": int(camera.get("width", 640)),
        "height": int(camera.get("height", 480)),
        "fx": camera.get("fx", 600),
        "fy": camera.get("fy", 600),
        "cx": camera.get("cx", 320),
        "cy": camera.get("cy", 240),
        "cam_orientation": list(camera.get("camera_heading_wxyz", [0.707, 0.0, 0.707, 0.0])),
        "camera_position": list(camera.get("camera_position", [0.8, -0.3, 0.7])),
        "camera_heading_wxyz": list(camera.get("camera_heading_wxyz", [0.707, 0.0, 0.707, 0.0])),
        "scene_info": {"move_to": list(camera.get("camera_position", [0.8, -0.3, 0.7]))},
    }

    # Extract robot info from task.json
    ref_traj = task_dict.get("reference_trajectory", [])
    if ref_traj and len(ref_traj) > 0:
        robot_pose = ref_traj[0].get("robot_pose", [0.5, 0.0, 0.08, 0.5, 0.0, 0.0, 0.866])
    else:
        robot_pose = [0.5, 0.0, 0.08, 0.5, 0.0, 0.0, 0.866]

    robot_usd_candidates = [
        base_dir / "third_party" / "IsaacLab" / "source" / "isaaclab_assets" / "models" / "robots" / "franka" / "franka.usd",
        Path("/opt/IsaacLab/source/isaaclab_assets/models/robots/franka/franka.usd"),
    ]
    robot_usd_path = next((str(p) for p in robot_usd_candidates if p.exists()), str(robot_usd_candidates[-1]))

    robot_cfg = {
        "robot_pose": robot_pose,
        "robot_cfg_list": [
            {"position": robot_pose[:3], "rotation": robot_pose[3:7]}
        ],
        "robot_usd_path": robot_usd_path,
    }

    # Demo cfg
    manip_object_id = str(scene_dict.get("manipulated_oid", "1"))
    objects_dict = scene_dict.get("objects", {})
    obj_data = objects_dict.get(manip_object_id, {}) or objects_dict.get(str(manip_object_id), {})

    # Prefer object-specific grasp/traj metadata from scene.json.
    grasp_path_in_scene = obj_data.get("grasps", "")
    if grasp_path_in_scene:
        grasp_path = resolve_docker_path(grasp_path_in_scene, base_dir, key)
    else:
        grasp_path = str(base_dir / "outputs" / key / "grasps" / f"{manip_object_id}_grasp.npz")

    traj_key = scene_dict.get("traj_key", "fdpose_trajs")
    traj_candidates = [
        obj_data.get("final_trajs"),
        obj_data.get(traj_key),
        obj_data.get("fdpose_trajs_recomputed"),
        obj_data.get("fdpose_trajs"),
        str(base_dir / "outputs" / key / "simulation" / f"{manip_object_id}_final_traj.npy"),
    ]
    traj_path = ""
    for candidate in traj_candidates:
        if not candidate:
            continue
        resolved = resolve_docker_path(str(candidate), base_dir, key)
        traj_path = resolved
        if Path(resolved).exists():
            break

    demo_cfg = {
        "manip_object_id": manip_object_id,
        "final_gripper_closed": scene_dict.get("gripper_closed", False),
        "task_type": scene_dict.get("task_type", "simple_pick_place"),
        "grasp_path": grasp_path,
        "traj_path": traj_path,
        "goal_offset": 0.03,
        # Keep deterministic grasp replay behavior for benchmark stability.
        "grasp_idx": 0,
        "grasp_pre": 0,
    }

    # Physics config
    physics_cfg = {
        "bg_physics": {
            "mass_props": {"mass": 100.0},
            "rigid_props": {"disable_gravity": True, "kinematic_enabled": True},
            "collision_props": {"collision_enabled": False}
        },
        "obj_physics": None,  # Will use defaults from scene
    }

    # Return with scene dict for init_scene_from_scene_dict
    return {
        "scene": scene_dict,  # Raw scene for init_scene_from_scene_dict
        "robot_cfg": robot_cfg,
        "cam_cfg": cam_cfg,
        "demo_cfg": demo_cfg,
        "physics_cfg": physics_cfg,
    }
