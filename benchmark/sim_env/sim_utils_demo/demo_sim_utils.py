# -*- coding: utf-8 -*-
"""
Demo simulation utilities - helper functions for IsaacLab demo scripts.
"""

from __future__ import annotations
import json
import shutil
from pathlib import Path
from typing import Dict, Any


def get_openreal2sim_root() -> Path:
    """Get the root directory of OpenReal2Sim project."""
    # Prefer cwd if it looks like the repo root; fall back to the known symlink.
    cwd = Path.cwd()
    if (cwd / "benchmark").is_dir() and ((cwd / "tasks").is_dir() or (cwd / "ok_task").is_dir()):
        return cwd
    return Path("/home/peiqiduan/OpenReal2Sim")


def find_tasks_dir(base_dir: Path, key: str) -> Path:
    """Locate the folder that contains ``key/task.json`` under *base_dir*."""
    for name in ("ok_task", "tasks"):
        candidate = base_dir / name
        if (candidate / key / "task.json").exists():
            return candidate
    return base_dir / "tasks"


def resolve_docker_paths_in_scene_dict(
    scene_dict: Dict[str, Any],
    base_dir: Path,
    key: str = "",
    tasks_dir: Path | None = None,
) -> None:
    """Resolve docker paths in scene dict."""
    if tasks_dir is None and key:
        tasks_dir = find_tasks_dir(base_dir, key)
    for key_name in ["background", "objects"]:
        if key_name not in scene_dict:
            continue
        if key_name == "background":
            for path_key in ["usd", "registered"]:
                if path_key in scene_dict[key_name]:
                    scene_dict[key_name][path_key] = resolve_docker_path(
                        scene_dict[key_name][path_key], key, tasks_dir=tasks_dir
                    )
        elif key_name == "objects":
            for obj_id, obj in scene_dict[key_name].items():
                for path_key in ["usd", "optimized"]:
                    if path_key in obj:
                        obj[path_key] = resolve_docker_path(obj[path_key], key, tasks_dir=tasks_dir)


def resolve_docker_path(
    path_str: str,
    key: str = "",
    tasks_dir: Path | str | None = None,
) -> str:
    """Convert docker / legacy paths to local paths under *tasks_dir*."""
    if not isinstance(path_str, str):
        return path_str

    root = get_openreal2sim_root()
    if tasks_dir is None:
        tasks_dir = find_tasks_dir(root, key) if key else root / "tasks"
    tasks_dir = Path(tasks_dir)

    # Legacy absolute task paths -> canonical docker task paths.
    for prefix in (
        "/data/peiqiduan/OpenReal2Sim/tasks/",
        "/home/peiqiduan/OpenReal2Sim/tasks/",
        "/data/peiqiduan/OpenReal2Sim/ok_task/",
        "/home/peiqiduan/OpenReal2Sim/ok_task/",
    ):
        if path_str.startswith(prefix):
            path_str = "/app/tasks/" + path_str[len(prefix):]
            break

    # /app/tasks/{key}/file -> {tasks_dir}/{key}/file
    if path_str.startswith("/app/tasks/"):
        suffix = path_str[len("/app/tasks/"):]
        return str(tasks_dir / suffix)

    # Other docker paths under /app/ -> repo root.
    if path_str.startswith("/app/"):
        return str(root / path_str[len("/app/"):])

    # Legacy repo-root absolute paths (outputs, etc.).
    for prefix in (
        "/data/peiqiduan/OpenReal2Sim/",
        "/home/peiqiduan/OpenReal2Sim/",
    ):
        if path_str.startswith(prefix):
            return str(root / path_str[len(prefix):])

    # scene.json outputs/{key}/simulation/*.usd -> tasks_dir/{key}/
    if key and f"/outputs/{key}/simulation/" in path_str:
        filename = path_str.split("/")[-1]
        task_key_dir = tasks_dir / key
        if "background" in filename.lower():
            return str(task_key_dir / "background.usd")
        candidate = task_key_dir / filename
        if candidate.exists():
            return str(candidate)

    return path_str


def _resolve_asset_path(path_str: str, key: str, tasks_dir: Path) -> str:
    """Resolve a docker asset path.

    Texture paths are written as ../textures/<name> because the fixed USD is
    always one level inside the task dir (task_dir/fixed_usd/X.usd), so
    ../textures/ correctly points to task_dir/textures/.
    """
    from pathlib import PurePosixPath
    if "textures/" in path_str:
        try:
            parts = PurePosixPath(path_str).parts
            tex_idx = list(parts).index("textures")
            return "../" + "/".join(parts[tex_idx:])
        except (ValueError, IndexError):
            pass
    return resolve_docker_path(path_str, key, tasks_dir=tasks_dir)


def _rewrite_usd_docker_assets(
    stage,
    key: str,
    tasks_dir: Path,
) -> bool:
    """Rewrite /app/ asset paths inside an opened USD stage. Returns True if modified."""
    try:
        from pxr import Sdf
    except ImportError:
        return False

    changed = False
    for prim in stage.Traverse():
        for attr in prim.GetAttributes():
            type_name = attr.GetTypeName()
            if type_name == "asset":
                val = attr.Get()
                if val and val.path and "/app/" in val.path:
                    new_path = _resolve_asset_path(val.path, key, tasks_dir)
                    if new_path != val.path:
                        attr.Set(Sdf.AssetPath(new_path))
                        changed = True
            elif type_name == "asset[]":
                vals = attr.Get() or []
                new_vals = []
                item_changed = False
                for val in vals:
                    if val and val.path and "/app/" in val.path:
                        new_path = _resolve_asset_path(val.path, key, tasks_dir)
                        new_vals.append(Sdf.AssetPath(new_path))
                        item_changed = True
                    else:
                        new_vals.append(val)
                if item_changed:
                    attr.Set(new_vals)
                    changed = True
    return changed


def _usd_has_docker_asset_paths(stage) -> bool:
    for prim in stage.Traverse():
        for attr in prim.GetAttributes():
            type_name = attr.GetTypeName()
            if type_name == "asset":
                val = attr.Get()
                if val and val.path and "/app/" in val.path:
                    return True
            elif type_name == "asset[]":
                for val in attr.Get() or []:
                    if val and val.path and "/app/" in val.path:
                        return True
    return False


def ensure_usd_docker_paths_fixed(
    usd_path: str,
    key: str = "",
    base_dir: Path | None = None,
    tasks_dir: Path | None = None,
) -> str:
    """
    Rewrite embedded /app/... texture/asset paths in a USD file for bare-metal runs.

    Cached copies are written to ``<task_dir>/fixed_usd/<name>.usd``.
    Requires pxr (available after Isaac AppLauncher starts).
    """
    src = Path(usd_path)
    if not src.is_file() or src.suffix.lower() not in {".usd", ".usda", ".usdc"}:
        return usd_path

    root = base_dir or get_openreal2sim_root()
    if tasks_dir is None:
        tasks_dir = find_tasks_dir(root, key) if key else root / "tasks"

    out_dir = src.parent / "fixed_usd"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / src.name
    if out_path.exists() and out_path.stat().st_mtime >= src.stat().st_mtime:
        return str(out_path)

    try:
        from pxr import Usd
    except ImportError:
        return usd_path

    try:
        probe = Usd.Stage.Open(str(src))
        if not probe:
            return usd_path
        if not _usd_has_docker_asset_paths(probe):
            return usd_path

        shutil.copy2(src, out_path)
        edit_stage = Usd.Stage.Open(str(out_path))
        if not edit_stage:
            return usd_path
        _rewrite_usd_docker_assets(edit_stage, key, Path(tasks_dir))
        edit_stage.GetRootLayer().Save()
        return str(out_path)
    except Exception as exc:
        print(f"[WARN] ensure_usd_docker_paths_fixed failed for {src}: {exc}")
        return usd_path


def load_task_json_sim_parameters(
    base_dir: Path,
    key: str,
    tasks_dir: Path | None = None,
) -> Dict[str, Any]:
    """
    Build sim cfgs from task.json only (same layout as sim_grasp_replay.load_junsoo_task_cfgs).

    Minimal scene: background + task.json objects only — required for json grasp poses to
    align with physics contact (full scene.json adds extra collision geometry).
    """
    from benchmark.sim_env.envs.running_cfg import get_simulation_config

    if tasks_dir is None:
        tasks_dir = find_tasks_dir(base_dir, key)
    task_json_path = tasks_dir / key / "task.json"
    if not task_json_path.exists():
        raise FileNotFoundError(f"task.json not found: {task_json_path}")

    with open(task_json_path, "r") as f:
        task = json.load(f)

    ref = task.get("reference_trajectory") or []
    if not ref:
        raise ValueError(f"No reference_trajectory in {task_json_path}")
    traj0 = ref[0]
    if not traj0.get("pregrasp_pose") or not traj0.get("grasp_pose"):
        raise ValueError(f"task.json missing pregrasp_pose/grasp_pose for {key}")

    def remap(path_str: str) -> str:
        return resolve_docker_path(path_str, key, tasks_dir=tasks_dir)

    def remap_usd(path_str: str) -> str:
        local = remap(path_str)
        return ensure_usd_docker_paths_fixed(
            local, key=key, base_dir=base_dir, tasks_dir=tasks_dir
        )

    bg_usd = remap_usd(task["background_cfg"]["background_usd_path"])
    objects_scene: Dict[str, Dict] = {}
    for obj in task["objects"]:
        oid = str(obj["object_id"])
        objects_scene[oid] = {"usd": remap_usd(obj["usd_path"])}

    scene_cfg = {
        "background": {"usd": bg_usd},
        "objects": objects_scene,
    }

    ci = task["camera_info"]
    cam_cfg = {
        "width": int(ci["width"]),
        "height": int(ci["height"]),
        "fx": float(ci["fx"]),
        "fy": float(ci["fy"]),
        "cx": float(ci["cx"]),
        "cy": float(ci["cy"]),
        "cam_orientation": list(ci["camera_heading_wxyz"]),
        "camera_position": list(ci["camera_position"]),
        "camera_heading_wxyz": list(ci["camera_heading_wxyz"]),
        "scene_info": {"move_to": list(ci["camera_position"])},
    }

    robot_pose = list(traj0["robot_pose"])
    manip_oid = str(task.get("manipulated_oid", list(objects_scene.keys())[-1]))

    robot_cfg = {
        "robot_pose": robot_pose,
        "robot_cfg_list": [{"position": robot_pose[:3], "rotation": robot_pose[3:7]}],
        "robot_usd_path": str(
            base_dir / "third_party/IsaacLab/source/isaaclab_assets/models/robots/franka/franka.usd"
        ),
    }

    physics_cfg = {
        "bg_physics": {
            "mass_props": {"mass": 100.0},
            "rigid_props": {"disable_gravity": True, "kinematic_enabled": True},
            "collision_props": {
                "collision_enabled": True,
                "contact_offset": 0.0015,
                "rest_offset": 0.0003,
            },
        },
        "obj_physics": None,
    }

    demo_cfg = {
        "manip_object_id": manip_oid,
        "final_gripper_closed": traj0.get("final_gripper_close", False),
        "task_type": task.get("task_type", "SIMPLE_PICK_PLACE"),
        "grasp_path": None,
        "traj_path": None,
        "grasp_idx": 0,
        "grasp_pre": 0.12,
        "goal_offset": 0.15,
    }

    sim_runtime = get_simulation_config(key)
    return {
        "scene_cfg": scene_cfg,
        "robot_cfg": robot_cfg,
        "cam_cfg": cam_cfg,
        "demo_cfg": demo_cfg,
        "physics_cfg": physics_cfg,
        "decimation": sim_runtime.decimation,
        "physics_freq": sim_runtime.physics_freq,
        "save_interval": sim_runtime.save_interval,
    }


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
    tasks_dir = find_tasks_dir(base_dir, key)
    task_json_path = tasks_dir / key / "task.json"
    if task_json_path.exists():
        with open(task_json_path, "r") as f:
            task_dict = json.load(f)
    else:
        task_dict = {}

    tasks_dir = find_tasks_dir(base_dir, key)

    # Resolve docker paths in scene_dict
    resolve_docker_paths_in_scene_dict(scene_dict, base_dir, key, tasks_dir=tasks_dir)
    if "background" in scene_dict and "usd" in scene_dict["background"]:
        scene_dict["background"]["usd"] = ensure_usd_docker_paths_fixed(
            scene_dict["background"]["usd"],
            key=key,
            base_dir=base_dir,
            tasks_dir=tasks_dir,
        )
    for obj_id, obj in scene_dict.get("objects", {}).items():
        if "usd" in obj:
            obj["usd"] = ensure_usd_docker_paths_fixed(
                obj["usd"],
                key=key,
                base_dir=base_dir,
                tasks_dir=tasks_dir,
            )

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

    robot_cfg = {
        "robot_pose": robot_pose,
        "robot_cfg_list": [
            {"position": robot_pose[:3], "rotation": robot_pose[3:7]}
        ],
        "robot_usd_path": str(base_dir / "third_party/IsaacLab/source/isaaclab_assets/models/robots/franka/franka.usd"),
    }

    # Demo cfg
    # Get grasp path from scene dict or use default
    obj_data = scene_dict.get("objects", {}).get("1", {})
    grasp_path_in_scene = obj_data.get("grasps", "")
    if grasp_path_in_scene:
        # Convert docker /app/ path or any absolute prefix to base_dir-relative path
        grasp_path = grasp_path_in_scene.replace("/app/outputs/", str(base_dir / "outputs") + "/")
        grasp_path = grasp_path.replace("/home/peiqiduan/OpenReal2Sim/outputs/", str(base_dir / "outputs") + "/")
    else:
        grasp_path = str(base_dir / "outputs" / key / "grasps" / "1_signholder_grasp.npz")

    demo_cfg = {
        "manip_object_id": scene_dict.get("manipulated_oid", "1"),
        "final_gripper_closed": scene_dict.get("gripper_closed", False),
        "task_type": scene_dict.get("task_type", "simple_pick_place"),
        "grasp_path": grasp_path,
        "traj_path": str(base_dir / "outputs" / key / "simulation" / "1_final_traj.npy"),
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
