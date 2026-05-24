"""Single source of truth for object identity across questions.

Resolves the three identities that were previously looked up ad-hoc and drifted
out of sync:
  - prim name   (e.g. "object_01")  -> what the segmentation labels use
  - object id   (e.g. "2")          -> task.json manipulated_oid
  - display name(e.g. "pen")        -> what the VLM should see in prompts

Build once from ``task_config`` (after the scene is initialized) and reuse for
Q1 (grasp), Q3 (point labeling) and Q2 (spatial relation).
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def build_object_map(task_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Build the canonical object-identity map from a task config.

    Returns a dict with:
      by_prim:          {prim_name: display_name}   e.g. {"object_01": "pen"}
      by_oid:           {oid: display_name}          e.g. {"2": "pen"}
      manipulated_oid:  str
      manipulated_prim: str | None
      manipulated_name: str | None
    """
    empty = {
        "by_prim": {},
        "by_oid": {},
        "manipulated_oid": "",
        "manipulated_prim": None,
        "manipulated_name": None,
    }
    if not task_config:
        return empty

    # Prim-name resolution needs the initialized scene context; degrade gracefully.
    try:
        from benchmark.sim_env.sim_env_factory_demo import get_prim_name_from_oid
    except Exception:  # noqa: BLE001
        get_prim_name_from_oid = None  # type: ignore

    by_prim: Dict[str, str] = {}
    by_oid: Dict[str, str] = {}
    for o in task_config.get("objects", []) or []:
        if not isinstance(o, dict):
            continue
        oid = str(o.get("object_id"))
        name = str(o.get("object_name") or "object")
        by_oid[oid] = name
        if get_prim_name_from_oid is not None:
            try:
                prim = get_prim_name_from_oid(oid)
                if prim:
                    by_prim[prim] = name
            except Exception:  # noqa: BLE001
                pass

    moid = str(task_config.get("manipulated_oid", "")).strip()
    manip_prim = None
    if moid and get_prim_name_from_oid is not None:
        try:
            manip_prim = get_prim_name_from_oid(moid)
        except Exception:  # noqa: BLE001
            manip_prim = None

    return {
        "by_prim": by_prim,
        "by_oid": by_oid,
        "manipulated_oid": moid,
        "manipulated_prim": manip_prim,
        "manipulated_name": by_oid.get(moid),
    }
