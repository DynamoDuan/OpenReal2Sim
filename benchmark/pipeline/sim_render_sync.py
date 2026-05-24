"""Align RTX camera readback with current PhysX articulation state."""

from __future__ import annotations

from typing import Any


def flush_settle_camera(manip: Any, *, fabric_steps: int = 1) -> None:
    """Force camera RGB/seg to match current ``body_state_w`` / EE pose.

    After ``render_off()`` settle blocks, physics tensors are current but RTX
    may still show stale USD transforms.  Runs a short Fabric sync
    (``sim.step(render=True)``) then forces camera readback — same idea as Q5
    ``_flush_rtx_camera_readback``.
    """
    if manip is None:
        return

    try:
        import torch
    except ImportError:
        torch = None

    cam = getattr(manip, "camera", None)
    if cam is not None and hasattr(cam, "_is_outdated"):
        try:
            cam._is_outdated.fill_(True)  # noqa: SLF001
        except Exception:  # noqa: BLE001
            pass

    dt = float(getattr(manip, "task_dt", getattr(manip, "sim_dt", 0.01)))
    sim_dt = float(getattr(manip, "sim_dt", dt))

    try:
        if hasattr(manip, "scene"):
            manip.scene.write_data_to_sim()
    except Exception:  # noqa: BLE001
        pass

    sim = getattr(manip, "sim", None)
    for _ in range(max(1, int(fabric_steps))):
        try:
            if sim is not None and hasattr(sim, "step"):
                sim.step(render=True)
            elif sim is not None and hasattr(sim, "render"):
                sim.render()
        except Exception:  # noqa: BLE001
            break

    try:
        manip.robot.update(dt=dt)
    except Exception:  # noqa: BLE001
        pass
    try:
        op = getattr(manip, "object_prim", None)
        if op is not None:
            op.update(dt=dt)
    except Exception:  # noqa: BLE001
        pass
    try:
        if hasattr(manip, "scene"):
            manip.scene.update(sim_dt)
    except Exception:  # noqa: BLE001
        pass

    if cam is not None and hasattr(cam, "update"):
        try:
            cam.update(dt, force_recompute=True)
        except TypeError:
            cam.update(dt)
        except Exception:  # noqa: BLE001
            pass

    if torch is not None:
        try:
            dev = str(getattr(sim, "device", ""))
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass

    if cam is not None:
        try:
            _ = cam.data
        except Exception:  # noqa: BLE001
            pass


def sync_after_render_off_block(
    manip: Any,
    *,
    gripper_open: bool = False,
    fabric_steps: int = 4,
) -> None:
    """One rendered hold step after ``render_off()``, then RTX camera flush.

    Mirrors closed-loop ``_settle``: physics tensors are current but RTX may
    still show stale USD until a rendered step + Fabric sync.
    """
    if manip is None:
        return
    try:
        if hasattr(manip, "wait"):
            manip.wait(gripper_open=gripper_open, steps=1)
    except Exception:  # noqa: BLE001
        pass
    flush_settle_camera(manip, fabric_steps=fabric_steps)
