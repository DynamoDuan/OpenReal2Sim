"""Recover missing textures for ok_task scenes that render white.

A scene renders white when its ``fixed_usd/*.usd`` reference ``../textures/<name>``
but ``ok_task/<scene>/textures/`` is empty. This extracts the embedded texture
from each scene's source GLB and writes it under the exact name the USD expects.

GLB -> USD mapping:
  background.usd          <- background.glb
  <N>_<obj>_optimized.usd <- object_<N>.glb

Usage:
  python benchmark/tests/recover_scene_textures.py --repo . --keys scene_00204 scene_00248
  python benchmark/tests/recover_scene_textures.py --repo . --all-empty   # every empty-textures scene
"""
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--repo", default=".")
parser.add_argument("--keys", nargs="*", default=[])
parser.add_argument("--all-empty", action="store_true")
parser.add_argument("--dry-run", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import re
from pathlib import Path
import numpy as np
from PIL import Image
import trimesh
from pxr import Usd, UsdShade, Sdf

repo = Path(args.repo).resolve()
oktask = repo / "ok_task"


def find_empty_texture_scenes():
    out = []
    for d in sorted(oktask.glob("*/")):
        if not (d / "task.json").exists():
            continue
        td = d / "textures"
        n = len(list(td.glob("*.png"))) if td.is_dir() else 0
        if n == 0:
            out.append(d.name)
    return out


def expected_texture_names(scene_dir: Path):
    """Map expected texture filename -> source GLB path, from fixed_usd refs."""
    mapping = {}
    fu = scene_dir / "fixed_usd"
    usds = sorted(fu.glob("*.usd")) if fu.is_dir() else sorted(scene_dir.glob("*.usd"))
    for usd in usds:
        stage = Usd.Stage.Open(str(usd))
        for prim in stage.Traverse():
            if prim.GetTypeName() != "Shader":
                continue
            sh = UsdShade.Shader(prim)
            for inp in sh.GetInputs():
                if inp.GetTypeName() != Sdf.ValueTypeNames.Asset:
                    continue
                val = inp.Get()
                if not (val and val.path and "textures" in val.path):
                    continue
                tex_name = Path(val.path).name
                # source GLB from the USD file name
                stem = usd.stem
                if stem == "background" or "background" in stem:
                    glb = scene_dir / "background.glb"
                else:
                    m = re.match(r"(\d+)_", stem)
                    glb = scene_dir / (f"object_{m.group(1)}.glb" if m else f"{stem}.glb")
                mapping[tex_name] = glb
    return mapping


def extract_image(glb: Path):
    s = trimesh.load(str(glb), process=False)
    geoms = list(s.geometry.values()) if isinstance(s, trimesh.Scene) else [s]
    for g in geoms:
        mat = getattr(getattr(g, "visual", None), "material", None)
        if mat is None:
            continue
        for attr in ("baseColorTexture", "image"):
            img = getattr(mat, attr, None)
            if img is not None:
                return img
    return None


keys = find_empty_texture_scenes() if args.all_empty else args.keys
print(f"[recover] scenes to process: {keys}")
summary = []
for key in keys:
    scene_dir = oktask / key
    if not scene_dir.is_dir():
        summary.append((key, "MISSING_DIR"))
        continue
    texdir = scene_dir / "textures"
    texdir.mkdir(exist_ok=True)
    try:
        mapping = expected_texture_names(scene_dir)
    except Exception as exc:
        summary.append((key, f"USD_READ_ERR:{exc}"))
        continue
    ok = 0
    fail = []
    for tex_name, glb in mapping.items():
        if not glb.exists():
            fail.append(f"{tex_name}<-{glb.name}(no glb)")
            continue
        img = extract_image(glb)
        if img is None:
            fail.append(f"{tex_name}<-{glb.name}(no tex)")
            continue
        if not args.dry_run:
            img.save(str(texdir / tex_name))
        ok += 1
    summary.append((key, f"ok={ok} fail={fail}"))
    print(f"[recover] {key}: ok={ok} fail={fail}")

print("\n===== SUMMARY =====")
for k, s in summary:
    print(f"  {k}: {s}")
simulation_app.close()
