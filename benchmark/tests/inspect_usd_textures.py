"""Dump UsdUVTexture file inputs (raw + resolved + exists) for given USD files.

Launches a headless Isaac app so the real USD resolver is used.

Usage:
    python benchmark/tests/inspect_usd_textures.py <usd_path> [<usd_path> ...]
"""
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("usds", nargs="+")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import os
from pxr import Usd, UsdShade, Sdf

for usd_path in args.usds:
    print(f"\n########## {usd_path} ##########")
    if not os.path.exists(usd_path):
        print("  [MISSING FILE]")
        continue
    stage = Usd.Stage.Open(usd_path)
    n_tex = 0
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Shader":
            continue
        sh = UsdShade.Shader(prim)
        sid = sh.GetIdAttr().Get()
        for inp in sh.GetInputs():
            tn = inp.GetTypeName()
            if tn == Sdf.ValueTypeNames.Asset:
                val = inp.Get()
                raw = getattr(val, "path", None)
                resolved = getattr(val, "resolvedPath", None)
                exists = bool(resolved) and os.path.exists(resolved)
                n_tex += 1
                print(f"  [{prim.GetName()}] id={sid} {inp.GetBaseName()}")
                print(f"     raw      = {raw!r}")
                print(f"     resolved = {resolved!r}")
                print(f"     exists   = {exists}")
    print(f"  -> {n_tex} asset-valued shader inputs")

simulation_app.close()
