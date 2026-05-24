#!/usr/bin/env python3
"""
Multi-VLM benchmark — one Isaac process, multiple HTTP VLM servers in sequence.

Each model gets a full episode rerun with sim reset, 20 m Q1 park, and shared
``seed_salt`` (default 0 for fair cross-model comparison). VLM inference stays server-side.

Usage:
    # Start one server per model (different ports):
    python benchmark/utils/vlm_server.py --port 5000 --model Qwen/Qwen2-VL-7B-Instruct
    python benchmark/utils/vlm_server.py --port 5001 --model Qwen/Qwen2-VL-2B-Instruct

    # Single-process multi-VLM run (issaclab env):
    python benchmark/run_multi_vlm_benchmark.py \\
        --key scene_00129 \\
        --vlm-urls http://localhost:5000,http://localhost:5001 \\
        --vlm-tags qwen7b,qwen2b \\
        --output-tag multi_vlm \\
        --closed-loop-placement --floating-at-settle --action-recognition
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parents[1]
_demo_dir = _project_root / "openreal2sim" / "simulation" / "isaaclab" / "demo"
sys.path.insert(0, str(_demo_dir))
sys.path.insert(0, str(_project_root / "third_party" / "IsaacLab" / "source" / "isaaclab"))
sys.path.insert(0, str(_project_root))

from isaaclab.app import AppLauncher


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Multi-VLM Benchmark Runner (one sim process)")

    parser.add_argument("--key", required=True, help="Task key, e.g. scene_00129")
    parser.add_argument(
        "--vlm-urls",
        required=True,
        help="Comma-separated VLM server URLs, e.g. http://localhost:5000,http://localhost:5001",
    )
    parser.add_argument(
        "--vlm-tags",
        default="",
        help="Optional comma-separated output tags (same length as --vlm-urls)",
    )
    parser.add_argument("--output-tag", default="multi_vlm", help="Shared output tag prefix")
    parser.add_argument("--seed-salt", type=int, default=0,
                        help="Episode seed salt for all VLMs (default 0 = fair comparison)")
    parser.add_argument("--config", default=None, metavar="FILE", help="YAML defaults")

    parser.add_argument("--placement-mode", default="ee_com_xy_ground")
    parser.add_argument("--place-direction", default="right", choices=["left", "right"])
    parser.add_argument("--pddl-margin-initial", type=float, default=0.05)
    parser.add_argument("--pddl-margin-table", type=float, default=0.03)

    parser.add_argument("--closed-loop-placement", action="store_true")
    parser.add_argument("--closed-loop-max-steps", type=int, default=8)
    parser.add_argument("--closed-loop-grid-n", type=int, default=8, choices=[5, 8, 10])
    parser.add_argument("--closed-loop-connectivity", type=int, default=4, choices=[4, 8])
    parser.add_argument("--wrist-rotation", action="store_true")
    parser.add_argument("--wrist-rotation-delta", type=float, default=45.0)

    parser.add_argument("--forward-dynamics", action="store_true")
    parser.add_argument("--forward-dynamics-debug", action="store_true")
    parser.add_argument("--action-recognition", action="store_true")
    parser.add_argument("--action-recognition-debug", action="store_true")
    parser.add_argument("--action-recognition-axis-experiment", action="store_true")
    parser.add_argument("--action-recognition-frequency", type=int, default=1)
    parser.add_argument("--floating-at-settle", action="store_true")
    parser.add_argument("--skip-vlm-health", action="store_true")

    AppLauncher.add_app_launcher_args(parser)
    return parser


def _load_yaml_defaults(path: str, parser: argparse.ArgumentParser) -> dict:
    import yaml
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    known = {a.dest for a in parser._actions}
    return {k: v for k, v in raw.items() if k in known}


def _split_csv(s: str) -> list[str]:
    return [x.strip() for x in (s or "").split(",") if x.strip()]


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.config:
        parser.set_defaults(**_load_yaml_defaults(args.config, parser))
        args = parser.parse_args()

    args.headless = True
    args.enable_cameras = True

    vlm_urls = _split_csv(args.vlm_urls)
    vlm_tags = _split_csv(args.vlm_tags) or None

    simulation_app = None
    ret = 1
    try:
        app_launcher = AppLauncher(vars(args))
        simulation_app = app_launcher.app
        sim_device = getattr(args, "device", "cuda:0")

        from benchmark.runner.tasks.simple_pick_place import run_multi_vlm

        ret = run_multi_vlm(
            key=args.key,
            vlm_urls=vlm_urls,
            vlm_tags=vlm_tags,
            check_vlm_health=not bool(args.skip_vlm_health),
            placement_mode=args.placement_mode,
            place_direction=args.place_direction,
            pddl_margin_initial=args.pddl_margin_initial,
            pddl_margin_table=args.pddl_margin_table,
            output_tag=args.output_tag,
            sim_device=sim_device,
            forward_dynamics_flag=bool(args.forward_dynamics),
            forward_dynamics_debug=bool(args.forward_dynamics_debug),
            action_recognition_flag=bool(args.action_recognition),
            action_recognition_frequency=int(args.action_recognition_frequency),
            action_recognition_debug=bool(args.action_recognition_debug),
            action_recognition_axis_experiment=bool(args.action_recognition_axis_experiment),
            closed_loop_placement=bool(args.closed_loop_placement),
            closed_loop_max_steps=int(args.closed_loop_max_steps or 8),
            closed_loop_grid_n=int(args.closed_loop_grid_n or 8),
            closed_loop_connectivity=int(args.closed_loop_connectivity or 4),
            floating_at_settle=bool(args.floating_at_settle),
            wrist_rotation=bool(args.wrist_rotation),
            wrist_rotation_deg=float(args.wrist_rotation_delta),
            seed_salt=int(args.seed_salt),
        )
    except Exception as e:
        import traceback
        print(f"\n[FATAL ERROR] {e}")
        traceback.print_exc()
        ret = 1
    finally:
        if simulation_app is not None:
            print("\n[Cleanup] Closing simulation app...")
            try:
                simulation_app.close()
            except Exception:
                pass

    sys.exit(ret)


if __name__ == "__main__":
    main()
