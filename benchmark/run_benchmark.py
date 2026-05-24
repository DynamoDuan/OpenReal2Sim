#!/usr/bin/env python3
"""
Benchmark Runner — entry point.

Usage:
    python run_benchmark.py --key video_00210
    python run_benchmark.py --key video_00210 --forward-dynamics
    python run_benchmark.py --key scene_00204 --closed-loop-placement
    python run_benchmark.py --config my_run.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# ── sys.path setup (must happen before any isaaclab import) ──────────────────
_project_root = Path(__file__).resolve().parents[1]
_demo_dir = _project_root / "openreal2sim" / "simulation" / "isaaclab" / "demo"
sys.path.insert(0, str(_demo_dir))
sys.path.insert(0, str(_project_root / "third_party" / "IsaacLab" / "source" / "isaaclab"))
sys.path.insert(0, str(_project_root))

from isaaclab.app import AppLauncher


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("VLM Benchmark Runner")

    # ── Core ──────────────────────────────────────────────────────────────────
    parser.add_argument("--key", default="video_00210",
                        help="Task key, e.g. video_00210 or scene_00204")
    parser.add_argument("--vlm-url", default="http://localhost:5000",
                        help="VLM server URL")
    parser.add_argument("--output-tag", default="",
                        help="Appended to output dir name to avoid clobbering runs")
    parser.add_argument("--vlm-tag", default="",
                        help="VLM model tag appended to output dir (e.g. claude, gpt)")
    parser.add_argument("--seed-salt", type=int, default=0,
                        help="Episode seed salt for Q1/Q6 shuffles (use 0 for fair model comparison)")
    parser.add_argument("--config", default=None, metavar="FILE",
                        help="YAML config file — values are used as defaults, CLI flags override")

    # ── Placement ─────────────────────────────────────────────────────────────
    parser.add_argument("--placement-mode", default="ee_com_xy_ground",
                        choices=["ee", "ee_com_xy_ground", "pure_render",
                                 "pure_render_overlap", "pure_render_com_xy_ground"])
    parser.add_argument("--place-direction", default="right", choices=["left", "right"])
    parser.add_argument("--pddl-margin-initial", type=float, default=0.05,
                        help="World-X margin (m) vs initial object COM")
    parser.add_argument("--pddl-margin-table", type=float, default=0.03,
                        help="World-X margin (m) vs table center")

    # ── Closed-loop placement ─────────────────────────────────────────────────
    parser.add_argument("--closed-loop-placement", action="store_true")
    parser.add_argument("--closed-loop-max-steps", type=int, default=8)
    parser.add_argument("--closed-loop-grid-n", type=int, default=8, choices=[5, 8, 10])
    parser.add_argument("--closed-loop-connectivity", type=int, default=4, choices=[4, 8])
    parser.add_argument("--wrist-rotation", action="store_true",
                        help="Ask VLM whether to rotate wrist at each closed-loop step")
    parser.add_argument("--wrist-rotation-delta", type=float, default=45.0, metavar="DEG",
                        help="Wrist rotation increment in degrees per step (default 45)")

    # ── Optional question families ─────────────────────────────────────────────
    parser.add_argument("--forward-dynamics", action="store_true")
    parser.add_argument("--forward-dynamics-debug", action="store_true",
                        help="Save Q5 debug images (ref+arrow | GT panel | ref/GT overlay)")
    parser.add_argument("--action-recognition", action="store_true")
    parser.add_argument("--action-recognition-debug", action="store_true",
                        help="Save 3-panel Q4 debug images (before+dot / after+dot / arrows)")
    parser.add_argument("--action-recognition-axis-experiment", action="store_true",
                        help="Save axis candidate overlay (all EE+axis transforms) for Q4")
    parser.add_argument("--action-recognition-frequency", type=int, default=1, metavar="N",
                        help="Fire Q4 every N settle nodes (default 1 = every settle)")
    parser.add_argument("--floating-at-settle", action="store_true",
                        help="Run Q2–Q5 at settle nodes between moves (open-loop only)")
    parser.add_argument("--task-completion", action="store_true",
                        help="(deprecated, on by default) Q7 task completion at settle nodes")

    AppLauncher.add_app_launcher_args(parser)
    return parser


def _load_yaml_defaults(path: str, parser: argparse.ArgumentParser) -> dict:
    """Load YAML and return a dict of flag→value for known parser args."""
    import yaml
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    known = {a.dest for a in parser._actions}
    return {k: v for k, v in raw.items() if k in known}


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    # Apply YAML defaults (CLI flags win over YAML)
    if args.config:
        defaults = _load_yaml_defaults(args.config, parser)
        parser.set_defaults(**defaults)
        args = parser.parse_args()

    args.headless = True
    args.enable_cameras = True

    simulation_app = None
    ret = 1
    try:
        app_launcher = AppLauncher(vars(args))
        simulation_app = app_launcher.app

        sim_device = getattr(args, "device", "cuda:0")

        from benchmark.runner.tasks.simple_pick_place import run
        ret = run(
            key=args.key,
            vlm_url=args.vlm_url,
            placement_mode=args.placement_mode,
            place_direction=args.place_direction,
            pddl_margin_initial=args.pddl_margin_initial,
            pddl_margin_table=args.pddl_margin_table,
            output_tag=args.output_tag,
            vlm_tag=args.vlm_tag,
            seed_salt=int(args.seed_salt),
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
            task_completion_at_settle=bool(args.task_completion),
            wrist_rotation=bool(args.wrist_rotation),
            wrist_rotation_deg=float(args.wrist_rotation_delta),
        )

    except Exception as e:
        import traceback
        print(f"\n[FATAL ERROR] {e}")
        traceback.print_exc()
        ret = 1
    finally:
        try:
            from benchmark.sim_env.timing_utils import print_timing_summary
            print_timing_summary()
        except Exception:
            pass
        if simulation_app is not None:
            print("\n[Cleanup] Closing simulation app...")
            try:
                simulation_app.close()
            except Exception:
                pass

    sys.exit(ret)


if __name__ == "__main__":
    main()
