"""
Finger trajectory MCQ: which overlaid trajectory correctly traces the thumb-index
midpoint through the video?

Ground truth is extracted via WiLoR (hand mesh regression); WiLoR's bundled YOLO
detector is also used to confirm hand presence (no GroundingDINO needed).
Three distractors are generated geometrically:
  D1 Shifted  – GT translated by a random direction/magnitude
  D2 Warped   – GT endpoints kept, middle deflected by a random perpendicular bulge
  D3 Rotated  – GT rotated around its centroid by 40-120°

The annotated first frame (4 colored trajectories A-D) is shown to the VLM.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Default paths
# ---------------------------------------------------------------------------
_BENCHMARK_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _BENCHMARK_ROOT.parent
_THIRD_PARTY = _REPO_ROOT / "third_party"

DEFAULT_WILOR_DIR = str(_THIRD_PARTY / "WiLoR")

EXTRACTOR_SCRIPT = str(_BENCHMARK_ROOT / "scripts" / "extract_finger_trajectory.py")

# Fixed slot colors (BGR) — distinguish trajectories by color, not A/B/C/D labels
TRAJ_COLORS_BGR = [
    (0, 220, 0),     # green
    (0, 100, 255),   # orange
    (220, 0, 220),   # magenta
    (255, 180, 0),   # cyan
]
TRAJ_COLOR_NAMES = ["green", "orange", "magenta", "cyan"]

_TRAJ_COLORS_BGR = TRAJ_COLORS_BGR  # backward compat
_LABEL_FONT = cv2.FONT_HERSHEY_SIMPLEX


# ---------------------------------------------------------------------------
# Distractor generation
# ---------------------------------------------------------------------------

def _smooth_trajectory(pts: np.ndarray, window: int = 3) -> np.ndarray:
    if len(pts) < window:
        return pts.copy()
    smoothed = pts.copy().astype(np.float64)
    for _ in range(2):
        pad = np.pad(smoothed, ((window // 2, window // 2), (0, 0)), mode="edge")
        smoothed = np.array([pad[i : i + window].mean(axis=0) for i in range(len(pts))])
    return smoothed


def _clip_traj(pts: np.ndarray, W: int, H: int, margin: int = 20) -> np.ndarray:
    pts = pts.copy()
    pts[:, 0] = np.clip(pts[:, 0], margin, W - margin)
    pts[:, 1] = np.clip(pts[:, 1], margin, H - margin)
    return pts


def _shift_pixels(W: int, H: int, rng: np.random.Generator, frac_lo: float, frac_hi: float) -> float:
    """Random shift length as a fraction of the shorter image side."""
    return float(rng.uniform(frac_lo, frac_hi) * min(W, H))


def _make_reversed(gt: np.ndarray, W: int, H: int, rng: np.random.Generator) -> np.ndarray:
    """
    Reverse the GT trajectory (opposite motion direction).
    Offset perpendicular by ~25–40% of image height so it does not overlap GT.
    """
    reversed_traj = gt[::-1].copy()
    direction = gt[-1] - gt[0]
    length = np.linalg.norm(direction)
    if length > 1e-3:
        perp = np.array([-direction[1], direction[0]]) / length
        nudge = _shift_pixels(W, H, rng, 0.25, 0.40) * rng.choice([-1, 1])
        reversed_traj = reversed_traj + perp * nudge
    return _clip_traj(reversed_traj, W, H)


def _make_far_shifted(gt: np.ndarray, W: int, H: int, rng: np.random.Generator) -> np.ndarray:
    """
    Translate GT to a distant image region (~50–70% of short side), away from centroid.
    """
    centroid = gt.mean(axis=0)
    img_center = np.array([W / 2, H / 2])
    away = centroid - img_center
    away_len = np.linalg.norm(away)
    if away_len < 1e-3:
        away = np.array([1.0, 0.0])
    else:
        away /= away_len
    mag = _shift_pixels(W, H, rng, 0.50, 0.70)
    shifted = gt + away * mag * rng.choice([-1, 1])
    return _clip_traj(shifted, W, H)


def _make_perpendicular(gt: np.ndarray, W: int, H: int, rng: np.random.Generator) -> np.ndarray:
    """
    Perpendicular path, shifted to a parallel lane ~30–45% of short side from GT.
    """
    n = len(gt)
    centroid = gt.mean(axis=0)
    direction = gt[-1] - gt[0]
    length = np.linalg.norm(direction)
    if length < 1e-3:
        return _make_far_shifted(gt, W, H, rng)

    perp = np.array([-direction[1], direction[0]]) / length
    lane = _shift_pixels(W, H, rng, 0.30, 0.45) * rng.choice([-1, 1])
    extent = rng.uniform(0.8, 1.2) * length
    t = np.linspace(-extent / 2, extent / 2, n)
    bulge = rng.uniform(0.05, 0.15) * length * np.sin(np.linspace(0, np.pi, n))
    unit_dir = direction / length
    anchor = centroid + perp * lane
    new_traj = anchor + np.outer(t, perp) + np.outer(bulge, unit_dir)
    return _clip_traj(_smooth_trajectory(new_traj), W, H)


def build_shuffled_trajectory_mcq(
    first_frame_bgr: np.ndarray,
    gt_traj: np.ndarray,
    img_size_wh: Tuple[int, int],
    rng: np.random.Generator,
    num_distractors: int = 3,
) -> Tuple[np.ndarray, str, List[np.ndarray]]:
    """Return (annotated_bgr, ground_truth_color, shuffled_trajectories)."""
    distractors = generate_distractors(gt_traj, img_size_wh, rng, n_distractors=num_distractors)
    all_trajs = [gt_traj] + distractors
    order = rng.permutation(len(all_trajs))
    shuffled = [all_trajs[i] for i in order]
    gt_position = int(np.where(order == 0)[0][0])
    gt_color = TRAJ_COLOR_NAMES[gt_position]
    annotated = annotate_trajectories(first_frame_bgr, shuffled)
    return annotated, gt_color, shuffled


def generate_distractors(
    gt_traj: np.ndarray,
    img_size: Tuple[int, int],
    rng: np.random.Generator,
    n_distractors: int = 3,
) -> List[np.ndarray]:
    """
    Generate n_distractors trajectories that are clearly distinguishable from GT:
      D1 – Reversed: opposite direction, large perpendicular lane offset
      D2 – Far-shifted: whole path translated far across the image
      D3 – Perpendicular: different direction in a distant parallel lane
    """
    W, H = img_size
    makers = [_make_reversed, _make_far_shifted, _make_perpendicular]
    distractors = []
    for i in range(n_distractors):
        fn = makers[i % len(makers)]
        distractors.append(fn(gt_traj, W, H, rng))
    return distractors


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def _draw_trajectory(
    img: np.ndarray,
    pts: np.ndarray,
    color_bgr: Tuple[int, int, int],
    thickness: int = 4,
    dot_radius: int = 8,
) -> np.ndarray:
    """Draw a polyline + direction arrow + start dot (color only, no text label)."""
    img = img.copy()
    ipts = pts.astype(np.int32)

    for i in range(len(ipts) - 1):
        cv2.line(img, tuple(ipts[i]), tuple(ipts[i + 1]), color_bgr, thickness, cv2.LINE_AA)

    if len(ipts) >= 2:
        cv2.arrowedLine(
            img, tuple(ipts[-2]), tuple(ipts[-1]),
            color_bgr, thickness + 1, cv2.LINE_AA, tipLength=0.35,
        )

    cv2.circle(img, tuple(ipts[0]), dot_radius + 2, (255, 255, 255), -1)
    cv2.circle(img, tuple(ipts[0]), dot_radius, color_bgr, -1)
    return img


def annotate_trajectories(
    first_frame_bgr: np.ndarray,
    trajectories: List[np.ndarray],
) -> np.ndarray:
    """Draw trajectories in fixed slot colors (green / orange / magenta / cyan)."""
    img = first_frame_bgr.copy()
    for traj, color in zip(trajectories, TRAJ_COLORS_BGR):
        img = _draw_trajectory(img, traj, color)
    return img


# ---------------------------------------------------------------------------
# Subprocess-based trajectory extraction
# ---------------------------------------------------------------------------

def extract_trajectory_from_video(
    video_path: str,
    conda_env: str = "wilor",
    wilor_dir: str = DEFAULT_WILOR_DIR,
    num_frames: int = 24,
    work_dir: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Run the WiLoR extraction script in the `wilor` conda env via subprocess.
    Hand presence is detected via WiLoR's bundled YOLO (no GroundingDINO needed).
    Returns the parsed JSON result dict, or None on failure.
    """
    tmpdir = work_dir or tempfile.mkdtemp(prefix="finger_traj_")
    os.makedirs(tmpdir, exist_ok=True)
    out_json = os.path.join(tmpdir, "trajectory.json")
    first_frame_out = os.path.join(tmpdir, "first_frame.png")

    cmd = [
        "conda", "run", "--no-capture-output", "-n", conda_env,
        "python", EXTRACTOR_SCRIPT,
        "--video", video_path,
        "--output", out_json,
        "--wilor_dir", wilor_dir,
        "--num_frames", str(num_frames),
        "--first_frame_out", first_frame_out,
    ]

    print(f"[finger_traj] Extracting trajectory from: {video_path}")
    try:
        subprocess.run(cmd, check=True, timeout=300)
    except subprocess.TimeoutExpired:
        print("[finger_traj] ERROR: extraction timed out (300s)")
        return None
    except subprocess.CalledProcessError as e:
        print(f"[finger_traj] ERROR: extraction script failed (returncode={e.returncode})")
        return None

    if not os.path.isfile(out_json):
        print("[finger_traj] ERROR: output JSON not found after extraction")
        return None

    with open(out_json) as f:
        result = json.load(f)

    result["_first_frame_bgr_path"] = first_frame_out
    return result


# ---------------------------------------------------------------------------
# Composite image builder
# ---------------------------------------------------------------------------

def build_composite_image(
    annotated_bgr: np.ndarray,
    video_path: str,
    frame_indices: List[int],
    n_context: int = 6,
) -> np.ndarray:
    """
    Build a vertical composite:
      TOP    – one row of n_context video frames, left→right in time order
      BOTTOM – annotated frame with trajectory candidates (A–D)

    Returns an RGB image ready to send to the VLM.
    """
    H, W = annotated_bgr.shape[:2]

    # Sample evenly from tracked frames; preserve chronological order
    if frame_indices:
        step = max(1, len(frame_indices) // n_context)
        sampled_idx = frame_indices[::step][:n_context]
    else:
        cap_tmp = cv2.VideoCapture(video_path)
        total = int(cap_tmp.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        cap_tmp.release()
        sampled_idx = [int(total * i / n_context) for i in range(n_context)]

    cap = cv2.VideoCapture(video_path)
    context_frames: List[np.ndarray] = []
    for fi in sampled_idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ret, f = cap.read()
        if ret:
            context_frames.append(f)
    cap.release()

    if not context_frames:
        return cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    n = len(context_frames)
    top_h = max(72, int(H * 0.36))
    cell_w = W // n
    top_cells = []
    for i, frame in enumerate(context_frames):
        cell = cv2.resize(frame, (cell_w, top_h))
        # Step label so temporal order is obvious (1 → n, left to right)
        label = f"t{i + 1}"
        cv2.putText(
            cell, label, (8, top_h - 10), _LABEL_FONT, 0.7, (0, 0, 0), 3, cv2.LINE_AA,
        )
        cv2.putText(
            cell, label, (8, top_h - 10), _LABEL_FONT, 0.7, (255, 255, 255), 1, cv2.LINE_AA,
        )
        if i < n - 1:
            cv2.arrowedLine(
                cell, (cell_w - 28, top_h // 2), (cell_w - 8, top_h // 2),
                (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.5,
            )
        top_cells.append(cell)

    top_row = np.hstack(top_cells)
    if top_row.shape[1] < W:
        pad = np.zeros((top_h, W - top_row.shape[1], 3), dtype=np.uint8)
        top_row = np.hstack([top_row, pad])
    elif top_row.shape[1] > W:
        top_row = top_row[:, :W]

    sep = np.full((4, W, 3), 200, dtype=np.uint8)
    composite_bgr = np.vstack([top_row, sep, annotated_bgr])
    return cv2.cvtColor(composite_bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# VLM MCQ
# ---------------------------------------------------------------------------

def _parse_color_response(response: str, valid_colors: Sequence[str]) -> Optional[str]:
    import re

    valid = {c.lower() for c in valid_colors}
    aliases = {
        "GREEN": "green",
        "ORANGE": "orange",
        "MAGENTA": "magenta",
        "PURPLE": "magenta",
        "PINK": "magenta",
        "CYAN": "cyan",
        "BLUE": "cyan",
        "LIGHT BLUE": "cyan",
    }
    text = response.upper()
    for name in valid_colors:
        if re.search(rf"\b{re.escape(name.upper())}\b", text):
            return name.lower()
    for alias, canonical in aliases.items():
        if alias in text and canonical in valid:
            return canonical
    # Legacy: A-D maps to fixed color slots
    letter_to_color = dict(zip("ABCD", TRAJ_COLOR_NAMES))
    m = re.search(r"ANSWER[:\s]+([A-D])", text)
    if m and letter_to_color.get(m.group(1), "").lower() in valid:
        return letter_to_color[m.group(1)].lower()
    for t in reversed(re.findall(r"\b([A-D])\b", text)):
        c = letter_to_color.get(t, "").lower()
        if c in valid:
            return c
    return None


def run_finger_trajectory_question(
    pipeline: Any,
    video_path: str,
    output_dir: Optional[str] = None,
    rng: Optional[np.random.Generator] = None,
    conda_env: str = "wilor",
    wilor_dir: str = DEFAULT_WILOR_DIR,
    num_frames: int = 24,
    num_distractors: int = 3,
) -> bool:
    """
    Run the finger-trajectory MCQ and append to pipeline.question_history.

    Args:
        pipeline:    BenchmarkPipeline instance (needs ``_query_vlm`` and ``question_history``).
        video_path:  Path to the input video.
        output_dir:  Where to save annotated images.

    Returns:
        True if the question was run successfully (regardless of VLM correctness).
    """
    if rng is None:
        rng = np.random.default_rng()

    # --- Step 1: extract GT trajectory ---
    result = extract_trajectory_from_video(
        video_path=video_path,
        conda_env=conda_env,
        wilor_dir=wilor_dir,
        num_frames=num_frames,
    )
    if result is None:
        print("    [INFO] finger_traj: extraction failed, skipping")
        return False
    if not result.get("hand_detected", False):
        print("    [INFO] finger_traj: no hand detected in video, skipping")
        return False

    raw_traj = result.get("trajectory", [])
    if len(raw_traj) < 3:
        print(f"    [INFO] finger_traj: only {len(raw_traj)} points, skipping")
        return False

    gt_traj = np.array(raw_traj, dtype=np.float64)
    img_size_wh = tuple(result.get("img_size", [640, 480]))  # (W, H)

    # --- Step 2: load first frame ---
    first_frame_path = result.get("_first_frame_bgr_path", "")
    if not os.path.isfile(first_frame_path):
        print("    [INFO] finger_traj: first frame not found, skipping")
        return False
    first_frame_bgr = cv2.imread(first_frame_path)
    if first_frame_bgr is None:
        return False

    # --- Step 3–4: distractors, shuffle color slots, annotate ---
    annotated_bgr, gt_color, _shuffled_trajs = build_shuffled_trajectory_mcq(
        first_frame_bgr, gt_traj, img_size_wh, rng, num_distractors=num_distractors,
    )

    # --- Step 5: build composite image (annotated frame + video context frames) ---
    composite_rgb = build_composite_image(
        annotated_bgr, video_path, result.get("frame_indices", []), n_context=6
    )

    # --- Step 5b: save composite ---
    if output_dir is None and hasattr(pipeline, "output_dir"):
        output_dir = str(pipeline.output_dir)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        cv2.imwrite(
            os.path.join(output_dir, "finger_trajectory_annotated.png"),
            cv2.cvtColor(annotated_bgr, cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(
            os.path.join(output_dir, "finger_trajectory_composite.png"),
            cv2.cvtColor(composite_rgb, cv2.COLOR_RGB2BGR),
        )

    color_list = ", ".join(TRAJ_COLOR_NAMES)
    prompt = (
        "You are looking at a composite image.\n"
        "TOP ROW: Frames from the same video in chronological order (t1 → t6, left to right), "
        "showing how the hand moved while manipulating the object.\n"
        "BOTTOM PANEL: The first frame with four colored trajectories "
        f"({color_list}). Each color is a candidate path for the midpoint between the "
        "thumb tip and index fingertip.\n\n"
        "Study the hand motion in the top row, then decide which colored trajectory "
        "in the bottom panel matches that motion.\n\n"
        f"Answer with a single color name only ({color_list})."
    )

    try:
        response = pipeline._query_vlm(composite_rgb, prompt)  # noqa: SLF001
    except Exception as e:
        print(f"    [WARN] finger_traj VLM query failed: {e}")
        return False

    pred_color = _parse_color_response(response, TRAJ_COLOR_NAMES)
    correct = pred_color == gt_color

    print(
        f"    [INFO] finger_traj MCQ: gt={gt_color} pred={pred_color} correct={correct}"
    )

    entry: Dict[str, Any] = {
        "question_type": "finger_trajectory",
        "floating": True,
        "ground_truth_note": "WiLoR thumb-index midpoint trajectory from video",
        "question": "Which colored trajectory correctly traces the thumb-index midpoint?",
        "colors": list(TRAJ_COLOR_NAMES),
        "ground_truth_color": gt_color,
        "predicted_color": pred_color,
        "correct": correct,
        "raw_response": response,
        "trajectory_length": len(raw_traj),
        "img_size": list(img_size_wh),
        "video_path": video_path,
    }
    pipeline.question_history.append(entry)
    return True


# ---------------------------------------------------------------------------
# Standalone usage for quick testing
# ---------------------------------------------------------------------------

def run_standalone(video_path: str, output_dir: str = "output/finger_traj_test") -> None:
    """
    Test the trajectory extraction + visualization without a full pipeline.
    Saves the annotated first frame to output_dir.
    """
    rng = np.random.default_rng(42)
    result = extract_trajectory_from_video(video_path, num_frames=24)

    if result is None or not result.get("hand_detected"):
        print("No hand detected or extraction failed.")
        return

    raw_traj = result.get("trajectory", [])
    print(f"Extracted {len(raw_traj)} trajectory points.")

    gt_traj = np.array(raw_traj, dtype=np.float64)
    img_size_wh = tuple(result.get("img_size", [640, 480]))
    distractors = generate_distractors(gt_traj, img_size_wh, rng)

    all_trajs = [gt_traj] + distractors
    order = rng.permutation(len(all_trajs))
    shuffled = [all_trajs[i] for i in order]
    gt_pos = int(np.where(order == 0)[0][0])
    print(f"GT is {TRAJ_COLOR_NAMES[gt_pos]} trajectory")

    first_frame_path = result.get("_first_frame_bgr_path", "")
    first_frame = cv2.imread(first_frame_path) if os.path.isfile(first_frame_path) else np.zeros((480, 640, 3), dtype=np.uint8)

    annotated_bgr = annotate_trajectories(first_frame, shuffled)
    composite_rgb = build_composite_image(
        annotated_bgr, video_path, result.get("frame_indices", []), n_context=6
    )

    os.makedirs(output_dir, exist_ok=True)
    cv2.imwrite(os.path.join(output_dir, "annotated.png"), annotated_bgr)
    composite_path = os.path.join(output_dir, "composite.png")
    cv2.imwrite(composite_path, cv2.cvtColor(composite_rgb, cv2.COLOR_RGB2BGR))
    print(f"Saved composite image to {composite_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Standalone test for finger trajectory MCQ")
    parser.add_argument("video", help="Path to input video")
    parser.add_argument("--output_dir", default="output/finger_traj_test")
    args = parser.parse_args()
    run_standalone(args.video, args.output_dir)
