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
_REPO_ROOT = Path(__file__).resolve().parent.parent
_THIRD_PARTY = _REPO_ROOT / "third_party"

DEFAULT_WILOR_DIR = str(_THIRD_PARTY / "WiLoR")

EXTRACTOR_SCRIPT = str(Path(__file__).parent / "scripts" / "extract_finger_trajectory.py")

# Trajectory drawing colors (BGR)
_TRAJ_COLORS_BGR = [
    (0, 220, 0),     # A – green  (GT candidate)
    (0, 100, 255),   # B – orange
    (220, 0, 220),   # C – magenta
    (255, 180, 0),   # D – cyan-blue
]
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


def _make_reversed(gt: np.ndarray, W: int, H: int, rng: np.random.Generator) -> np.ndarray:
    """
    Reverse the GT trajectory (opposite motion direction).
    Displaced to a nearby but distinct region so it doesn't overlap GT.
    """
    reversed_traj = gt[::-1].copy()
    # Small perpendicular nudge so it doesn't sit on top of GT
    direction = gt[-1] - gt[0]
    length = np.linalg.norm(direction)
    if length > 1e-3:
        perp = np.array([-direction[1], direction[0]]) / length
        nudge = rng.uniform(60, 120) * rng.choice([-1, 1])
        reversed_traj = reversed_traj + perp * nudge
    return _clip_traj(reversed_traj, W, H)


def _make_far_shifted(gt: np.ndarray, W: int, H: int, rng: np.random.Generator) -> np.ndarray:
    """
    Move GT to a clearly different region of the image (opposite quadrant).
    Shift magnitude: 30-50% of image dimension, away from GT centroid.
    """
    centroid = gt.mean(axis=0)
    # Direction from centroid toward image center, then flip
    img_center = np.array([W / 2, H / 2])
    away = centroid - img_center
    away_len = np.linalg.norm(away)
    if away_len < 1e-3:
        away = np.array([1.0, 0.0])
    else:
        away /= away_len
    # Push far in the opposite direction (toward and past the other side)
    mag = rng.uniform(0.30, 0.50) * min(W, H)
    shifted = gt + away * mag * rng.choice([-1, 1])
    return _clip_traj(shifted, W, H)


def _make_perpendicular(gt: np.ndarray, W: int, H: int, rng: np.random.Generator) -> np.ndarray:
    """
    Build a new trajectory that runs roughly perpendicular to GT,
    anchored near GT's midpoint. Clearly different direction.
    """
    n = len(gt)
    centroid = gt.mean(axis=0)
    direction = gt[-1] - gt[0]
    length = np.linalg.norm(direction)
    if length < 1e-3:
        return _make_far_shifted(gt, W, H, rng)

    # Perpendicular unit vector
    perp = np.array([-direction[1], direction[0]]) / length
    # Build a trajectory of same length along the perpendicular axis
    extent = rng.uniform(0.8, 1.2) * length
    t = np.linspace(-extent / 2, extent / 2, n)
    # Slight curve via a small sine bulge along the original direction
    bulge = rng.uniform(0.05, 0.20) * length * np.sin(np.linspace(0, np.pi, n))
    unit_dir = direction / length
    new_traj = centroid + np.outer(t, perp) + np.outer(bulge, unit_dir)
    return _clip_traj(_smooth_trajectory(new_traj), W, H)


def generate_distractors(
    gt_traj: np.ndarray,
    img_size: Tuple[int, int],
    rng: np.random.Generator,
    n_distractors: int = 3,
) -> List[np.ndarray]:
    """
    Generate n_distractors trajectories that are clearly distinguishable from GT:
      D1 – Reversed: same shape, opposite direction, slight perpendicular nudge
      D2 – Far-shifted: GT moved to a clearly different image region (other quadrant)
      D3 – Perpendicular: different direction entirely, anchored near GT midpoint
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
    label: str,
    thickness: int = 5,
    dot_radius: int = 10,
) -> np.ndarray:
    """Draw a polyline + arrow at end + start dot + bold label."""
    img = img.copy()
    ipts = pts.astype(np.int32)

    # Main polyline
    for i in range(len(ipts) - 1):
        cv2.line(img, tuple(ipts[i]), tuple(ipts[i + 1]), color_bgr, thickness, cv2.LINE_AA)

    # Arrow at the end to show direction
    if len(ipts) >= 2:
        cv2.arrowedLine(
            img, tuple(ipts[-2]), tuple(ipts[-1]),
            color_bgr, thickness + 1, cv2.LINE_AA, tipLength=0.4,
        )

    # Start dot (white halo + colored fill)
    cv2.circle(img, tuple(ipts[0]), dot_radius + 3, (255, 255, 255), -1)
    cv2.circle(img, tuple(ipts[0]), dot_radius, color_bgr, -1)

    # Label: place near midpoint of trajectory for clarity
    mid_idx = len(ipts) // 2
    lx = int(np.clip(ipts[mid_idx][0] + 12, 5, img.shape[1] - 40))
    ly = int(np.clip(ipts[mid_idx][1] - 12, 25, img.shape[0] - 5))
    # Bold black outline then colored text
    cv2.putText(img, label, (lx, ly), _LABEL_FONT, 1.8, (0, 0, 0), 8, cv2.LINE_AA)
    cv2.putText(img, label, (lx, ly), _LABEL_FONT, 1.8, color_bgr, 3, cv2.LINE_AA)
    return img


def annotate_trajectories(
    first_frame_bgr: np.ndarray,
    trajectories: List[np.ndarray],
    labels: List[str],
) -> np.ndarray:
    """Draw all trajectories onto the first frame. Returns annotated BGR image."""
    img = first_frame_bgr.copy()
    for traj, label, color in zip(trajectories, labels, _TRAJ_COLORS_BGR):
        img = _draw_trajectory(img, traj, color, label)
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
    Build a side-by-side composite:
      LEFT  – annotated first frame (full height, with 4 trajectories)
      RIGHT – grid of n_context video frames showing the hand in motion

    Returns an RGB image ready to send to the VLM.
    """
    H, W = annotated_bgr.shape[:2]

    # Sample evenly from the tracked frames (they have hands)
    if frame_indices:
        step = max(1, len(frame_indices) // n_context)
        sampled_idx = frame_indices[::step][:n_context]
    else:
        # Fall back: uniform sampling across whole video
        cap_tmp = cv2.VideoCapture(video_path)
        total = int(cap_tmp.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        cap_tmp.release()
        sampled_idx = [int(total * i / n_context) for i in range(n_context)]

    # Load frames
    cap = cv2.VideoCapture(video_path)
    context_frames = []
    for fi in sampled_idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ret, f = cap.read()
        if ret:
            context_frames.append(f)
    cap.release()

    if not context_frames:
        return cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    # Arrange context frames in a 2-column grid, each cell same height as annotated/n_rows
    n_cols = 2
    n_rows = (len(context_frames) + n_cols - 1) // n_cols
    cell_h = H // n_rows
    cell_w = int(cell_h * W / H)  # keep aspect ratio

    grid_rows = []
    for r in range(n_rows):
        row_cells = []
        for c in range(n_cols):
            idx = r * n_cols + c
            if idx < len(context_frames):
                cell = cv2.resize(context_frames[idx], (cell_w, cell_h))
            else:
                cell = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
            row_cells.append(cell)
        grid_rows.append(np.hstack(row_cells))

    # Pad grid to exactly H
    grid = np.vstack(grid_rows)
    if grid.shape[0] < H:
        pad = np.zeros((H - grid.shape[0], grid.shape[1], 3), dtype=np.uint8)
        grid = np.vstack([grid, pad])
    elif grid.shape[0] > H:
        grid = grid[:H]

    # Add a thin white separator
    sep = np.full((H, 4, 3), 200, dtype=np.uint8)
    composite_bgr = np.hstack([annotated_bgr, sep, grid])
    return cv2.cvtColor(composite_bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# VLM MCQ
# ---------------------------------------------------------------------------

def _parse_mcq_response(response: str, valid_labels: Sequence[str]) -> Optional[str]:
    import re

    valid_set = {lb.upper() for lb in valid_labels}
    text = response.upper()
    # Look for "answer: X" pattern first
    m = re.search(r"ANSWER[:\s]+([A-D])", text)
    if m and m.group(1) in valid_set:
        return m.group(1)
    # Fall back to last standalone letter
    tokens = re.findall(r"\b([A-D])\b", text)
    for t in reversed(tokens):
        if t in valid_set:
            return t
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

    # --- Step 3: generate distractors ---
    distractors = generate_distractors(gt_traj, img_size_wh, rng, n_distractors=num_distractors)

    # Shuffle GT position among A-D
    all_trajs = [gt_traj] + distractors
    order = rng.permutation(len(all_trajs))
    shuffled_trajs = [all_trajs[i] for i in order]
    gt_position = int(np.where(order == 0)[0][0])  # which slot holds the GT

    labels = [chr(ord("A") + i) for i in range(len(shuffled_trajs))]
    gt_label = labels[gt_position]

    # --- Step 4: annotate first frame ---
    annotated_bgr = annotate_trajectories(first_frame_bgr, shuffled_trajs, labels)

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

    # --- Step 6: VLM prompt (references both panels of the composite) ---
    prompt = (
        "You are looking at a composite image.\n"
        "LEFT PANEL: The first frame of a manipulation video. "
        f"Four colored trajectories labeled {', '.join(labels)} are drawn on it. "
        "Each trajectory is a candidate path for the midpoint between the "
        "thumb tip and index fingertip of the hand.\n"
        "RIGHT PANELS: Several frames sampled from the same video, showing how "
        "the hand actually moved while manipulating the object.\n\n"
        "Study the hand's motion in the right panels, then decide which trajectory "
        f"in the left panel — {', '.join(labels)} — matches that observed motion.\n\n"
        "Return exactly one line in this format:\n"
        "Answer: <A|B|C|D>\n"
        "Example: Answer: C"
    )

    try:
        response = pipeline._query_vlm(composite_rgb, prompt)  # noqa: SLF001
    except Exception as e:
        print(f"    [WARN] finger_traj VLM query failed: {e}")
        return False

    pred_label = _parse_mcq_response(response, labels)
    correct = pred_label == gt_label

    print(
        f"    [INFO] finger_traj MCQ: gt={gt_label} pred={pred_label} correct={correct}"
    )

    entry: Dict[str, Any] = {
        "question_type": "finger_trajectory",
        "floating": True,
        "ground_truth_note": "WiLoR thumb-index midpoint trajectory from video",
        "question": "Which trajectory (A/B/C/D) correctly traces the thumb-index midpoint?",
        "labels": labels,
        "ground_truth_label": gt_label,
        "predicted_label": pred_label,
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
    labels = [chr(ord("A") + i) for i in range(len(shuffled))]
    print(f"GT is trajectory {labels[gt_pos]}")

    first_frame_path = result.get("_first_frame_bgr_path", "")
    first_frame = cv2.imread(first_frame_path) if os.path.isfile(first_frame_path) else np.zeros((480, 640, 3), dtype=np.uint8)

    annotated_bgr = annotate_trajectories(first_frame, shuffled, labels)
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
