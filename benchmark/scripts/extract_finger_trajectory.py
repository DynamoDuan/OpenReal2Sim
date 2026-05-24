"""
Extract thumb-index midpoint trajectory from a video using WiLoR.

Hand presence is checked using WiLoR's bundled YOLO detector (no GroundingDINO needed).

Run inside the `wilor` conda environment:
    conda run -n wilor python extract_finger_trajectory.py \
        --video VIDEO.mp4 \
        --output traj.json \
        --wilor_dir /path/to/third_party/WiLoR \
        [--num_frames 24]

Output JSON schema:
{
    "hand_detected": bool,
    "trajectory": [[x, y], ...],      # midpoint of thumb_tip + index_tip per frame
    "frame_indices": [int, ...],       # original video frame indices used
    "img_size": [W, H],
    "first_frame_rgb_path": str
}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

# MANO OpenPose joint order after WiLoR's mano_to_openpose remapping:
#   4 = thumb tip,  8 = index fingertip
THUMB_TIP_IDX = 4
INDEX_TIP_IDX = 8


def load_wilor_model(wilor_dir: str):
    sys.path.insert(0, wilor_dir)
    from wilor.models import load_wilor  # type: ignore

    ckpt = os.path.join(wilor_dir, "pretrained_models", "wilor_final.ckpt")
    cfg_path = os.path.join(wilor_dir, "pretrained_models", "model_config.yaml")

    # load_wilor hardcodes MANO paths as './third_party/WiLoR/mano_data/...'
    # so we must run from the project root that contains third_party/WiLoR/
    project_root = str(Path(wilor_dir).parent.parent)
    orig_cwd = os.getcwd()
    os.chdir(project_root)
    try:
        model, model_cfg = load_wilor(checkpoint_path=ckpt, cfg_path=cfg_path)
    finally:
        os.chdir(orig_cwd)
    return model, model_cfg


def load_yolo_detector(wilor_dir: str, device: torch.device):
    from ultralytics import YOLO  # type: ignore

    det_path = os.path.join(wilor_dir, "pretrained_models", "detector.pt")

    # ultralytics 8.x uses torch.load without weights_only; newer torch defaults to
    # weights_only=True which breaks loading.  Temporarily patch to use the old behavior.
    _orig_load = torch.load
    torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": False})
    try:
        model = YOLO(det_path).to(device)
    finally:
        torch.load = _orig_load
    return model


def detect_hands_yolo(detector, frame_bgr: np.ndarray, conf: float = 0.3):
    """Return (bboxes, is_right) or ([], []) if no hands."""
    detections = detector(frame_bgr, conf=conf, verbose=False)[0]
    bboxes, is_right = [], []
    for det in detections:
        bbox = det.boxes.data.cpu().detach().squeeze().numpy()
        is_right.append(float(det.boxes.cls.cpu().detach().squeeze().item()))
        bboxes.append(bbox[:4].tolist())
    return bboxes, is_right


def project_joints_2d(
    joints_3d: np.ndarray,
    cam_t: np.ndarray,
    focal_length: float,
    img_size: np.ndarray,
) -> np.ndarray:
    """Project 3D joints to 2D (same pinhole model as WiLoR's project_full_img)."""
    cx, cy = img_size[0] / 2.0, img_size[1] / 2.0
    pts = joints_3d.astype(np.float64) + cam_t[None, :]
    pts /= pts[:, 2:3]
    x2d = focal_length * pts[:, 0] + cx
    y2d = focal_length * pts[:, 1] + cy
    return np.stack([x2d, y2d], axis=1)


def run_wilor_frame(
    model,
    model_cfg,
    detector,
    frame_bgr: np.ndarray,
    device: torch.device,
) -> Optional[np.ndarray]:
    """
    Run WiLoR on a single frame.
    Returns [N_hands, 21, 2] 2D keypoints, or None if no hands detected.
    """
    from wilor.datasets.vitdet_dataset import ViTDetDataset  # type: ignore
    from wilor.utils import recursive_to  # type: ignore
    from wilor.utils.renderer import cam_crop_to_full  # type: ignore

    bboxes, is_right = detect_hands_yolo(detector, frame_bgr)
    if not bboxes:
        return None

    boxes = np.stack(bboxes)
    right = np.stack(is_right)
    dataset = ViTDetDataset(model_cfg, frame_bgr, boxes, right, rescale_factor=2.0)
    dl = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)

    all_kpts2d = []
    for batch in dl:
        batch = recursive_to(batch, device)
        with torch.no_grad():
            out = model(batch)

        multiplier = (2 * batch["right"] - 1)
        pred_cam = out["pred_cam"].clone()
        pred_cam[:, 1] = multiplier * pred_cam[:, 1]
        box_center = batch["box_center"].float()
        box_size = batch["box_size"].float()
        img_size = batch["img_size"].float()
        scaled_focal = model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * img_size.max()
        pred_cam_t = cam_crop_to_full(
            pred_cam, box_center, box_size, img_size, scaled_focal
        ).detach().cpu().numpy()

        for n in range(batch["img"].shape[0]):
            joints = out["pred_keypoints_3d"][n].detach().cpu().numpy()
            is_r = batch["right"][n].cpu().numpy()
            joints[:, 0] = (2 * is_r - 1) * joints[:, 0]
            cam_t = pred_cam_t[n]
            img_sz = img_size[n].cpu().numpy()
            fl = float(scaled_focal.item() if hasattr(scaled_focal, "item") else scaled_focal)
            kpts_2d = project_joints_2d(joints, cam_t, fl, img_sz)
            all_kpts2d.append(kpts_2d)

    return np.stack(all_kpts2d) if all_kpts2d else None  # [N, 21, 2]


def thumb_index_midpoint(kpts2d: np.ndarray) -> Tuple[float, float]:
    """Pick the first detected hand and return thumb-index tip midpoint."""
    hand = kpts2d[0]  # [21, 2]
    mid = (hand[THUMB_TIP_IDX] + hand[INDEX_TIP_IDX]) / 2.0
    return float(mid[0]), float(mid[1])


def sample_video_frames(
    video_path: str,
    num_frames: int = 24,
    frame_start: int = 0,
    frame_end: Optional[int] = None,
) -> List[Tuple[int, np.ndarray]]:
    """Uniformly sample up to num_frames (frame_idx, BGR) pairs in [frame_start, frame_end)."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0:
        frames, idx = [], 0
        while True:
            ret, f = cap.read()
            if not ret:
                break
            frames.append((idx, f))
            idx += 1
        cap.release()
        return frames

    end = total if frame_end is None else min(frame_end, total)
    start = max(0, min(frame_start, end - 1))
    span = max(1, end - start)
    indices = list(range(start, end))
    if len(indices) > num_frames:
        step = len(indices) / num_frames
        indices = [indices[int(i * step)] for i in range(num_frames)]

    result = []
    for fi in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ret, frame = cap.read()
        if ret:
            result.append((fi, frame))
    cap.release()
    return result


def find_hand_span_yolo(
    video_path: str,
    detector,
    conf: float = 0.25,
    max_probe: int = 80,
) -> Optional[Tuple[int, int]]:
    """Sparse YOLO scan; return (first_hand_frame, last_hand_frame) or None."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None
    step = max(1, total // max_probe)
    hand_indices: List[int] = []
    for fi in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ret, frame = cap.read()
        if not ret:
            continue
        bboxes, _ = detect_hands_yolo(detector, frame, conf=conf)
        if bboxes:
            hand_indices.append(fi)
    cap.release()
    if not hand_indices:
        return None
    pad = max(step * 2, 5)
    return max(0, hand_indices[0] - pad), min(total, hand_indices[-1] + pad)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--wilor_dir", required=True)
    parser.add_argument("--num_frames", type=int, default=24)
    parser.add_argument("--first_frame_out", default=None)
    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[extract] Loading WiLoR + YOLO detector...")
    model, model_cfg = load_wilor_model(args.wilor_dir)
    model = model.to(device).eval()
    detector = load_yolo_detector(args.wilor_dir, device)

    print(f"[extract] Sampling {args.num_frames} frames from {args.video}...")
    frames = sample_video_frames(args.video, num_frames=args.num_frames)
    if not frames:
        json.dump(
            {"hand_detected": False, "trajectory": [], "frame_indices": [], "img_size": [0, 0]},
            open(args.output, "w"),
        )
        return

    h, w = frames[0][1].shape[:2]

    hand_present = any(detect_hands_yolo(detector, f)[0] for _, f in frames)
    span = None
    if not hand_present:
        print("[extract] No hand in uniform sample; probing full video with YOLO...")
        span = find_hand_span_yolo(args.video, detector)
        if span is not None:
            frames = sample_video_frames(
                args.video, num_frames=args.num_frames, frame_start=span[0], frame_end=span[1],
            )
            hand_present = len(frames) > 0 and any(detect_hands_yolo(detector, f)[0] for _, f in frames)

    if not hand_present:
        print("[extract] No hand detected in video (YOLO).")
        json.dump(
            {"hand_detected": False, "trajectory": [], "frame_indices": [], "img_size": [w, h]},
            open(args.output, "w"),
        )
        return

    print(f"[extract] Running WiLoR on {len(frames)} frames...")
    trajectory, frame_indices = [], []
    first_fi, first_frame_bgr = frames[0]
    for fi, frame_bgr in frames:
        kpts2d = run_wilor_frame(model, model_cfg, detector, frame_bgr, device)
        if kpts2d is None:
            continue
        mx, my = thumb_index_midpoint(kpts2d)
        trajectory.append([float(np.clip(mx, 0, w - 1)), float(np.clip(my, 0, h - 1))])
        frame_indices.append(fi)
        if len(trajectory) == 1:
            first_fi, first_frame_bgr = fi, frame_bgr

    if len(trajectory) < 3:
        print(f"[extract] Only {len(trajectory)} trajectory points after WiLoR.")
        json.dump(
            {"hand_detected": False, "trajectory": trajectory, "frame_indices": frame_indices, "img_size": [w, h]},
            open(args.output, "w"),
        )
        return

    first_frame_path = args.first_frame_out or args.output.replace(".json", "_first_frame.png")
    cv2.imwrite(first_frame_path, first_frame_bgr)

    result = {
        "hand_detected": True,
        "trajectory": trajectory,
        "frame_indices": frame_indices,
        "img_size": [w, h],
        "first_frame_rgb_path": first_frame_path,
    }
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    print(f"[extract] Done. {len(trajectory)} trajectory points → {args.output}")


if __name__ == "__main__":
    main()
