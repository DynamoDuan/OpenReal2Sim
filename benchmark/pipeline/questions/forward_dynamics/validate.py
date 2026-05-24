"""
Validate forward dynamics composite panels against reference camera frames from the same run.

Reference frames (e.g. ``rgb_after_grasp.png``) share the same pinhole camera; the USD
``Background`` (wood, walls) produces strong edges. If the dynamics panels show only the
default grid plane, **Laplacian correlation** to those refs collapses (~0) while raw RGB
correlation can still look ~0.3–0.4 from global brightness — use this module to auto-flag
that mismatch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def _gray(rgb: np.ndarray) -> np.ndarray:
    return np.asarray(rgb, dtype=np.float64).mean(axis=-1)


def laplacian_corr(a_rgb: np.ndarray, b_rgb: np.ndarray) -> float:
    """Pearson correlation of Laplacian magnitude maps (rotation/lighting insensitive-ish)."""
    ga = cv2.Laplacian(_gray(a_rgb).astype(np.float32), cv2.CV_32F)
    gb = cv2.Laplacian(_gray(b_rgb).astype(np.float32), cv2.CV_32F)
    ga = ga.ravel() - float(ga.mean())
    gb = gb.ravel() - float(gb.mean())
    denom = float(np.linalg.norm(ga) * np.linalg.norm(gb) + 1e-9)
    return float((ga * gb).sum() / denom)


def pearson_corr_rgb(a_rgb: np.ndarray, b_rgb: np.ndarray) -> float:
    ga = _gray(a_rgb).ravel()
    gb = _gray(b_rgb).ravel()
    ga = ga - ga.mean()
    gb = gb - gb.mean()
    return float((ga * gb).sum() / (np.linalg.norm(ga) * np.linalg.norm(gb) + 1e-9))


def split_composite_panels(
    composite_rgb: np.ndarray,
    *,
    split_y_hint: Optional[int] = None,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Split ``composite_rgb`` (RGB uint8/float) into top strip + four bottom panels left-to-right.

    Default seam: row of strongest horizontal edge activity in the middle band (matches
    ``np.vstack([top, bottom])`` layout from ``forward_dynamics_question``).
    """
    img = np.asarray(composite_rgb)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    h = int(img.shape[0])
    g = _gray(img)
    edges = np.abs(np.diff(g, axis=0)).mean(axis=1)
    if split_y_hint is not None and 32 < split_y_hint < h - 32:
        sy = int(split_y_hint)
    else:
        sy = int(np.argmax(edges[h // 5 : 4 * h // 5]) + h // 5)
    top = img[:sy].copy()
    bottom = img[sy:].copy()
    bh, bw = bottom.shape[0], bottom.shape[1]
    cw = max(1, bw // 4)
    panels = [bottom[:, i * cw : (i + 1) * cw].copy() for i in range(4)]
    return top, panels


def validate_q9_composite_vs_run_refs(
    composite_rgb: np.ndarray,
    output_dir: Path | str,
    *,
    ref_filenames: Sequence[str] = (
        "rgb_after_grasp.png",
        "placement_round2_0.png",
        "placement_round1_0.png",
        "placement_camera_0.png",
    ),
    min_mean_laplacian_corr: float = 0.04,
    min_mean_pearson_corr: float = 0.45,
    min_pearson_when_lap_low: float = 0.42,
) -> Dict[str, Any]:
    """
    Return diagnostics; print a single **[Q5 validate]** line when panels disagree with refs.

    Grid-only RTX bugs drive **Laplacian** corr ~0.01 while **Pearson** on RGB stays ~0.35.
    If Pearson is high (same wood backdrop / layout) but Lap is low, treat as OK — checkpoint
    phase vs ``rgb_after_grasp`` differs in pose/lighting.
    """
    out: Dict[str, Any] = {
        "refs_checked": [],
        "best_ref": "",
        "mean_lap_corr": None,
        "mean_pearson_corr": None,
        "warn": False,
        "warn_reason": "",
    }
    root = Path(output_dir)
    _, panels = split_composite_panels(composite_rgb)
    best_lap = -1.0
    best_pearson = -1.0
    best_name = ""

    for fname in ref_filenames:
        p = root / fname
        if not p.is_file():
            continue
        ref = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if ref is None or ref.size == 0:
            continue
        bh, bw = panels[0].shape[0], panels[0].shape[1]
        ref_r = cv2.resize(ref, (bw, bh), interpolation=cv2.INTER_AREA)
        laps = [laplacian_corr(panels[i], ref_r) for i in range(4)]
        pears = [pearson_corr_rgb(panels[i], ref_r) for i in range(4)]
        ml = float(np.mean(laps))
        mp = float(np.mean(pears))
        out["refs_checked"].append(
            {"file": fname, "mean_laplacian_corr": ml, "mean_pearson_corr": mp}
        )
        if ml > best_lap:
            best_lap = ml
            best_pearson = mp
            best_name = fname

    out["best_ref"] = best_name
    out["mean_lap_corr"] = best_lap if best_name else None
    out["mean_pearson_corr"] = best_pearson if best_name else None

    if not best_name:
        out["warn"] = True
        out["warn_reason"] = "no_reference_png_found"
        return out

    if best_lap < min_mean_laplacian_corr and best_pearson < min_pearson_when_lap_low:
        out["warn"] = True
        out["warn_reason"] = (
            f"Laplacian={best_lap:.4f} & Pearson={best_pearson:.4f} vs {best_name} "
            f"(thresholds Lap<{min_mean_laplacian_corr}, Pear<{min_pearson_when_lap_low}); "
            "likely wrong backdrop / grid-only RTX tile"
        )
    elif best_lap < min_mean_laplacian_corr:
        out["warn_reason"] = (
            f"Laplacian={best_lap:.4f} below {min_mean_laplacian_corr} but Pearson={best_pearson:.4f} "
            f">= {min_pearson_when_lap_low} — backdrop likely OK (pose/lighting vs ref)"
        )
    elif best_pearson < min_mean_pearson_corr:
        # Secondary: large structural match expected if camera + room match; keep soft warn only.
        out["warn_reason"] = (
            f"mean_pearson_corr={best_pearson:.4f} vs {best_name} "
            f"(soft threshold {min_mean_pearson_corr}); pose may differ from ref frame"
        )

    return out


def print_q9_validation_report(diag: Dict[str, Any]) -> None:
    if not diag.get("refs_checked"):
        print(
            "    [Q5 validate] SKIP — no rgb_after_grasp / q4_round*.png under output_dir",
            flush=True,
        )
        return
    print(
        f"    [Q5 validate] best={diag.get('best_ref')!r} "
        f"mean_Lap_corr={diag.get('mean_lap_corr')} mean_pearson={diag.get('mean_pearson_corr')}",
        flush=True,
    )
    if diag.get("warn"):
        print(f"    [Q5 validate] WARN — {diag.get('warn_reason')}", flush=True)
    elif diag.get("warn_reason"):
        print(f"    [Q5 validate] NOTE — {diag.get('warn_reason')}", flush=True)
