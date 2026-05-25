"""
Discrete grid utilities for closed-loop VLM placement (10×10 default).

Tile label: one column letter + one row digit, e.g. ``e5``.
Rows are numbered 0 (bottom of image) .. N-1 (top), matching the legacy 5×5 convention.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Set, Tuple

import numpy as np

# 5×5 legacy labels
COL_LABELS_5 = ["a", "b", "c", "d", "e"]
ROW_LABELS_5 = ["1", "2", "3", "4", "5"]

# 10×10 labels: columns a–j, rows 0–9 (0 = bottom)
COL_LABELS_10 = [chr(ord("a") + i) for i in range(10)]
ROW_LABELS_10 = [str(i) for i in range(10)]

_DELTA_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
_DELTA_8 = _DELTA_4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def col_row_labels(grid_n: int) -> Tuple[List[str], List[str]]:
    if grid_n == 5:
        return COL_LABELS_5, ROW_LABELS_5
    if grid_n == 10:
        return COL_LABELS_10, ROW_LABELS_10
    cols = [chr(ord("a") + i) for i in range(grid_n)]
    rows = [str(i) for i in range(grid_n)]
    return cols, rows


def parse_tile(tile: str, grid_n: int = 10) -> Tuple[int, int]:
    """Return ``(col_idx, row_idx)`` or raise ``ValueError``."""
    t = (tile or "").strip().lower()
    cols, rows = col_row_labels(grid_n)
    if grid_n == 5:
        m = re.fullmatch(r"([a-e])([1-5])", t)
    else:
        m = re.fullmatch(r"([a-z])([0-9])", t)
    if not m:
        raise ValueError(f"Invalid tile {tile!r} for grid_n={grid_n}")
    c, r = m.group(1), m.group(2)
    if c not in cols or r not in rows:
        raise ValueError(f"Tile {tile!r} out of range for grid_n={grid_n}")
    return cols.index(c), rows.index(r)


def format_tile(col: int, row: int, grid_n: int = 10) -> str:
    cols, rows = col_row_labels(grid_n)
    if not (0 <= col < grid_n and 0 <= row < grid_n):
        raise ValueError(f"col/row ({col},{row}) out of range for grid_n={grid_n}")
    return f"{cols[col]}{rows[row]}"


def tile_center_pixel(col: int, row: int, width: int, height: int, grid_n: int = 10) -> Tuple[float, float]:
    """Center ``(x, y)`` in pixel coordinates (x right, y down)."""
    tw, th = width // grid_n, height // grid_n
    x = col * tw + tw // 2
    y = row * th + th // 2
    return float(x), float(y)


def pixel_to_tile(x: float, y: float, width: int, height: int, grid_n: int = 10) -> str:
    col = int(np.clip(x / max(width, 1) * grid_n, 0, grid_n - 1))
    row = int(np.clip(y / max(height, 1) * grid_n, 0, grid_n - 1))
    return format_tile(col, row, grid_n)


def neighbors(col: int, row: int, grid_n: int = 10, connectivity: int = 4) -> List[Tuple[int, int]]:
    deltas = _DELTA_4 if connectivity == 4 else _DELTA_8
    out: List[Tuple[int, int]] = []
    for dc, dr in deltas:
        nc, nr = col + dc, row + dr
        if 0 <= nc < grid_n and 0 <= nr < grid_n:
            out.append((nc, nr))
    return out


def neighbor_tiles(
    current: str,
    grid_n: int = 10,
    connectivity: int = 4,
) -> List[str]:
    col, row = parse_tile(current, grid_n)
    return [format_tile(nc, nr, grid_n) for nc, nr in neighbors(col, row, grid_n, connectivity)]


def legal_moves(current: str, grid_n: int = 10, connectivity: int = 4) -> Set[str]:
    return set(neighbor_tiles(current, grid_n, connectivity)) | {"stay"}


def clamp_move(
    current: str,
    proposed: str,
    grid_n: int = 10,
    connectivity: int = 4,
) -> Tuple[str, bool]:
    """
    Enforce neighbor-only (or stay). Returns ``(move, invalid)``.
    If invalid, pick stay when possible else closest legal neighbor to proposed tile.
    """
    prop = (proposed or "").strip().lower()
    if prop in ("stay", "s", "none", ""):
        return "stay", False
    legal = legal_moves(current, grid_n, connectivity)
    if prop in legal:
        return prop, False
    # Try parse proposed as tile and snap to nearest legal neighbor by grid distance
    try:
        pc, pr = parse_tile(prop, grid_n)
    except ValueError:
        return "stay", True
    col, row = parse_tile(current, grid_n)
    best = "stay"
    best_d = 1e9
    for nc, nr in neighbors(col, row, grid_n, connectivity):
        d = abs(pc - nc) + abs(pr - nr)
        if d < best_d:
            best_d = d
            best = format_tile(nc, nr, grid_n)
    if best != "stay":
        return best, True
    return "stay", True


def goal_region_tiles(place_direction: str, grid_n: int = 10) -> Set[str]:
    """Heuristic goal half-plane for left/right place tasks (column indices)."""
    d = (place_direction or "right").strip().lower()
    mid = grid_n // 2
    cols, rows = col_row_labels(grid_n)
    out: Set[str] = set()
    if d == "right":
        col_range = range(mid, grid_n)
    elif d == "left":
        col_range = range(0, mid)
    else:
        col_range = range(grid_n)
    for c in col_range:
        for r in range(grid_n):
            out.add(format_tile(c, r, grid_n))
    return out


def manhattan_to_goal_region(col: int, row: int, goal_tiles: Set[str], grid_n: int) -> int:
    best = 10**9
    for t in goal_tiles:
        gc, gr = parse_tile(t, grid_n)
        best = min(best, abs(gc - col) + abs(gr - row))
    return best


def extract_tile_from_text(text: str, grid_n: int = 10) -> Optional[str]:
    cols, rows = col_row_labels(grid_n)
    if grid_n == 10:
        pat = r"([a-j])([0-9])"
    else:
        pat = r"([a-e])([1-5])"
    m = re.search(pat, (text or "").lower())
    if not m:
        return None
    t = f"{m.group(1)}{m.group(2)}"
    try:
        parse_tile(t, grid_n)
        return t
    except ValueError:
        return None


def _extract_json_object(text: str) -> dict:
    """Parse JSON from raw VLM text (fenced block, inline object, or prose+JSON)."""
    import json

    raw = (text or "").strip()
    if not raw:
        return {}

    candidates: List[str] = []
    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", raw, flags=re.IGNORECASE):
        block = m.group(1).strip()
        if block:
            candidates.append(block)
    candidates.append(raw)

    for chunk in candidates:
        try:
            obj = json.loads(chunk)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        m_obj = re.search(r"\{[\s\S]*\}", chunk)
        if m_obj:
            try:
                obj = json.loads(m_obj.group(0))
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return {}


def parse_planner_json_fields(text: str, grid_n: int = 10) -> dict:
    """Best-effort parse of closed-loop planner VLM JSON / prose."""
    raw = (text or "").strip()
    if raw.startswith("ERROR:"):
        return {"move": "stay", "done": False, "success_state": "unknown"}
    data = _extract_json_object(raw)

    move = data.get("move") or data.get("target_tile") or data.get("tile")
    if move is None:
        m_move = re.search(r'"move"\s*:\s*"([^"]+)"', raw, re.IGNORECASE)
        if m_move:
            move = m_move.group(1).strip().lower()
    if move is None:
        move = extract_tile_from_text(raw, grid_n)
    if isinstance(move, str) and move.lower() in ("stay", "s"):
        move = "stay"

    def _bool_field(name: str) -> bool:
        v = data.get(name)
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.strip().lower() in ("true", "yes", "1")
        return bool(re.search(rf'"{name}"\s*:\s*true', raw, re.I))

    success_state = data.get("success_state") or data.get("state") or "unknown"
    if isinstance(success_state, str):
        success_state = success_state.strip().lower()
    else:
        success_state = str(success_state)

    return {
        "move": move,
        "release": _bool_field("release"),
        "done": _bool_field("done"),
        "success_state": success_state,
        "raw": text,
    }
