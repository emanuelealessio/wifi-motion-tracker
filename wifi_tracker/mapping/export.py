"""Export helpers: PNG, JSON, CSV."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np


def save_grid_png(
    fig,
    output_path: str,
    dpi: int = 150,
) -> str:
    """Save a matplotlib figure to PNG. Returns the absolute path."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    return str(Path(output_path).resolve())


def save_grid_json(grid: np.ndarray, output_path: str) -> str:
    """Serialise a 2D numpy grid to JSON (list of rows)."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    data = {"rows": grid.shape[0], "cols": grid.shape[1],
            "values": grid.tolist()}
    Path(output_path).write_text(json.dumps(data, indent=2))
    return str(Path(output_path).resolve())


def load_grid_json(input_path: str) -> np.ndarray:
    """Load a grid saved with save_grid_json."""
    data = json.loads(Path(input_path).read_text())
    return np.array(data["values"], dtype=float)


def save_motion_events_csv(events: list, output_path: str) -> str:
    """Write MotionEvent list to CSV."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["timestamp", "ap_bssid", "variance", "confidence", "x", "y"]
    with open(output_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for e in events:
            writer.writerow(e.to_dict())
    return str(Path(output_path).resolve())


def make_output_path(data_dir: str, session_id: str, suffix: str) -> str:
    """Build a canonical output path: data_dir/maps/<session_id><suffix>."""
    maps_dir = Path(data_dir) / "maps"
    maps_dir.mkdir(parents=True, exist_ok=True)
    return str(maps_dir / f"{session_id}{suffix}")
