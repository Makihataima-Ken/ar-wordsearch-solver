"""Decide which of the four 90-degree rotations of the warped grid is upright."""

import numpy as np

from .grid_layout import rotate_layout, warp_grid
from .reader import read_grid
from .search import solve
from .templates import TemplateSet
from .types import CellRead, GridLayout, WordResult


def choose_orientation(gray_full: np.ndarray, layout: GridLayout, templates: TemplateSet,
                       words: list[str], solver=solve, noise: float = 0.0
                       ) -> tuple[GridLayout, list[list[CellRead]], list[WordResult]]:
    """Read and solve the grid in all four rotations and keep the best one.

    The rotation that finds the most words wins (a tolerant match counts half). Reading
    confidence only breaks ties: letters such as N, S, Z, H, O, X, I look the same upside
    down, so confidence alone cannot tell 0 from 180 degrees. `noise`: see reader.read_grid."""
    best, best_key = None, None
    for k in range(4):
        turned = rotate_layout(layout, k)
        reads = read_grid(warp_grid(gray_full, turned), turned, templates, noise=noise)
        results = solver(reads, words)
        found = sum({"found": 1.0, "uncertain": 0.5}.get(r.status, 0.0) for r in results)
        confidence = float(np.mean([cell.confidence for row in reads for cell in row]))
        key = (found, confidence)
        if best_key is None or key > best_key:
            best, best_key = (turned, reads, results), key
    return best
