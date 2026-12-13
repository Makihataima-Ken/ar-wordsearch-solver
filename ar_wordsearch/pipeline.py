"""Pipeline orchestration. First part: solving one still frame from scratch."""

import numpy as np

from . import preprocess as pp
from .grid_detect import detect_grid
from .grid_layout import build_layout
from .orientation import choose_orientation
from .templates import TemplateSet
from .types import CellRead, GridLayout, WordResult


def solve_still(frame_bgr: np.ndarray, words: list[str], templates: TemplateSet
                ) -> tuple[GridLayout, list[list[CellRead]], list[WordResult]] | None:
    """Detect the grid, warp it, read the letters upright and search the words.
    None when the frame shows no grid."""
    detection = detect_grid(frame_bgr)
    if detection is None:
        return None
    gray = pp.to_gray(frame_bgr)
    layout = build_layout(gray, detection.corners)
    if layout is None:
        return None
    return choose_orientation(gray, layout, templates, words)
