"""Project images shared by the from-scratch algorithm tests and the comparison experiment."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.grid_layout import warp_grid
from ar_wordsearch.pipeline import solve_still
from ar_wordsearch.search import load_words
from ar_wordsearch.templates import load_templates

EXAMPLES = Path(__file__).parent.parent / "data" / "examples"


@lru_cache(maxsize=None)
def example(name: str = "example_2.jpg"):
    """(gray frame, layout, warped grid at 64 px per cell) of an example sheet."""
    frame = cv2.imread(str(EXAMPLES / name))
    layout, _, _ = solve_still(frame, load_words(EXAMPLES / "words.txt"), load_templates())
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return gray, layout, warp_grid(gray, layout)


def cells(count: int, name: str = "example_2.jpg") -> list[np.ndarray]:
    """The first `count` cells of the warped grid, row by row (64x64 gray)."""
    _, layout, warp = example(name)
    px = layout.cell_px
    out = [warp[r * px:(r + 1) * px, c * px:(c + 1) * px]
           for r in range(layout.rows) for c in range(layout.cols)]
    return out[:count]


def binary_cells(count: int) -> list[np.ndarray]:
    return [cv2.threshold(c, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1] for c in cells(count)]
