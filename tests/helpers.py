"""Small builders shared by the test modules."""

import numpy as np

from ar_wordsearch.types import CellRead
from tests.synth import _glyph


def cell_image(ch: str, font: str = "arialbd.ttf", size: int = 64, cap: int = 32) -> np.ndarray:
    """Gray cell (paper 250, ink 20) with one letter in the middle, as a warped grid cell looks."""
    cell = np.full((size, size), 250, np.uint8)
    mask, descent = _glyph(font, ch, cap)
    h, w = mask.shape
    top = (size + cap) // 2 + descent - h
    left = (size - w) // 2
    cell[top:top + h, left:left + w] = (250 - mask.astype(np.int32) * 230 // 255).astype(np.uint8)
    return cell


def perfect_reads(rows: list[str]) -> list[list[CellRead]]:
    """Reads with full confidence and no alternatives, for testing the search alone."""
    return [[CellRead(ch, 1.0, ((ch, 1.0),)) for ch in row] for row in rows]


def read(letter: str, conf: float, *others: tuple[str, float]) -> CellRead:
    return CellRead(letter, conf, ((letter, conf),) + tuple(others))


def centered_cell(ch: str, font: str = "arialbd.ttf", size: int = 64, cap: int = 32) -> np.ndarray:
    """Like cell_image, but the glyph's bounding box is centered (used for Arabic letters,
    whose deep descenders do not fit a baseline placement)."""
    cell = np.full((size, size), 250, np.uint8)
    mask, _ = _glyph(font, ch, cap)
    h, w = mask.shape
    top, left = (size - h) // 2, (size - w) // 2
    cell[top:top + h, left:left + w] = (250 - mask.astype(np.int32) * 230 // 255).astype(np.uint8)
    return cell
