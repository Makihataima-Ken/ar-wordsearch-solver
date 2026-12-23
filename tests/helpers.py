"""Small builders shared by the test modules."""

import shutil
from pathlib import Path

import numpy as np

from ar_wordsearch.types import CellRead
from tests.synth import EXAMPLE_1_IMAGE, EXAMPLE_2_IMAGE, _glyph


def example_image_folder(folder: Path) -> Path:
    """`folder` filled with the four images of Examples.zip under their names there (both
    sheets and their solutions), as a source for the image-folder mode."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, image in (("example_1.png", EXAMPLE_1_IMAGE),
                        ("example_1_solution.png", EXAMPLE_1_IMAGE.parent / "solution" / "solution.png"),
                        ("example_2.jpg", EXAMPLE_2_IMAGE),
                        ("example_2_solution.jpg", EXAMPLE_2_IMAGE.parent / "solution" / "solution.jpg")):
        shutil.copyfile(image, folder / name)
    return folder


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
