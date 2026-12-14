"""Letter templates and the path from a grid cell image to a normalized glyph."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import config
from . import preprocess as pp
from .glyphs import fit_glyph

TEMPLATE_FILE = Path(__file__).parent / "data" / "templates.npz"


@dataclass(frozen=True)
class TemplateSet:
    letters: np.ndarray   # (N,) one character each
    fonts: np.ndarray     # (N,) font file the glyph came from
    glyphs: np.ndarray    # (N, 32, 32) uint8, ink bright, lightly blurred (what is matched)
    matrix: np.ndarray    # (N, 1024) float32: glyphs flattened, zero mean, unit length
    alphabet: str         # distinct letters, sorted
    letter_index: np.ndarray  # (N,) position of each template's letter in `alphabet`


def unit_rows(images: np.ndarray) -> np.ndarray:
    """Flatten each image, subtract its mean and scale to unit length (so a dot product is the NCC)."""
    flat = images.reshape(len(images), -1).astype(np.float32)
    flat -= flat.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    return flat / np.maximum(norms, 1e-6)


def smooth(glyphs: np.ndarray) -> np.ndarray:
    """Light Gaussian blur of 32x32 glyph(s). NCC of thin strokes collapses with a half-pixel
    shift or a slightly different stroke width; blurring both sides makes the match tolerant."""
    if glyphs.ndim == 2:
        return cv2.GaussianBlur(glyphs, (5, 5), 1.0)
    out = np.empty_like(glyphs)
    for i in range(0, len(glyphs), 128):                   # blur many glyphs in one call, as image channels (max 128)
        chunk = np.ascontiguousarray(glyphs[i:i + 128].transpose(1, 2, 0))
        blurred = cv2.GaussianBlur(chunk, (5, 5), 1.0)
        out[i:i + 128] = blurred.reshape(chunk.shape).transpose(2, 0, 1)
    return out


@lru_cache(maxsize=8)
def load_templates(exclude_fonts: tuple[str, ...] = (), path: str = str(TEMPLATE_FILE)) -> TemplateSet:
    data = np.load(path)
    keep = ~np.isin(data["fonts"], exclude_fonts)
    letters, fonts, glyphs = data["letters"][keep], data["fonts"][keep], smooth(data["glyphs"][keep])
    alphabet = "".join(sorted(set(letters.tolist())))
    index = np.array([alphabet.index(ch) for ch in letters])
    return TemplateSet(letters, fonts, glyphs, unit_rows(glyphs), alphabet, index)


def segment(gray: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, float, np.ndarray] | None:
    """Ink of a top-down grid image: flatten the lighting, then one global threshold.
    Returns (flattened gray, paper level, binary ink image) or None when there is no ink."""
    h, w = gray.shape
    ch, cw = h // rows, w // cols
    flat = pp.normalize_background(gray, int(max(ch, cw) * 0.8) | 1)
    _, otsu = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    paper = cv2.mean(flat, mask=cv2.bitwise_not(otsu))[0]
    ink = cv2.mean(flat, mask=otsu)[0]
    if paper - ink < config.GLYPH_MIN_CONTRAST:
        return None
    # Otsu cuts at about half way between paper and ink, which drops thin or blurred strokes
    # (the foot of a serif L, the diagonals of W). Threshold closer to the paper instead.
    _, binary = cv2.threshold(flat, paper - config.GLYPH_INK_LEVEL * (paper - ink), 255, cv2.THRESH_BINARY_INV)
    return flat, paper, binary


def soft_mask(flat: np.ndarray, paper: float, letters: np.ndarray) -> np.ndarray:
    """Gray-level ink mask (255 = full ink) of the pixels marked in `letters`.

    Keeps the shading of the strokes instead of a hard 0/255 mask. A hard (or saturated) mask
    throws away exactly the detail that separates R from P, Q from O or M from W in small
    blurred cells. Scaled by the darkest ink so that nothing clips; NCC ignores the gain."""
    hist = cv2.calcHist([flat], [0], None, [256], [0, 256]).ravel()
    darkest = float(np.searchsorted(np.cumsum(hist), 0.002 * flat.size))
    scale = 255.0 / max(paper - darkest, 1.0)
    soft = cv2.convertScaleAbs(flat, alpha=-scale, beta=paper * scale)
    # convertScaleAbs takes |x|: mask out pixels brighter than paper, and everything away from the letters
    keep = cv2.bitwise_and(cv2.dilate(letters, np.ones((3, 3), np.uint8)), cv2.compare(flat, paper, cv2.CMP_LT))
    return cv2.bitwise_and(soft, keep)


def extract_glyphs(gray: np.ndarray, rows: int, cols: int
                   ) -> list[tuple[np.ndarray, tuple[int, int, int, int]] | None]:
    """Separate the letter from the background in every cell of a top-down grid image.

    One pass for the whole grid: flatten the lighting, threshold, connected components.
    A component belongs to a cell only if it lies strictly inside it, so frame or cell-line
    remains (which cross cell borders) are dropped, and so is noise smaller than 1.5 % of a cell.
    The largest component of a cell is its letter; other sizeable ones are joined to it
    (a stroke broken by blur). Returns, per cell in row-major order, None for an empty cell or
    (gray-level ink mask of the cell, 255 = full ink; bounding box (x, y, w, h) inside the cell)."""
    h, w = gray.shape
    ch, cw = h // rows, w // cols
    empty = [None] * (rows * cols)
    parts = segment(gray, rows, cols)
    if parts is None:
        return empty
    flat, paper, binary = parts
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    x, y, bw, bh, area = (stats[:, i] for i in range(5))
    col, row = x // cw, y // ch
    inside = ((x > col * cw) & (x + bw < (col + 1) * cw) & (y > row * ch) & (y + bh < (row + 1) * ch)
              & (area >= config.GLYPH_MIN_AREA * ch * cw) & (col < cols) & (row < rows))
    inside[0] = False                                       # label 0 is the background
    cell_of = row * cols + col
    largest = np.zeros(rows * cols, np.int64)
    np.maximum.at(largest, cell_of[inside], area[inside])
    chosen = inside & (area >= config.GLYPH_JOIN_RATIO * largest[np.minimum(cell_of, rows * cols - 1)])
    if not chosen.any():
        return empty
    letters = np.where(chosen, 255, 0).astype(np.uint8)[labels]
    soft = soft_mask(flat, paper, letters)
    boxes: dict[int, list[int]] = {}                       # cell -> union box of its chosen components
    for i in np.nonzero(chosen)[0].tolist():
        x0, y0, x1, y1 = int(x[i]), int(y[i]), int(x[i] + bw[i]), int(y[i] + bh[i])
        box = boxes.setdefault(int(cell_of[i]), [x0, y0, x1, y1])
        box[0], box[1], box[2], box[3] = min(box[0], x0), min(box[1], y0), max(box[2], x1), max(box[3], y1)
    out = list(empty)
    for cell, (x0, y0, x1, y1) in boxes.items():
        r, c = divmod(cell, cols)
        mask = soft[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
        out[cell] = (mask, (x0 - c * cw, y0 - r * ch, x1 - x0, y1 - y0))
    return out


def extract_glyph(cell_gray: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Letter mask and bounding box of a single cell image, or None when the cell is empty."""
    return extract_glyphs(cell_gray, 1, 1)[0]


def crop_glyph(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Glyph cut to its bounding box and fitted to the 32x32 template format, not yet smoothed."""
    x, y, w, h = bbox
    return fit_glyph(mask[y:y + h, x:x + w])


def normalize_glyph(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Crop the glyph and bring it to the template format (size and position normalized)."""
    return smooth(crop_glyph(mask, bbox))
