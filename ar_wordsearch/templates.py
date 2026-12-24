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


def _depth(flat: np.ndarray, paper: float) -> np.ndarray:
    """How much darker than the paper each pixel is (gray levels, 0 for paper and anything brighter)."""
    return cv2.subtract(np.full_like(flat, int(round(paper))), flat)


def flatten(gray: np.ndarray, rows: int, cols: int) -> tuple | None:
    """The part of segment() that does not depend on the ink level: (gray image without uneven
    lighting, paper level, contrast between paper and ink, depth of every pixel below the paper,
    paper level in `gray` itself), or None when there is no ink. Compute it once to segment twice."""
    flat = pp.normalize_background(gray, int(max(gray.shape[0] // rows, gray.shape[1] // cols) * 0.8) | 1)
    _, otsu = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    background = cv2.bitwise_not(otsu)
    paper = cv2.mean(flat, mask=background)[0]
    contrast = paper - cv2.mean(flat, mask=otsu)[0]
    if contrast < config.GLYPH_MIN_CONTRAST:
        return None
    return flat, paper, contrast, _depth(flat, paper), cv2.mean(gray, mask=background)[0]


def segment(gray: np.ndarray, rows: int, cols: int, noise: float = 0.0, light: bool = True, flattened=None
            ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray] | None:
    """Ink of a top-down grid image: flatten the lighting, then cut every stroke at half its own darkness.
    Returns (flattened gray, paper level, binary ink image, binary core image) or None when there is no ink.

    A webcam blurs thin strokes (serif hairlines, the bar of a T) and small dots (Arabic) into light,
    wide smears, much lighter than the thick strokes next to them. One global threshold either drops
    them or swells the thick strokes until counters and gaps close. So a pixel is ink when it is half
    as dark as the darkest pixel close to it, capped at GLYPH_INK_LEVEL of the way from paper to the
    average ink: thick strokes are cut there as before (Otsu's half way would drop the foot of a serif L),
    and their soft edges are not ink. A light piece counts only if it is GLYPH_SEED_LEVEL dark somewhere.
    `noise` is the sensor noise left in `gray` (standard deviation, gray levels; the live pipeline
    measures it over time). Both light levels stay 3 and 4 deviations above it, so in a dim, noisy
    frame they rise up to GLYPH_INK_LEVEL, the single threshold of before. Light ink is thin: in a
    light mark on the paper (a highlighter band over a solved word, a shadow) only the dark core is
    ink, see _drop_light_marks. The core image holds only the ink at the full GLYPH_INK_LEVEL.
    Without `light` that is all the ink there is: right for a blurred frame, where light ink is the
    spread of the strokes (see reader.read_grid). `flattened`: the result of flatten(), when known."""
    h, w = gray.shape
    ch, cw = h // rows, w // cols
    flattened = flattened or flatten(gray, rows, cols)
    if flattened is None:
        return None
    flat, paper, contrast, depth, paper_in_gray = flattened
    full = int(config.GLYPH_INK_LEVEL * contrast)
    core = cv2.compare(depth, full, cv2.CMP_GE)
    if not light:
        return flat, paper, core, core
    if noise:                                       # gray levels of `gray` -> fraction of the flattened contrast
        noise *= paper / max(paper_in_gray, 1.0) / contrast
    faint = int(min(config.GLYPH_INK_LEVEL, max(config.GLYPH_FAINT_LEVEL, 3 * noise)) * contrast)
    seed = int(min(config.GLYPH_INK_LEVEL, max(config.GLYPH_SEED_LEVEL, 4 * noise)) * contrast)
    near = _disk(max(1, round(config.GLYPH_PEAK_RADIUS * max(ch, cw))))
    level = np.clip(cv2.dilate(depth, near) >> 1, faint, full).astype(np.uint8)
    binary = cv2.compare(depth, level, cv2.CMP_GE)
    binary = _drop_light_marks(binary, core, cv2.compare(depth, faint, cv2.CMP_GE), near,
                               _disk(max(1, round(config.GLYPH_FAINT_WIDTH * max(ch, cw)))))
    n, labels = cv2.connectedComponents(binary, connectivity=8)
    seeded = np.bincount(labels[depth >= seed], minlength=n) > 0
    if not seeded[1:].all():
        binary = np.where(seeded[labels], binary, 0).astype(np.uint8)
    return flat, paper, binary, core


def _drop_light_marks(binary: np.ndarray, core: np.ndarray, any_ink: np.ndarray, near: np.ndarray,
                      disk: np.ndarray) -> np.ndarray:
    """`binary` without its light pixels in and around marks: areas of `any_ink` (every pixel at
    least as dark as the lightest ink level; letters drawn inside a mark do not cut it apart) wider
    than `disk` that hold light ink. Thick strokes are wide too, but their soft edges are not ink.
    Letters inside a mark keep their dark core."""
    wide = cv2.morphologyEx(any_ink, cv2.MORPH_OPEN, disk)
    if not wide.any():
        return binary
    n, labels = cv2.connectedComponents(wide, connectivity=8)
    area = np.bincount(labels.ravel(), minlength=n)
    light = np.bincount(labels[cv2.bitwise_and(binary, cv2.bitwise_not(core)) > 0], minlength=n)
    marked = light > config.GLYPH_MARK_LIGHT_SHARE * area
    marked[0] = False
    if not marked.any():
        return binary
    mark = cv2.dilate(np.where(marked[labels], 255, 0).astype(np.uint8), near, iterations=2)
    return cv2.bitwise_and(binary, cv2.bitwise_or(core, cv2.bitwise_not(mark)))


def soft_mask(flat: np.ndarray, paper: float, letters: np.ndarray, radius: int = 0) -> np.ndarray:
    """Gray-level ink mask (255 = full ink) of the pixels marked in `letters`.

    Keeps the shading of the strokes instead of a hard 0/255 mask. A hard (or saturated) mask
    throws away exactly the detail that separates R from P, Q from O or M from W in small
    blurred cells. Scaled by the darkest ink so that nothing clips; NCC ignores the gain.
    With a `radius` (px), each pixel is scaled by the darkest letter pixel at most that far away
    (in x and y) instead: a light hairline then weighs as much as a dark stem (the bar of a serif T)."""
    keep = cv2.bitwise_and(cv2.dilate(letters, np.ones((3, 3), np.uint8)), cv2.compare(flat, paper, cv2.CMP_LT))
    if radius:
        depth = _depth(flat, paper)
        near = cv2.dilate(cv2.bitwise_and(depth, letters), np.ones((2 * radius + 1, 2 * radius + 1), np.uint8))
        return cv2.bitwise_and(cv2.divide(depth, near, scale=255), keep)
    hist = cv2.calcHist([flat], [0], None, [256], [0, 256]).ravel()
    darkest = float(np.searchsorted(np.cumsum(hist), 0.002 * flat.size))
    scale = 255.0 / max(paper - darkest, 1.0)
    soft = cv2.convertScaleAbs(flat, alpha=-scale, beta=paper * scale)
    # convertScaleAbs takes |x|: mask out pixels brighter than paper, and everything away from the letters
    return cv2.bitwise_and(soft, keep)


def _disk(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def extract_glyphs(gray: np.ndarray, rows: int, cols: int, noise: float = 0.0, light: bool = True, flattened=None
                   ) -> list[tuple[np.ndarray, tuple[int, int, int, int]] | None]:
    """Separate the letter from the background in every cell of a top-down grid image.

    One pass for the whole grid: flatten the lighting, threshold, connected components.
    A component belongs to a cell only if it lies strictly inside it, so frame or cell-line
    remains (which cross cell borders) are dropped. The largest component of a cell, if not
    smaller than 1.5 % of the cell (noise), is its letter. Pieces close to it are joined to it,
    small ones too: a stroke broken by blur, or the bar of a serif T cut off by the light seam a
    sharpening webcam draws next to the dark stem. Ink farther away (a piece of a cell line inside
    the cell, a speck) is left out. Returns, per cell in row-major order, None for an empty cell or
    (gray-level ink mask of the cell, 255 = full ink; bounding box (x, y, w, h) inside the cell).
    `noise`, `light`, `flattened`: see segment."""
    h, w = gray.shape
    ch, cw = h // rows, w // cols
    empty = [None] * (rows * cols)
    parts = segment(gray, rows, cols, noise, light, flattened)
    if parts is None:
        return empty
    flat, paper, binary, _ = parts
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    x, y, bw, bh, area = (stats[:, i] for i in range(5))
    col, row = x // cw, y // ch
    inside = ((x > col * cw) & (x + bw < (col + 1) * cw) & (y > row * ch) & (y + bh < (row + 1) * ch)
              & (col < cols) & (row < rows))
    inside[0] = False                                       # label 0 is the background
    cell_of = np.minimum(row * cols + col, rows * cols - 1)
    sizeable = inside & (area >= config.GLYPH_MIN_AREA * ch * cw)
    largest = np.zeros(rows * cols, np.int64)
    np.maximum.at(largest, cell_of[sizeable], area[sizeable])
    main = sizeable & (area == largest[cell_of])
    if not main.any():
        return empty
    ink = np.flatnonzero(binary)                            # only ink pixels carry labels: look up those, not the whole image
    label = labels.ravel()[ink]
    chosen = main
    loose = inside & ~main & (area >= config.GLYPH_JOIN_MIN_AREA * ch * cw)
    if loose.any():
        gap = _disk(max(1, round(config.GLYPH_JOIN_GAP * max(ch, cw))))
        owner = np.zeros(gray.shape, np.uint16)             # cell number + 1 on each letter, 0 elsewhere
        owner.ravel()[ink] = np.where(main, cell_of + 1, 0)[label]
        own = cv2.dilate(owner, gap).ravel()[ink] == (cell_of + 1)[label]
        chosen = main | (loose & (np.bincount(label[own], minlength=n) > 0))   # reached by the letter of its own cell
    letters = np.zeros(gray.shape, np.uint8)
    letters.ravel()[ink] = np.where(chosen, 255, 0)[label]
    # light strokes count as much as dark ones only where light ink was asked for: in a blurred
    # frame the shading of the strokes is what still tells the letters apart
    soft = soft_mask(flat, paper, letters, radius=round(config.GLYPH_EVEN_RADIUS * max(ch, cw)) if light else 0)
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
