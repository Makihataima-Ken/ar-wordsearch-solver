"""Letter reading by template matching (normalized cross-correlation)."""

import numpy as np

from . import config
from .features import can_decide, rerank, shape_features

from .templates import TemplateSet, crop_glyph, extract_glyphs, flatten, smooth, unit_rows
from .types import CellRead, GridLayout

UNKNOWN = CellRead("?", 0.0, ())


def ncc_scores(glyph: np.ndarray, templates: TemplateSet) -> np.ndarray:
    """Normalized cross-correlation of one 32x32 glyph with every template.

    Same value as cv2.matchTemplate(glyph, template, cv2.TM_CCOEFF_NORMED) for equal-size
    images; here all templates are scored with a single matrix product."""
    return templates.matrix @ unit_rows(glyph[None])[0]


def _letter_scores(glyphs: np.ndarray, templates: TemplateSet) -> np.ndarray:
    """(M, alphabet) best score of each glyph against each letter over all fonts."""
    scores = unit_rows(glyphs) @ templates.matrix.T                     # (M, N)
    out = np.full((len(glyphs), len(templates.alphabet)), -1.0, np.float32)
    for k in range(len(templates.alphabet)):
        out[:, k] = scores[:, templates.letter_index == k].max(axis=1)
    return out


def _match_glyphs(found: list, templates: TemplateSet) -> tuple[list[CellRead], list]:
    """Best three letters by NCC for extracted glyphs (or None), and the 32x32 crops they were matched by."""
    reads: list[CellRead] = [UNKNOWN] * len(found)
    crops: list = [None] * len(found)
    where = [i for i, f in enumerate(found) if f is not None]
    if not where:
        return reads, crops
    for i in where:
        crops[i] = crop_glyph(*found[i])
    scores = np.clip(_letter_scores(smooth(np.stack([crops[i] for i in where])), templates), 0.0, 1.0)
    top = np.argsort(-scores, axis=1)[:, :3]
    for i, order, row in zip(where, top.tolist(), scores.tolist()):
        candidates = tuple((templates.alphabet[k], row[k]) for k in order)
        reads[i] = CellRead(candidates[0][0], candidates[0][1], candidates)
    return reads, crops


def _settle(reads: list[CellRead], crops: list, found: list) -> list[CellRead]:
    """Shape-feature rerank for near ties between look-alike letters."""
    out = list(reads)
    for i, read in enumerate(reads):
        if len(read.candidates) < 2:
            continue
        (first, s1), (second, s2) = read.candidates[:2]
        if s1 - s2 < config.RERANK_MARGIN and can_decide(first, second):
            out[i] = rerank(read, shape_features(crops[i], found[i][1]))
    return out


def _read_glyphs(found: list, templates: TemplateSet, use_features: bool = True) -> list[CellRead]:
    """Turn extracted glyphs (or None) into reads: template matching, then the shape features."""
    reads, crops = _match_glyphs(found, templates)
    return _settle(reads, crops, found) if use_features else reads


def lead(reads) -> float:
    """How clearly the cells of a grid were read: the mean distance between the scores of the best
    letter and its runner-up (0 for an unread cell). This says more than the best score itself:
    filled-in counters make every letter look somewhat like many others."""
    return float(np.mean([cell.candidates[0][1] - cell.candidates[1][1] if len(cell.candidates) > 1 else 0.0
                          for cell in reads]))


def read_cell(cell_gray: np.ndarray, templates: TemplateSet, use_features: bool = True) -> CellRead:
    """Letter, confidence and best three candidates for one cell image."""
    return _read_glyphs(extract_glyphs(cell_gray, 1, 1), templates, use_features)[0]


def read_grid(warp_gray: np.ndarray, layout: GridLayout, templates: TemplateSet,
              use_features: bool = True, noise: float = 0.0) -> list[list[CellRead]]:
    """Read every cell of a warped grid. Arabic templates select the Arabic reader (body + dots).
    `noise`: sensor noise left in the image (standard deviation, gray levels), when known.

    The grid is read twice, with and without light ink (see templates.segment), and the read
    with the larger `lead` is kept. A webcam frame needs the light ink, or hairlines and small dots are lost; in a
    frame blurred by motion or focus it is only the spread of the strokes and closes their gaps.
    Sharpness is a property of the whole frame, so the choice is made for the grid, not per cell."""
    if getattr(templates, "ratios", None) is not None:
        from .arabic import read_grid_arabic
        return max((read_grid_arabic(warp_gray, layout, templates, noise, light) for light in (True, False)),
                   key=lambda grid: lead(cell for row in grid for cell in row))
    flattened = flatten(warp_gray, layout.rows, layout.cols)
    if flattened is None:
        return [[UNKNOWN] * layout.cols for _ in range(layout.rows)]
    tries = []
    for light in (True, False):
        found = extract_glyphs(warp_gray, layout.rows, layout.cols, noise, light, flattened)
        tries.append((*_match_glyphs(found, templates), found))
    reads, crops, found = max(tries, key=lambda t: lead(t[0]))     # the first (light ink) on a tie
    if use_features:
        reads = _settle(reads, crops, found)
    return [reads[r * layout.cols:(r + 1) * layout.cols] for r in range(layout.rows)]


def letters_of(reads: list[list[CellRead]]) -> list[str]:
    return ["".join(cell.letter for cell in row) for row in reads]
