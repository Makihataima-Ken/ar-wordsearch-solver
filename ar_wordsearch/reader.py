"""Letter reading by template matching (normalized cross-correlation)."""

import numpy as np

from . import config
from .features import can_decide, rerank, shape_features

from .templates import TemplateSet, crop_glyph, extract_glyphs, smooth, unit_rows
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


def _read_glyphs(found: list, templates: TemplateSet, use_features: bool = True) -> list[CellRead]:
    """Turn extracted glyphs (or None) into reads: best three letters by NCC, then the
    shape-feature rerank for near ties between look-alike letters."""
    reads: list[CellRead] = [UNKNOWN] * len(found)
    where = [i for i, f in enumerate(found) if f is not None]
    if not where:
        return reads
    crops = [crop_glyph(*found[i]) for i in where]
    scores = np.clip(_letter_scores(smooth(np.stack(crops)), templates), 0.0, 1.0)
    top = np.argsort(-scores, axis=1)[:, :3]
    for i, crop, order, row in zip(where, crops, top.tolist(), scores.tolist()):
        candidates = tuple((templates.alphabet[k], row[k]) for k in order)
        read = CellRead(candidates[0][0], candidates[0][1], candidates)
        if (use_features and candidates[0][1] - candidates[1][1] < config.RERANK_MARGIN
                and can_decide(candidates[0][0], candidates[1][0])):
            read = rerank(read, shape_features(crop, found[i][1]))
        reads[i] = read
    return reads


def read_cell(cell_gray: np.ndarray, templates: TemplateSet, use_features: bool = True) -> CellRead:
    """Letter, confidence and best three candidates for one cell image."""
    return _read_glyphs(extract_glyphs(cell_gray, 1, 1), templates, use_features)[0]


def read_grid(warp_gray: np.ndarray, layout: GridLayout, templates: TemplateSet,
              use_features: bool = True, noise: float = 0.0) -> list[list[CellRead]]:
    """Read every cell of a warped grid. Arabic templates select the Arabic reader (body + dots).
    `noise`: sensor noise left in the image (standard deviation, gray levels), when known."""
    if getattr(templates, "ratios", None) is not None:
        from .arabic import read_grid_arabic
        return read_grid_arabic(warp_gray, layout, templates, noise)
    reads = _read_glyphs(extract_glyphs(warp_gray, layout.rows, layout.cols, noise), templates, use_features)
    return [reads[r * layout.cols:(r + 1) * layout.cols] for r in range(layout.rows)]


def letters_of(reads: list[list[CellRead]]) -> list[str]:
    return ["".join(cell.letter for cell in row) for row in reads]
