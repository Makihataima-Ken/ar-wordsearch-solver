"""Glyph normalization shared by the template builder and the letter reader."""

import cv2
import numpy as np

from . import config


def fit_glyph(mask: np.ndarray, size: int = config.GLYPH_SIZE, inner: int = config.GLYPH_INNER) -> np.ndarray:
    """Scale a tight glyph mask so its longer side is `inner` px and center it on a size x size image."""
    h, w = mask.shape
    s = inner / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    small = cv2.resize(mask, (nw, nh), interpolation=interp)
    out = np.zeros((size, size), np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = small
    return out
