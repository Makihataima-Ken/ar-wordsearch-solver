"""Second feature for look-alike letters: holes and a few simple shape measures.

Template matching alone confuses pairs such as O/Q, O/D, I/L, U/V. When the two best
candidates are almost tied and form a known pair, these measures decide between them."""

import cv2
import numpy as np

from . import config
from .types import CellRead

# Enclosed areas of each capital letter (all others have none).
HOLES = {"A": 1, "B": 2, "D": 1, "O": 1, "P": 1, "Q": 1, "R": 1}


def _binary(glyph: np.ndarray) -> np.ndarray:
    return (glyph > 0.4 * max(int(glyph.max()), 1)).astype(np.uint8)


def count_holes(glyph: np.ndarray) -> int:
    """Number of background regions enclosed by ink (regions of a few pixels are ignored)."""
    ink = cv2.copyMakeBorder(_binary(glyph), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    n, _, stats, _ = cv2.connectedComponentsWithStats(1 - ink, connectivity=4)
    outside = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) if n > 1 else 0
    return sum(1 for i in range(1, n) if i != outside and stats[i, cv2.CC_STAT_AREA] >= 3)


def _extent(rows: np.ndarray) -> float:
    """Width between the first and last ink column over the given rows."""
    cols = np.nonzero(rows.any(axis=0))[0]
    return float(cols[-1] - cols[0] + 1) if len(cols) else 0.0


def shape_features(glyph: np.ndarray, bbox: tuple[int, int, int, int]) -> dict:
    """Measures taken on the normalized glyph (see templates.crop_glyph) and its original box."""
    b = _binary(glyph)
    ys, xs = np.nonzero(b)
    b = b[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = b.shape
    mid = b[int(0.15 * h):int(0.85 * h)]
    left = np.array([np.argmax(r) for r in mid if r.any()], float)
    band = max(1, round(0.15 * h))
    top, bottom = _extent(b[:band]), _extent(b[h - band:])
    return {
        "holes": count_holes(glyph),
        "aspect": bbox[2] / bbox[3],
        "vertical_asymmetry": float(np.abs(b.astype(np.int8) - b[::-1]).mean()),   # O mirrors top-bottom, Q (tail) does not
        "bottom_right_ink": float(b[int(0.72 * h):, int(0.72 * w):].mean()),       # E has a bottom arm, F does not
        "left_edge_straightness": float(left.std()) if len(left) else 0.0,        # D straight, O round
        "bottom_width_ratio": _extent(b[int(0.85 * h):int(0.92 * h) + 1]) / max(_extent(b[int(0.45 * h):int(0.55 * h) + 1]), 1.0),  # U wide, V pointed
        "foot_ratio": bottom / max(top, 1.0),                                      # L has a foot, I does not
        "top_right_ink": float(b[:int(0.3 * h), int(0.65 * w):].mean()),           # U has a right stroke, L does not
        "right_bar_ink": float(b[int(0.45 * h):int(0.62 * h), int(0.5 * w):].mean()),  # G has a bar, C is open
    }


# Deciders for pairs that template matching confuses. Each returns the letter the shape supports.
# Thresholds sit between the two letters' value ranges measured over the 9 template fonts
# (for example left_edge_straightness: D <= 0.49, O >= 0.68).
PAIR_RULES = {
    frozenset("OQ"): lambda f: "Q" if f["vertical_asymmetry"] > 0.10 else "O",
    frozenset("OD"): lambda f: "D" if f["left_edge_straightness"] < 0.58 else "O",
    frozenset("IL"): lambda f: "L" if f["foot_ratio"] > 1.25 else "I",
    frozenset("UV"): lambda f: "U" if f["bottom_width_ratio"] > 0.72 else "V",
    frozenset("EF"): lambda f: "E" if f["bottom_right_ink"] > 0.15 else "F",
    frozenset("UL"): lambda f: "U" if f["top_right_ink"] > 0.20 else "L",
    frozenset("CG"): lambda f: "G" if f["right_bar_ink"] > 0.10 else "C",
    # T: wide bar over a narrow foot (foot_ratio <= 0.68, aspect >= 0.75); I: foot as wide as its
    # top (1.0) and narrow (aspect <= 0.71). A webcam T whose bar came out light reads close to I.
    frozenset("TI"): lambda f: "T" if f["foot_ratio"] < f["aspect"] else "I",
}


def can_decide(a: str, b: str) -> bool:
    """True when a rule exists for this pair (so measuring the shape is worth it)."""
    return frozenset((a, b)) in PAIR_RULES or HOLES.get(a, 0) != HOLES.get(b, 0)


def decide(a: str, b: str, feats: dict) -> str | None:
    """Which of two candidate letters the measured shape supports, or None when it cannot tell."""
    rule = PAIR_RULES.get(frozenset((a, b)))
    if rule is not None:
        return rule(feats)
    # Hole count, used one way only: a hole that is seen is real, but a missing hole is weak
    # evidence, because small holes (P, B, A, R) fill in under blur and noise can break a ring.
    holes_a, holes_b = HOLES.get(a, 0), HOLES.get(b, 0)
    if holes_a != holes_b:
        more, count = (a, holes_a) if holes_a > holes_b else (b, holes_b)
        if feats["holes"] == count:
            return more
    return None


def rerank(read: CellRead, feats: dict) -> CellRead:
    """Swap the two best candidates when they are almost tied and the shape supports the second.
    Scores stay sorted; no letter outside the original candidates can appear."""
    if len(read.candidates) < 2:
        return read
    (first, s1), (second, s2) = read.candidates[:2]
    if s1 - s2 >= config.RERANK_MARGIN or decide(first, second, feats) != second:
        return read
    return CellRead(second, s1, ((second, s1), (first, s2)) + read.candidates[2:])
