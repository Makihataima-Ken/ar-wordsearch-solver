"""Arabic letters (bonus B1): split a letter into body and dots, then classify in two steps.

Many Arabic letters share one body and differ only in their dots (ب ت ث, ج ح خ, ...). A dot
is a few pixels, so plain template matching of the whole letter is dominated by the body
and confuses the members of a group. Here the body is matched alone, and the dots are
measured separately (side, count, amount of ink) and compared with what each letter needs."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import config
from .templates import TemplateSet, crop_glyph, segment, smooth, soft_mask, unit_rows
from .types import CellRead, GridLayout

LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
# (dots above, dots below) of the isolated form
DOTS = {"ا": (0, 0), "ب": (0, 1), "ت": (2, 0), "ث": (3, 0), "ج": (0, 1), "ح": (0, 0), "خ": (1, 0),
        "د": (0, 0), "ذ": (1, 0), "ر": (0, 0), "ز": (1, 0), "س": (0, 0), "ش": (3, 0), "ص": (0, 0),
        "ض": (1, 0), "ط": (0, 0), "ظ": (1, 0), "ع": (0, 0), "غ": (1, 0), "ف": (1, 0), "ق": (2, 0),
        "ك": (0, 0), "ل": (0, 0), "م": (0, 0), "ن": (1, 0), "ه": (0, 0), "و": (0, 0), "ي": (0, 2)}
# letters with the same body
GROUPS = ("ا", "بتث", "جحخ", "دذ", "رز", "سش", "صض", "طظ", "عغ", "ف", "ق", "ك", "ل", "م", "ن", "ه", "و", "ي")
GROUP_OF = {ch: g for g in GROUPS for ch in g}

TEMPLATE_FILE = Path(__file__).parent / "data" / "templates_ar.npz"
UNKNOWN = CellRead("?", 0.0, ())

_FOLD = {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ة": "ه", "ى": "ي", "ئ": "ي", "ؤ": "و"}


def normalize_word(word: str) -> str:
    """Fold a word to the 28 base letters printed on a sheet: hamza carriers become their base
    letter, ة becomes ه, ى becomes ي; vowel marks, tatweel and a lone hamza are dropped."""
    out = []
    for ch in word:
        ch = _FOLD.get(ch, ch)
        if "ً" <= ch <= "ْ" or ch in "ـءٰ":
            continue
        out.append(ch)
    return "".join(out)


@dataclass(frozen=True)
class ArabicTemplateSet(TemplateSet):
    ratios: np.ndarray = None   # (N, 2) dot ink above / below the body, relative to the body's area
    counts: np.ndarray = None   # (N, 2) dots counted above / below on the template rendering
    display: dict = None        # letter -> small image of the whole letter, for text on screen


@lru_cache(maxsize=8)
def load_arabic_templates(exclude_fonts: tuple[str, ...] = (), path: str = str(TEMPLATE_FILE)) -> ArabicTemplateSet:
    data = np.load(path)
    keep = ~np.isin(data["fonts"], exclude_fonts)
    letters, fonts, glyphs = data["letters"][keep], data["fonts"][keep], smooth(data["glyphs"][keep])
    alphabet = "".join(sorted(set(letters.tolist())))
    index = np.array([alphabet.index(ch) for ch in letters])
    display = dict(zip(data["display_letters"].tolist(), data["display"]))
    return ArabicTemplateSet(letters, fonts, glyphs, unit_rows(glyphs), alphabet, index,
                             data["ratios"][keep].astype(np.float32), data["counts"][keep].astype(np.int32), display)


def _solidity(pixels_xy: np.ndarray) -> float:
    """Area of a component divided by the area of its convex hull (1 = convex blob)."""
    p = pixels_xy.astype(np.float32)
    squares = np.concatenate([p, p + [1, 0], p + [0, 1], p + [1, 1]]).astype(np.float32)
    hull = cv2.contourArea(cv2.convexHull(squares))
    return len(p) / hull if hull > 0 else 1.0


def _count_dots(marks: list[tuple[int, int, float, float]]) -> int:
    """Number of dots in the marks on one side of a body. Each mark is (w, h, area, solidity).

    Printed dots often merge: two side by side become one wide blob, three become a triangle.
    Three marks are three dots. Two marks are two dots when about equal in size, and a merged
    pair plus the third dot when one is much larger. One mark is a pair when wide, three dots
    when it is compact but far from convex (a triangle with dents), otherwise one dot."""
    if not marks:
        return 0
    if len(marks) >= 3:
        return 3
    if len(marks) == 2:
        small, large = sorted(m[2] for m in marks)
        return 3 if large >= 1.6 * small else 2
    w, h, _, solidity = marks[0]
    aspect = w / h
    if aspect >= 1.5 or (aspect >= 1.15 and solidity < 0.80):
        return 2
    return 3 if solidity < 0.76 else 1


def _shape(roi: np.ndarray) -> tuple[int, int, float, float]:
    """(w, h, area, solidity) of the pixels set in a component's bounding-box image."""
    return roi.shape[1], roi.shape[0], float(roi.sum()), _solidity(np.argwhere(roi)[:, ::-1])


def _dot_shapes(labels, cores, core_stats, stat, i, min_core: int = 1) -> list[tuple[int, int, float, float]]:
    """Shapes to count the dots of mark `i` by. Light dots are cut wide and may run into one blob;
    when that blob holds several dark cores, these are the dots (three cores: three dots).
    Cores smaller than `min_core` px are specks, not dots."""
    x, y, w, h = (int(v) for v in stat[:4])
    roi = labels[y:y + h, x:x + w] == i
    inner = np.unique(cores[y:y + h, x:x + w][roi])
    inner = [k for k in inner.tolist() if k > 0 and core_stats[k][cv2.CC_STAT_AREA] >= min_core]
    if len(inner) < 2:
        return [_shape(roi)]
    shapes = []
    for k in inner:
        kx, ky, kw, kh = (int(v) for v in core_stats[k][:4])
        shapes.append(_shape(cores[ky:ky + kh, kx:kx + kw] == k))
    return shapes


def extract_arabic(gray: np.ndarray, rows: int, cols: int, whole: bool = False, noise: float = 0.0,
                   light: bool = True) -> list:
    """Body and dots of every cell of a top-down grid image, in one pass.

    The largest connected component of a cell is the letter's body; every other component
    of the cell is a mark (dot). A component belongs to the cell that holds its center, and may
    reach ARABIC_OVERHANG of a cell over the border: wide letters (ش ض س ص) fill almost the whole
    cell, and the warp of a bent sheet is a few pixels off. Components touching the image border
    (frame remains) and components larger than that (letters run together, grid lines) are dropped.
    Returns, per cell in row-major order, None for an empty cell or (gray-level mask of the body
    only, of the cell plus a margin of `ceil(ARABIC_OVERHANG * cell)` px on every side; body box
    (x, y, w, h) in that mask; (dot ink above / body area, dot ink below / body area); (dots above,
    dots below)). With `whole` the mask and the box cover body and dots together (for comparison
    experiments). `noise`: sensor noise left in `gray`, `light`: keep light ink (see templates.segment)."""
    h, w = gray.shape
    ch, cw = h // rows, w // cols
    out: list = [None] * (rows * cols)
    parts = segment(gray, rows, cols, noise, light)
    if parts is None:
        return out
    flat, paper, binary, core = parts
    n, labels, stats, centers = cv2.connectedComponentsWithStats(binary, connectivity=8)
    x, y, bw, bh, area = (stats[:, i] for i in range(5))
    col = np.minimum((x + bw // 2) // cw, cols - 1)
    row = np.minimum((y + bh // 2) // ch, rows - 1)
    mx, my = config.ARABIC_OVERHANG * cw, config.ARABIC_OVERHANG * ch
    inside = ((x >= col * cw - mx) & (x + bw <= (col + 1) * cw + mx) & (y >= row * ch - my)
              & (y + bh <= (row + 1) * ch + my) & (x > 0) & (y > 0) & (x + bw < w) & (y + bh < h)
              & (area >= config.ARABIC_MARK_MIN_AREA * ch * cw))
    inside[0] = False
    cells: dict[int, list[int]] = {}
    for i in np.nonzero(inside)[0].tolist():
        cells.setdefault(int(row[i] * cols + col[i]), []).append(i)
    is_body = np.zeros(n, bool)
    plan = []
    for cell, members in cells.items():
        body = max(members, key=lambda i: area[i])
        if area[body] < config.GLYPH_MIN_AREA * ch * cw:
            continue
        is_body[members if whole else body] = True
        plan.append((cell, body, [i for i in members if i != body]))
    if not plan:
        return out
    pad = int(np.ceil(config.ARABIC_OVERHANG * max(ch, cw)))
    soft = soft_mask(flat, paper, np.where(is_body, 255, 0).astype(np.uint8)[labels])
    soft = cv2.copyMakeBorder(soft, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    padded = cv2.copyMakeBorder(labels, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    _, cores, core_stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_and(core, binary), connectivity=8)
    min_core = max(1, round(config.ARABIC_DOT_CORE_MIN_AREA * ch * cw))
    for cell, body, marks in plan:
        sides: tuple[list, list] = ([], [])
        ink = [0.0, 0.0]
        for i in marks:
            below = int((centers[i][1] - y[body]) / bh[body] >= config.ARABIC_ABOVE_SPLIT)
            sides[below].extend(_dot_shapes(labels, cores, core_stats, stats[i], i, min_core))
            ink[below] += float(area[i])
        r, c = divmod(cell, cols)
        window = np.s_[r * ch:(r + 1) * ch + 2 * pad, c * cw:(c + 1) * cw + 2 * pad]
        part = [body] + marks if whole else [body]
        own = cv2.dilate(np.isin(padded[window], part).astype(np.uint8), np.ones((3, 3), np.uint8))
        mask = soft[window] * own
        x0, y0 = int(x[part].min()), int(y[part].min())
        box = (x0 - c * cw + pad, y0 - r * ch + pad,
               int((x[part] + bw[part]).max()) - x0, int((y[part] + bh[part]).max()) - y0)
        out[cell] = (mask, box, (ink[0] / area[body], ink[1] / area[body]),
                     (_count_dots(sides[0]), _count_dots(sides[1])))
    return out


def split_body_dots(cell_gray: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int], int, int] | None:
    """(mask of the body without dots, body box, dots above, dots below) of one cell, or None."""
    found = extract_arabic(cell_gray, 1, 1)[0]
    if found is None:
        return None
    mask, box, _, (above, below) = found
    return mask, box, above, below


def _read(found: list, templates: ArabicTemplateSet) -> list[CellRead]:
    """Step 1: correlate the body with every body template. Step 2: subtract a penalty from each
    template's score for dots that do not fit it. The letters of one body group get the same
    body score, so the dots decide inside the group; they stay in the candidate list with a
    lower score, which lets the tolerant word search recover a letter whose dot was lost.

    In small cells the dots fuse with the body and the "body" is the whole letter. For that
    case the template set also holds every dotted letter as a whole (expecting no separate
    dots), so such a cell falls back to ordinary whole-letter matching."""
    reads: list[CellRead] = [UNKNOWN] * len(found)
    where = [i for i, f in enumerate(found) if f is not None]
    if not where:
        return reads
    crops = np.stack([crop_glyph(found[i][0], found[i][1]) for i in where])
    body = np.clip(unit_rows(smooth(crops)) @ templates.matrix.T, 0.0, 1.0)            # (M, N)
    ratios = np.float32([found[i][2] for i in where])                                   # (M, 2)
    counts = np.int32([found[i][3] for i in where])
    ratio_gap = (np.abs(ratios[:, None] - templates.ratios[None]).sum(-1)
                 / (ratios.sum(-1)[:, None] + templates.ratios.sum(-1)[None] + 1e-6))
    # one blurred blob may be one dot or three fused ones: never count more than one step per side,
    # and let the amount of dot ink (ratio_gap) separate those cases
    count_gap = np.minimum(1, np.abs(counts[:, None] - templates.counts[None])).sum(-1) / 2.0
    scores = body - config.ARABIC_RATIO_WEIGHT * ratio_gap - config.ARABIC_COUNT_WEIGHT * count_gap
    per_letter = np.full((len(where), len(templates.alphabet)), -1.0, np.float32)
    for k in range(len(templates.alphabet)):
        per_letter[:, k] = scores[:, templates.letter_index == k].max(axis=1)
    per_letter = np.clip(per_letter, 0.0, 1.0)
    top = np.argsort(-per_letter, axis=1)[:, :3]
    for i, order, row in zip(where, top.tolist(), per_letter.tolist()):
        candidates = tuple((templates.alphabet[k], row[k]) for k in order)
        reads[i] = CellRead(candidates[0][0], candidates[0][1], candidates)
    return reads


def read_cell_arabic(cell_gray: np.ndarray, templates: ArabicTemplateSet) -> CellRead:
    """Letter, confidence and best three candidates for one cell image."""
    return _read(extract_arabic(cell_gray, 1, 1), templates)[0]


def read_grid_arabic(warp_gray: np.ndarray, layout: GridLayout, templates: ArabicTemplateSet,
                     noise: float = 0.0, light: bool = True) -> list[list[CellRead]]:
    """Read every cell of a warped grid of Arabic letters (`light`: see templates.segment)."""
    reads = _read(extract_arabic(warp_gray, layout.rows, layout.cols, noise=noise, light=light), templates)
    return [reads[r * layout.cols:(r + 1) * layout.cols] for r in range(layout.rows)]
