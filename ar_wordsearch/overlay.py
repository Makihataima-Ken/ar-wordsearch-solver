"""Everything drawn on the camera frame: word highlights projected onto the sheet, status bar.

The highlights are drawn once on a flat top-down canvas (one cell = `cell_px` pixels) and
that canvas is warped into the frame with the current pose every frame, so the lines keep
the perspective of the paper."""

import cv2
import numpy as np

from .state_machine import State
from .types import WordResult

# Ten colors that stay apart from each other and from black print on white paper (BGR).
PALETTE = ((60, 60, 230), (60, 170, 250), (40, 220, 220), (80, 200, 80), (200, 200, 40),
           (230, 140, 50), (220, 80, 140), (200, 70, 220), (120, 110, 250), (140, 220, 170))
MISSING_COLOR = (150, 150, 150)
CANVAS_CELL = 32
LINE_WIDTH = 0.62          # highlight thickness as a fraction of the cell
OVERLAY_ALPHA = 0.45

STATE_COLORS = {State.SEARCH: (0, 200, 255), State.LOCK: (0, 255, 255), State.READ: (255, 200, 0),
                State.TRACK: (80, 220, 80), State.LOST: (60, 60, 255)}


def color_for(index: int) -> tuple[int, int, int]:
    return PALETTE[index % len(PALETTE)]


# ---- canvas ---------------------------------------------------------------------------

def _stroke(shape, start, end, cell_px: int, outline: bool) -> np.ndarray:
    """Coverage mask (0..255) of one highlight: a thick line with round ends from the first to
    the last cell center. `outline` keeps only its border and a thin center line."""
    mask = np.zeros(shape, np.uint8)
    p0 = (int((start[1] + 0.5) * cell_px), int((start[0] + 0.5) * cell_px))
    p1 = (int((end[1] + 0.5) * cell_px), int((end[0] + 0.5) * cell_px))
    thick = max(3, int(round(LINE_WIDTH * cell_px)))
    cv2.line(mask, p0, p1, 255, thick, cv2.LINE_AA)
    if outline:
        border = max(2, cell_px // 10)
        cv2.line(mask, p0, p1, 0, max(1, thick - 2 * border), cv2.LINE_AA)
        cv2.line(mask, p0, p1, 255, max(1, cell_px // 16), cv2.LINE_AA)
        cv2.circle(mask, p0, border, 255, -1, cv2.LINE_AA)
        cv2.circle(mask, p1, border, 255, -1, cv2.LINE_AA)
    return mask


def render_canvas(rows: int, cols: int, results: list[WordResult], cell_px: int = CANVAS_CELL) -> np.ndarray:
    """Top-down BGRA picture of all highlights, transparent elsewhere (color premultiplied by
    alpha). A found word is a filled band, an uncertain word an outlined band, a missing word
    nothing. Word i always gets color i, so colors match the status bar."""
    canvas = np.zeros((rows * cell_px, cols * cell_px, 4), np.float32)
    for index, result in enumerate(results):
        if result.status == "missing":
            continue
        color = np.array(color_for(index) + (255,), np.float32)
        for occurrence in result.occurrences:
            mask = _stroke(canvas.shape[:2], occurrence.cells[0], occurrence.cells[-1], cell_px,
                           outline=result.status == "uncertain")
            ys, xs = np.nonzero(mask)
            if len(ys) == 0:
                continue
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            m = mask[y0:y1, x0:x1, None].astype(np.float32) / 255.0
            canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1.0 - m) + color * m
    return np.round(canvas).astype(np.uint8)


PATH_WIDTH = 0.36          # free-path line thickness as a fraction of the cell


def render_canvas_paths(rows: int, cols: int, paths: list, cell_px: int = CANVAS_CELL) -> np.ndarray:
    """Top-down BGRA canvas for free-path words. `paths[i]` is the cell sequence of word i
    (or None): a line through the cell centers in order with round joins, a disc with the
    digit 1 on the first letter and an arrowhead on the last one. Word i gets color i."""
    canvas = np.zeros((rows * cell_px, cols * cell_px, 4), np.float32)
    thick = max(3, int(round(PATH_WIDTH * cell_px)))
    for index, path in enumerate(paths):
        if not path:
            continue
        centers = np.array([((c + 0.5) * cell_px, (r + 0.5) * cell_px) for r, c in path], np.float64)
        mask = np.zeros(canvas.shape[:2], np.uint8)
        if len(centers) > 1:
            step = centers[-1] - centers[-2]
            step /= np.linalg.norm(step)
            side = np.array([-step[1], step[0]])
            tip = centers[-1] + step * 0.42 * cell_px
            back = centers[-1] - step * 0.12 * cell_px
            line = centers.copy()
            line[-1] = back                                              # the line stops where the arrowhead starts
            cv2.polylines(mask, [np.round(line).astype(np.int32)], False, 255, thick, cv2.LINE_AA)
            head = np.array([tip, back + side * 0.40 * cell_px, back - side * 0.40 * cell_px])
            cv2.fillPoly(mask, [np.round(head).astype(np.int32)], 255, cv2.LINE_AA)
        start = tuple(np.round(centers[0]).astype(int).tolist())
        radius = int(round(0.36 * cell_px))
        cv2.circle(mask, start, radius, 255, -1, cv2.LINE_AA)
        m = mask[..., None].astype(np.float32) / 255.0
        canvas = canvas * (1.0 - m) + np.array(color_for(index) + (255,), np.float32) * m
        digit = np.zeros(canvas.shape[:2], np.uint8)
        scale = cell_px / 46.0
        (tw, th), _ = cv2.getTextSize("1", cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(digit, "1", (start[0] - tw // 2, start[1] + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, 2,
                    cv2.LINE_AA)
        d = digit[..., None].astype(np.float32) / 255.0
        canvas = canvas * (1.0 - d) + np.array((20, 20, 20, 255), np.float32) * d
    return np.round(canvas).astype(np.uint8)


class CanvasCache:
    """Re-render the canvas only when the results (or the grid size) change."""

    def __init__(self, cell_px: int = CANVAS_CELL):
        self.cell_px = cell_px
        self._key = None
        self._canvas = None

    def get(self, rows: int, cols: int, results: list[WordResult]) -> np.ndarray:
        key = (rows, cols, tuple(results))
        if key != self._key:
            self._key, self._canvas = key, render_canvas(rows, cols, results, self.cell_px)
        return self._canvas

    def get_paths(self, rows: int, cols: int, paths: tuple) -> np.ndarray:
        """Same for free-path words; a changed choice of paths is a new key."""
        key = ("paths", rows, cols, paths)
        if key != self._key:
            self._key, self._canvas = key, render_canvas_paths(rows, cols, list(paths), self.cell_px)
        return self._canvas


# ---- projection -------------------------------------------------------------------------

def mask_occluded(canvas: np.ndarray, occluded: np.ndarray, cell_px: int = CANVAS_CELL) -> np.ndarray:
    """Canvas with covered cells made transparent, so a hand stays in front of the highlights."""
    if not occluded.any():
        return canvas
    keep = cv2.resize((~occluded).astype(np.uint8), (canvas.shape[1], canvas.shape[0]), interpolation=cv2.INTER_NEAREST)
    return canvas * keep[..., None]


def project_overlay(frame: np.ndarray, canvas: np.ndarray, H_inv_canvas: np.ndarray,
                    alpha: float = OVERLAY_ALPHA) -> np.ndarray:
    """Warp the canvas into the frame (canvas px -> frame px by `H_inv_canvas`) and blend it in
    place, translucent so the printed letters stay readable. Only the bounding rectangle of
    the projected canvas is touched."""
    ch, cw = canvas.shape[:2]
    quad = cv2.perspectiveTransform(np.float32([[[0, 0], [cw, 0], [cw, ch], [0, ch]]]), H_inv_canvas)[0]
    fh, fw = frame.shape[:2]
    x0, y0 = np.floor(quad.min(axis=0)).astype(int)
    x1, y1 = np.ceil(quad.max(axis=0)).astype(int) + 1
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, fw), min(y1, fh)
    if x1 <= x0 or y1 <= y0:
        return frame
    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    warped = cv2.warpPerspective(canvas, shift @ H_inv_canvas, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR)
    drawn = warped[..., 3] > 0
    if not drawn.any():
        return frame
    roi = frame[y0:y1, x0:x1]
    px = warped[drawn].astype(np.uint32)                                   # only the highlighted pixels
    weight = int(round(alpha * 256))
    keep = 65280 - px[:, 3:4] * weight                                     # 255*256 - alpha*coverage
    roi[drawn] = ((roi[drawn].astype(np.uint32) * keep + px[:, :3] * (weight * 255)) // 65280).astype(np.uint8)
    return frame


def reprojection_error(H: np.ndarray, src_pts: np.ndarray, dst_pts: np.ndarray) -> float:
    """Mean distance in px between `src_pts` mapped by H and `dst_pts`."""
    mapped = cv2.perspectiveTransform(np.float32(src_pts).reshape(-1, 1, 2), np.float64(H)).reshape(-1, 2)
    return float(np.linalg.norm(mapped - np.float32(dst_pts).reshape(-1, 2), axis=1).mean())


# ---- status bar ------------------------------------------------------------------------------

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _word_strip(label: str, glyphs: dict, height: int) -> np.ndarray | None:
    """Ink mask of a word built from letter images, first letter at the right (Arabic reading
    order). OpenCV's built-in fonts have no Arabic letters. None when a letter has no image."""
    parts = []
    for ch in label:
        if ch == "?":
            (tw, th), _ = cv2.getTextSize("?", _FONT, 0.8, 2)
            tile = np.zeros((40, tw + 4), np.uint8)
            cv2.putText(tile, "?", (2, 27), _FONT, 0.8, 255, 2, cv2.LINE_AA)
            parts.append(tile)
            continue
        glyph = glyphs.get(ch)
        if glyph is None:
            return None
        cols = np.nonzero(glyph.max(axis=0))[0]
        parts.append(np.pad(glyph[:, cols[0]:cols[-1] + 1], ((0, 0), (2, 2))))
    strip = np.hstack(parts[::-1])[3:37]                    # the tiles have empty rows above and below
    width = max(1, round(strip.shape[1] * height / strip.shape[0]))
    return cv2.resize(strip, (width, height), interpolation=cv2.INTER_AREA)


def draw_status_bar(frame: np.ndarray, results: list[WordResult], state: State, fps: float,
                    glyphs: dict | None = None, label: str = "") -> int:
    """Strip along the bottom of the frame: found count, one chip per word (filled in the word's
    highlight color = found, outlined with '?' = uncertain, gray outline = missing), state and
    FPS. Chips wrap to more rows when the frame is narrow. Returns the y where the bar starts.
    `glyphs` (letter -> image) is used to write words in a script the built-in font lacks.
    `label` (ASCII, e.g. the word list and the language) is written in gray before the state."""
    h, w = frame.shape[:2]
    scale = max(0.42, 0.55 * w / 1280)
    thick = 1
    row_h = int(round(46 * scale)) + 6
    pad = int(round(10 * scale)) + 2

    found = sum(r.status == "found" for r in results)
    head = f"FOUND {found}/{len(results)}"
    tail = f"{state.name}  {fps:4.1f} FPS"
    head_w = cv2.getTextSize(head, _FONT, scale, 2)[0][0]
    tail_w = cv2.getTextSize(tail, _FONT, scale, 2)[0][0]
    if label:
        label_w = cv2.getTextSize(label + "  ", _FONT, scale, thick)[0][0]
        tail_w += label_w

    # place the chips: first row shares the line with the head and the tail
    chips, x, row = [], pad + head_w + 2 * pad, 0
    for index, result in enumerate(results):
        text = result.word + ("?" if result.status == "uncertain" else "")
        strip = None
        if glyphs and not text.isascii():
            strip = _word_strip(text, glyphs, row_h - 8)
        chip_w = (strip.shape[1] if strip is not None else cv2.getTextSize(text, _FONT, scale, thick)[0][0]) + 2 * pad
        limit = w - pad - (tail_w + 2 * pad if row == 0 else 0)
        if x + chip_w > limit and x > pad:
            row, x = row + 1, pad
        chips.append((index, result, text, x, row, chip_w, strip))
        x += chip_w + pad // 2 + 2
    rows = row + 1
    top = h - rows * row_h - pad
    frame[top:] = (frame[top:].astype(np.uint16) * 60 // 256).astype(np.uint8)    # dark, slightly see-through

    def baseline(r):
        return top + pad // 2 + r * row_h + int(row_h * 0.68)

    cv2.putText(frame, head, (pad, baseline(0)), _FONT, scale, (255, 255, 255), 2, cv2.LINE_AA)
    if label:
        cv2.putText(frame, label, (w - pad - tail_w, baseline(0)), _FONT, scale, (190, 190, 190), thick, cv2.LINE_AA)
        cv2.putText(frame, tail, (w - pad - tail_w + label_w, baseline(0)), _FONT, scale, STATE_COLORS[state], 2,
                    cv2.LINE_AA)
    else:
        cv2.putText(frame, tail, (w - pad - tail_w, baseline(0)), _FONT, scale, STATE_COLORS[state], 2, cv2.LINE_AA)
    for index, result, text, x, r, chip_w, strip in chips:
        y0, y1 = top + pad // 2 + r * row_h + 3, top + pad // 2 + (r + 1) * row_h - 3
        color = color_for(index)
        if result.status == "found":
            cv2.rectangle(frame, (x, y0), (x + chip_w, y1), color, -1)
            text_color = (20, 20, 20)
        elif result.status == "uncertain":
            cv2.rectangle(frame, (x, y0), (x + chip_w, y1), color, 2)
            text_color = color
        else:
            cv2.rectangle(frame, (x, y0), (x + chip_w, y1), MISSING_COLOR, 1)
            text_color = MISSING_COLOR
        if strip is None:
            cv2.putText(frame, text, (x + pad, baseline(r)), _FONT, scale, text_color, thick, cv2.LINE_AA)
            continue
        sy, sx = y0 + 1, x + pad
        region = frame[sy:sy + strip.shape[0], sx:sx + strip.shape[1]]
        alpha = strip[:region.shape[0], :region.shape[1], None].astype(np.float32) / 255.0
        region[:] = (region * (1 - alpha) + np.float32(text_color) * alpha).astype(np.uint8)
    return top


def draw_notice(frame: np.ndarray, text: str) -> None:
    """Short message (ASCII) in white on a dark box, centered near the top of the frame. A long
    message is written smaller so that it stays inside the frame."""
    h, w = frame.shape[:2]
    scale = max(0.5, 0.7 * w / 1280)
    (tw, th), base = cv2.getTextSize(text, _FONT, scale, 2)
    room = w - 2 * int(round(12 * scale)) - 8
    if tw > room:
        scale *= room / tw
        (tw, th), base = cv2.getTextSize(text, _FONT, scale, 2)
    pad = int(round(12 * scale))
    x0 = max(0, (w - tw) // 2 - pad)
    x1, y0 = min(w, x0 + tw + 2 * pad), int(round(16 * scale))
    y1 = y0 + th + base + 2 * pad
    frame[y0:y1, x0:x1] = (frame[y0:y1, x0:x1].astype(np.uint16) * 50 // 256).astype(np.uint8)
    cv2.putText(frame, text, (x0 + pad, y0 + pad + th), _FONT, scale, (255, 255, 255), 2, cv2.LINE_AA)
