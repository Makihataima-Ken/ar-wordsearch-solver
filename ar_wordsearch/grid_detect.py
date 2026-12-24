"""Find the black grid frame in a camera frame.

Contours -> convex quadrilaterals -> the one whose inside looks like regular rows and
columns of letters (not the largest one: the sheet outline is a quadrilateral too)."""

import cv2
import numpy as np

from . import config
from . import preprocess as pp
from .grid_layout import count_lines, ink_profiles
from .types import GridDetection

SCORE_SIZE = 320


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Clockwise order (as seen on screen) starting from the corner with the smallest x + y."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]                      # y points down, so ascending angle is clockwise
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def find_quad_candidates(binary: np.ndarray) -> list[np.ndarray]:
    """Convex quadrilaterals among the contours of a binary image (ink = 255)."""
    h, w = binary.shape
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    quads = []
    for contour in contours:
        if cv2.contourArea(contour) < config.QUAD_MIN_AREA * h * w:
            continue
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        quad = order_corners(_corners_from_side_lines(contour, approx))
        if (quad < 3).any() or (quad[:, 0] > w - 4).any() or (quad[:, 1] > h - 4).any():
            continue                                    # touches the image border: partly out of view
        sides = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
        if max(sides[0] / sides[2], sides[2] / sides[0], sides[1] / sides[3], sides[3] / sides[1]) > config.QUAD_MAX_SIDE_RATIO:
            continue
        quads.append(quad)
    return _drop_outer_of_nested_pairs(quads)


def _intersect(line_a, line_b) -> np.ndarray | None:
    """Intersection of two lines given as (vx, vy, x0, y0)."""
    (ax, ay, ox, oy), (bx, by, px, py) = line_a, line_b
    det = ax * by - ay * bx
    if abs(det) < 1e-9:
        return None
    t = ((px - ox) * by - (py - oy) * bx) / det
    return np.array([ox + t * ax, oy + t * ay], np.float32)


def _corners_from_side_lines(contour: np.ndarray, approx: np.ndarray) -> np.ndarray:
    """approxPolyDP cuts corners. Fit a line to the contour points of each side (ends trimmed)
    and intersect neighboring lines: corners come out accurate even when rounded or blurred."""
    pts = contour.reshape(-1, 2).astype(np.float32)
    n = len(pts)
    idx = sorted(int(np.argmin(np.abs(pts - v).sum(axis=1))) for v in approx.reshape(-1, 2))
    lines = []
    for i in range(4):
        a, b = idx[i], idx[(i + 1) % 4]
        length = (b - a) % n
        trim = int(length * 0.15)
        side = pts[[(a + k) % n for k in range(trim, length - trim + 1)]]
        if len(side) < 5:
            return approx.reshape(4, 2).astype(np.float32)
        lines.append(cv2.fitLine(side, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel())
    corners = [_intersect(lines[i - 1], lines[i]) for i in range(4)]
    if any(c is None for c in corners):
        return approx.reshape(4, 2).astype(np.float32)
    return np.array(corners, np.float32)


def _drop_outer_of_nested_pairs(quads: list[np.ndarray]) -> list[np.ndarray]:
    """A drawn frame gives two contours: its outer and its inner edge. Keep the inner one."""
    areas = [cv2.contourArea(q) for q in quads]
    keep = [True] * len(quads)
    for i, outer in enumerate(quads):
        for j, inner in enumerate(quads):
            if i != j and 0.80 <= areas[j] / areas[i] < 0.99:
                cx, cy = inner.mean(axis=0)
                if cv2.pointPolygonTest(outer, (float(cx), float(cy)), False) > 0:
                    keep[i] = False
    return [q for q, k in zip(quads, keep) if k]


def score_candidate(gray: np.ndarray, quad: np.ndarray) -> float:
    """How much the inside of the quadrilateral looks like a letter grid: the weaker of the
    row and column periodicity contrasts (see grid_layout.count_lines)."""
    col_profile, row_profile = ink_profiles(gray, quad, SCORE_SIZE)
    return min(count_lines(col_profile)[1], count_lines(row_profile)[1])


def _inset_frame(gray: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Move the corners inward past any frame ink lying along the quadrilateral's edges, so
    they sit on the inner edge of the frame (needed when only the outer edge was found)."""
    size = SCORE_SIZE
    dst = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
    H = cv2.getPerspectiveTransform(quad, dst)
    warp = cv2.warpPerspective(gray, H, (size, size), borderMode=cv2.BORDER_REPLICATE)
    # even out the light first: with a lamp from one side, one threshold for the whole sheet takes
    # the darker strip of paper for the frame and cuts rows or columns off the grid
    ink = pp.binarize(pp.normalize_background(warp, (size // 12) | 1), "otsu") > 0
    cols, rows = ink.mean(axis=0), ink.mean(axis=1)

    def thickness(profile):
        """Width of the ink band at the start of the profile (the band may begin 1-2 px in)."""
        dark = profile[:size // 8] > 0.5
        hits = np.nonzero(dark)[0]
        if len(hits) == 0 or hits[0] > 2:
            return 0
        n = int(hits[0])
        while n < len(dark) and dark[n]:
            n += 1
        return n

    left, right = thickness(cols), thickness(cols[::-1])
    top, bottom = thickness(rows), thickness(rows[::-1])
    if not (left or right or top or bottom):
        return quad
    inner = np.float32([[left, top], [size - right, top], [size - right, size - bottom], [left, size - bottom]])
    return cv2.perspectiveTransform(inner.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(4, 2).astype(np.float32)


def _edge_points(gray: np.ndarray, p0: np.ndarray, p1: np.ndarray, inward: np.ndarray,
                 reach: int = 8, samples: int = 40, min_rise: float = 20.0) -> np.ndarray:
    """Sub-pixel points on the frame's inner edge along the side p0 -> p1.

    At each sample a short intensity profile is read across the side, from outside to inside.
    The inner edge is where the dark frame turns into bright paper: the positive gradient
    peak nearest to the current estimate. A parabola through the peak gives the sub-pixel offset.
    A sample whose strongest rise stays below `min_rise` gray levels shows no edge and is skipped."""
    ts = np.linspace(0.12, 0.88, samples, dtype=np.float32)[:, None]
    base = p0[None, :] * (1 - ts) + p1[None, :] * ts                      # (samples, 2)
    offsets = np.arange(-reach, reach + 1, dtype=np.float32)
    xs = base[:, 0:1] + offsets[None, :] * inward[0]
    ys = base[:, 1:2] + offsets[None, :] * inward[1]
    profile = cv2.remap(gray, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    grad = profile[:, 2:] - profile[:, :-2]                               # central difference
    points = []
    for i in range(samples):
        g = grad[i]
        strong = np.nonzero(g >= 0.6 * g.max())[0]
        if g.max() < min_rise or len(strong) == 0:
            continue
        k = int(strong[np.argmin(np.abs(offsets[strong + 1]))])           # nearest strong rise
        while 0 < k < len(g) - 1 and (g[k + 1] > g[k] or g[k - 1] > g[k]):  # climb to the local peak
            k += 1 if g[k + 1] > g[k - 1] else -1
        sub = 0.0
        if 0 < k < len(g) - 1:
            denom = g[k - 1] - 2 * g[k] + g[k + 1]
            if denom < 0:
                sub = 0.5 * (g[k - 1] - g[k + 1]) / denom
        d = offsets[k + 1] + sub
        points.append(base[i] + d * inward)
    return np.array(points, np.float32)


def refine_corners(gray_full: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Sub-pixel corners at full resolution: locate the inner edge of the frame along each side,
    fit a robust line through the edge points and intersect neighboring lines.
    Corners are expected clockwise. A corner that would jump far keeps its old position."""
    start = np.asarray(corners, np.float32).reshape(4, 2)
    center = start.mean(axis=0)
    # how strong a real edge is depends on the light: measure the contrast around the grid
    h, w = gray_full.shape
    x0, y0 = np.clip(np.floor(start.min(axis=0)).astype(int) - 8, 0, [w - 1, h - 1])
    x1, y1 = np.clip(np.ceil(start.max(axis=0)).astype(int) + 8, 1, [w, h])
    lo, hi = pp.contrast_span(gray_full[y0:y1, x0:x1])
    min_rise = max(config.EDGE_MIN_RISE * (hi - lo), config.EDGE_MIN_RISE_ABS)
    lines = []
    for i in range(4):
        p0, p1 = start[i], start[(i + 1) % 4]
        direction = (p1 - p0) / max(float(np.linalg.norm(p1 - p0)), 1e-6)
        inward = np.array([-direction[1], direction[0]], np.float32)
        if np.dot(inward, center - p0) < 0:
            inward = -inward
        pts = _edge_points(gray_full, p0, p1, inward, min_rise=min_rise)
        if len(pts) < 10:
            return start.copy()
        lines.append(cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel())
    refined = start.copy()
    for i in range(4):
        corner = _intersect(lines[i - 1], lines[i])
        if corner is not None and np.linalg.norm(corner - start[i]) <= config.CORNER_MAX_SHIFT:
            refined[i] = corner
    return refined


def detect_grid(frame_bgr: np.ndarray) -> GridDetection | None:
    """Corners of the grid frame (inner edge) in full-frame pixels, or None when no grid is visible."""
    gray = pp.to_gray(frame_bgr)
    small, scale = pp.downscale(gray, config.DETECT_WIDTH)
    # no blur and no closing here: at this scale a wide letter sits ~2 px from the frame and
    # either operation would weld it to the frame and bend the contour.
    # The threshold offset (7) is in gray levels: stretch the contrast first, or in a dim room
    # the frame is only a few levels darker than the paper and its line breaks up.
    binary = pp.binarize(pp.stretch_contrast(small), "adaptive", 25, 7)
    best, best_score = None, config.GRID_MIN_SCORE
    for quad in find_quad_candidates(binary):
        quad = _inset_frame(small, quad)               # score the letter area, not the frame around it
        score = score_candidate(small, quad)
        if score >= best_score:
            best, best_score = quad, score
    if best is None:
        return None
    corners = order_corners(best) * scale
    return GridDetection(refine_corners(gray, corners), float(best_score))
