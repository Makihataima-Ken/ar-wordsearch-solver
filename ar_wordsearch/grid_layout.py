"""Grid geometry: perspective warp, number of rows and columns, cell map and neighbors."""

import cv2
import numpy as np

from . import config
from . import preprocess as pp
from .types import Cell, GridLayout


# ---- perspective warp ---------------------------------------------------------

def make_layout(corners: np.ndarray, rows: int, cols: int, cell_px: int = config.CELL_PX) -> GridLayout:
    """Layout whose warp has square cells: corners TL,TR,BR,BL -> rectangle cols*cell_px x rows*cell_px."""
    corners = np.asarray(corners, np.float32)
    w, h = cols * cell_px, rows * cell_px
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    H = cv2.getPerspectiveTransform(corners, dst)
    return GridLayout(rows, cols, cell_px, corners, H, np.linalg.inv(H))


def _scale_matrix(layout: GridLayout, cell_px: int) -> np.ndarray:
    s = cell_px / layout.cell_px
    return np.diag([s, s, 1.0])


def scaled_H_inv(layout: GridLayout, cell_px: int) -> np.ndarray:
    """Homography from a warp drawn at `cell_px` per cell back to the frame."""
    return layout.H_inv @ np.linalg.inv(_scale_matrix(layout, cell_px))


def warp_grid(img: np.ndarray, layout: GridLayout, cell_px: int | None = None) -> np.ndarray:
    """Top-down view of the grid, optionally at another resolution per cell."""
    cell_px = cell_px or layout.cell_px
    H = _scale_matrix(layout, cell_px) @ layout.H
    return cv2.warpPerspective(img, H, (layout.cols * cell_px, layout.rows * cell_px), flags=cv2.INTER_LINEAR)


def rotate_layout(layout: GridLayout, k: int) -> GridLayout:
    """Layout turned by k clockwise quarter turns: its warp equals np.rot90(old_warp, -k)."""
    k %= 4
    corners = np.roll(layout.corners, k, axis=0)
    rows, cols = (layout.cols, layout.rows) if k % 2 else (layout.rows, layout.cols)
    return make_layout(corners, rows, cols, layout.cell_px)


# ---- number of rows and columns ----------------------------------------------

def remove_long_lines(gray: np.ndarray) -> np.ndarray:
    """Erase long straight dark lines (frame, printed cell lines) from a top-down gray view.

    A gray closing with a 1 x L kernel keeps only dark structures at least L long in that
    direction, i.e. the lines, even when they are faint or thin. Their darkness is then added
    back to the image. Letter strokes are far shorter than L and stay untouched."""
    h, w = gray.shape
    length = max(h, w) // 6
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (length, length)))
    out = gray.astype(np.int16)
    for ksize in ((length, 1), (1, length)):
        only_lines = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, ksize))
        darkness = paper.astype(np.int16) - only_lines
        darkness = cv2.dilate(np.clip(darkness, 0, 255).astype(np.uint8), np.ones((3, 3), np.uint8))
        out += darkness
    return np.minimum(out, paper).astype(np.uint8)


def count_lines(profile: np.ndarray, lo: int = config.GRID_MIN, hi: int = config.GRID_MAX) -> tuple[int, float]:
    """Number of equal cells along an ink projection profile.

    For each candidate n the profile is cut into n periods. In a letter grid the ink sits in
    the middle of each period and the boundaries are empty, so
        contrast(n) = (mean ink in the middle 40 %) - (mean ink in the 20 % around boundaries)
    divided by the mean ink, is high only for the true n. Returns (best n, its contrast)."""
    profile = np.asarray(profile, np.float64)
    mean = profile.mean()
    if mean <= 0:
        return lo, 0.0
    x = (np.arange(len(profile)) + 0.5) / len(profile)
    best_n, best = lo, -np.inf
    for n in range(lo, hi + 1):
        phase = (x * n) % 1.0
        center = np.abs(phase - 0.5) < 0.2
        boundary = (phase < 0.1) | (phase > 0.9)
        contrast = (profile[center].mean() - profile[boundary].mean()) / mean
        if contrast > best:
            best_n, best = n, contrast
    return best_n, float(best)


def ink_profiles(gray: np.ndarray, corners: np.ndarray, size: int = 640) -> tuple[np.ndarray, np.ndarray]:
    """Warp the quadrilateral to a size x size square and return (column profile, row profile) of letter ink."""
    dst = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
    H = cv2.getPerspectiveTransform(np.asarray(corners, np.float32), dst)
    warp = cv2.warpPerspective(gray, H, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    k = (size // 12) | 1
    binary = pp.binarize(pp.normalize_background(remove_long_lines(warp), k), "otsu")
    ink = binary.astype(np.float64) / 255
    return ink.sum(axis=0), ink.sum(axis=1)


def estimate_grid_size(gray_full: np.ndarray, corners: np.ndarray) -> tuple[int, int] | None:
    """(rows, cols) of the grid inside `corners`, or None when the content is not a regular grid."""
    col_profile, row_profile = ink_profiles(gray_full, corners, 640)
    cols, col_contrast = count_lines(col_profile)
    rows, row_contrast = count_lines(row_profile)
    if min(col_contrast, row_contrast) < config.COUNT_MIN_CONTRAST:
        return None
    return rows, cols


def build_layout(gray_full: np.ndarray, corners: np.ndarray) -> GridLayout | None:
    size = estimate_grid_size(gray_full, corners)
    if size is None:
        return None
    return make_layout(corners, size[0], size[1])


# ---- cell map -----------------------------------------------------------------

def neighbors(row: int, col: int, rows: int, cols: int) -> tuple[tuple[int, int], ...]:
    """The up-to-8 cells around (row, col) that lie inside the grid."""
    return tuple((row + dr, col + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                 if (dr or dc) and 0 <= row + dr < rows and 0 <= col + dc < cols)


def build_cell_map(layout: GridLayout) -> dict[tuple[int, int], Cell]:
    """Every cell with its center in the warp, its center in the frame and its neighbors."""
    p = layout.cell_px
    keys = [(r, c) for r in range(layout.rows) for c in range(layout.cols)]
    warp_pts = np.float64([[(c + 0.5) * p, (r + 0.5) * p] for r, c in keys])
    frame_pts = cv2.perspectiveTransform(warp_pts.reshape(-1, 1, 2), layout.H_inv).reshape(-1, 2)
    return {(r, c): Cell(r, c, (float(wp[0]), float(wp[1])), (float(fp[0]), float(fp[1])),
                         neighbors(r, c, layout.rows, layout.cols))
            for (r, c), wp, fp in zip(keys, warp_pts, frame_pts)}
