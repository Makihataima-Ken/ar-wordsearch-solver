from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch import preprocess as pp
from ar_wordsearch.grid_detect import detect_grid
from ar_wordsearch.grid_layout import (build_cell_map, build_layout, count_lines, estimate_grid_size,
                                       make_layout, neighbors, remove_long_lines, rotate_layout,
                                       scaled_H_inv, warp_grid)
from tests.synth import EXAMPLE_1_ROWS, place_in_scene, random_rows, render_sheet

EXAMPLES = Path(__file__).parent.parent / "data" / "examples"


def scene(rows, **kw):
    sheet_kw = {k: kw.pop(k) for k in ("font", "gridlines", "cell_px") if k in kw}
    sheet, corners = render_sheet(rows, **sheet_kw)
    frame, truth, hom = place_in_scene(sheet, corners, **kw)
    return sheet, corners, frame, truth.astype(np.float32), hom


def aligned_psnr(a, b):
    """PSNR after the best shift of at most one pixel. Rotating an image array by 90 degrees moves
    pixel centers by one pixel relative to rotating the continuous image, so allow that shift."""
    best = 0.0
    h, w = a.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            ca = a[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)]
            cb = b[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
            best = max(best, pp.psnr(ca, cb))
    return best


# ---- T2.2 warp ---------------------------------------------------------------

def test_layout_homographies_are_inverse():
    _, _, _, truth, _ = scene(EXAMPLE_1_ROWS, rot_deg=17, tilt_deg=25)
    layout = make_layout(truth, 10, 10)
    assert (layout.rows, layout.cols, layout.cell_px) == (10, 10, 64)
    prod = layout.H @ layout.H_inv
    assert np.allclose(prod / prod[2, 2], np.eye(3), atol=1e-6)
    mapped = cv2.perspectiveTransform(truth.reshape(-1, 1, 2), layout.H).reshape(-1, 2)
    assert np.allclose(mapped, [[0, 0], [640, 0], [640, 640], [0, 640]], atol=1e-3)


def test_warp_recovers_the_flat_grid():
    sheet, corners, frame, _, _ = scene(EXAMPLE_1_ROWS, rot_deg=17, tilt_deg=25, scale=0.9)
    det = detect_grid(frame)
    layout = make_layout(det.corners, 10, 10)
    warp = warp_grid(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), layout)
    assert warp.shape == (640, 640)
    x0, y0 = corners[0].astype(int)
    x1, y1 = corners[2].astype(int)
    flat = cv2.resize(sheet[y0:y1, x0:x1], (640, 640), interpolation=cv2.INTER_AREA)
    assert pp.psnr(flat, warp) > 20


def test_warp_at_other_resolution_and_scaled_inverse():
    _, _, frame, truth, _ = scene(random_rows(9, 14, 0), rot_deg=5, cell_px=50)
    layout = make_layout(truth, 9, 14)
    small = warp_grid(frame, layout, cell_px=16)
    assert small.shape == (9 * 16, 14 * 16, 3)
    inv = scaled_H_inv(layout, 16)
    back = cv2.perspectiveTransform(np.float32([[[0, 0]], [[14 * 16, 9 * 16]]]), inv).reshape(-1, 2)
    assert np.allclose(back, truth[[0, 2]], atol=1e-2)


# ---- T2.3 rows and columns ---------------------------------------------------

def test_count_lines_on_ideal_profile():
    for n in range(8, 17):
        x = np.arange(640)
        profile = (np.abs(((x * n / 640) % 1) - 0.5) < 0.2).astype(float)   # ink in the middle 40 % of each cell
        got, contrast = count_lines(profile)
        assert got == n and contrast > 1.5
    assert count_lines(np.zeros(640))[1] == 0
    assert count_lines(np.ones(640))[1] < 0.05


def test_remove_long_lines_keeps_letters():
    img = np.full((300, 300), 240, np.uint8)
    img[100:102, :] = 30                                    # strong horizontal line
    img[:, 200:201] = 150                                   # faint, thin vertical line
    cv2.putText(img, "AB", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 20, 3)
    letters_before = int((img[40:90, 20:120] < 100).sum())
    out = remove_long_lines(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert out[100:102, 130:190].min() > 225 and out[130:290, 200].min() > 225
    assert (out[40:90, 20:120] < 100).sum() == letters_before


@pytest.mark.parametrize("n", range(8, 17))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_grid_size_for_every_square_size(n, seed):
    fonts = ["arialbd.ttf", "timesbd.ttf", "consolab.ttf"]
    _, _, frame, truth, _ = scene(random_rows(n, n, seed), font=fonts[seed], cell_px=max(36, 720 // n),
                                  rot_deg=10 * seed - 8, tilt_deg=10 * seed)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    assert estimate_grid_size(gray, truth) == (n, n)


@pytest.mark.parametrize("gridlines", [False, True])
def test_grid_size_non_square(gridlines):
    _, _, frame, truth, _ = scene(random_rows(9, 14, 3), cell_px=50, gridlines=gridlines, rot_deg=12, tilt_deg=10)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    assert estimate_grid_size(gray, truth) == (9, 14)
    layout = build_layout(gray, truth)
    assert (layout.rows, layout.cols) == (9, 14)
    assert warp_grid(gray, layout).shape == (9 * 64, 14 * 64)


def test_grid_size_with_thin_letters():
    _, _, frame, truth, _ = scene(["IIIILLLLJJ"] * 10, rot_deg=5)
    assert estimate_grid_size(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), truth) == (10, 10)


def test_grid_size_from_detected_corners_end_to_end():
    for rows, tilt in ((random_rows(8, 8, 5), 30), (random_rows(16, 16, 6), 20), (random_rows(11, 13, 7), 0)):
        _, _, frame, _, _ = scene(rows, cell_px=max(36, 720 // len(rows)), rot_deg=33, tilt_deg=tilt)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        layout = build_layout(gray, detect_grid(frame).corners)
        assert layout is not None
        # corner order of a detection may start at any corner: rows/cols can come out swapped
        assert sorted((layout.rows, layout.cols)) == sorted((len(rows), len(rows[0])))


def test_grid_size_examples():
    for name, size in (("example_1.png", (10, 10)), ("example_2.jpg", (12, 12))):
        frame = cv2.imread(str(EXAMPLES / name))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        assert estimate_grid_size(gray, detect_grid(frame).corners) == size, name


def test_grid_size_rejects_non_grid_content():
    rng = np.random.default_rng(0)
    gray = np.full((720, 1280), 240, np.uint8)
    for _ in range(60):                                         # random blobs, no periodic structure
        x, y = rng.integers(350, 900), rng.integers(100, 600)
        cv2.circle(gray, (int(x), int(y)), int(rng.integers(4, 25)), 20, -1)
    quad = np.float32([[340, 80], [920, 80], [920, 640], [340, 640]])
    assert estimate_grid_size(gray, quad) is None
    assert build_layout(gray, quad) is None


# ---- T2.4 cell map -----------------------------------------------------------

def test_neighbor_counts_and_members():
    assert len(neighbors(5, 5, 12, 12)) == 8
    assert len(neighbors(0, 5, 12, 12)) == 5
    assert len(neighbors(11, 11, 12, 12)) == 3
    assert set(neighbors(5, 6, 12, 12)) == {(4, 5), (4, 6), (4, 7), (5, 5), (5, 7), (6, 5), (6, 6), (6, 7)}
    assert set(neighbors(0, 0, 8, 8)) == {(0, 1), (1, 0), (1, 1)}


def test_cell_map_centers_match_true_homography():
    sheet, corners, frame, truth, hom = scene(EXAMPLE_1_ROWS, rot_deg=40, tilt_deg=30, scale=0.9)
    layout = make_layout(detect_grid(frame).corners, 10, 10)
    cells = build_cell_map(layout)
    assert len(cells) == 100
    x0, y0 = corners[0]
    true_centers = {(r, c): cv2.perspectiveTransform(
        np.float64([[[x0 + (c + 0.5) * 60, y0 + (r + 0.5) * 60]]]), hom)[0, 0] for r in range(10) for c in range(10)}
    found = np.array([cells[k].center_frame for k in sorted(cells)])
    truth_pts = np.array([true_centers[k] for k in sorted(true_centers)])
    # detection may start at another corner: compare as point sets
    d = np.linalg.norm(found[:, None] - truth_pts[None], axis=2).min(axis=1)
    assert d.max() < 1.5
    cell = cells[(5, 6)]
    assert (cell.row, cell.col) == (5, 6) and cell.center_warp == (6.5 * 64, 5.5 * 64)
    assert set(cell.neighbors) == set(neighbors(5, 6, 10, 10))


def test_rotate_layout_swaps_rows_and_cols_and_rotates_warp():
    _, _, frame, truth, _ = scene(random_rows(9, 14, 2), cell_px=50, rot_deg=10, tilt_deg=10)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    layout = make_layout(truth, 9, 14)
    turned = rotate_layout(layout, 1)
    assert (turned.rows, turned.cols) == (14, 9)
    a, b = warp_grid(gray, turned), np.rot90(warp_grid(gray, layout), k=-1)
    assert a.shape == b.shape == (14 * 64, 9 * 64)
    assert aligned_psnr(b, a) > 30
    half = rotate_layout(layout, 2)
    assert (half.rows, half.cols) == (9, 14)
    assert aligned_psnr(np.rot90(warp_grid(gray, layout), 2), warp_grid(gray, half)) > 30
    full = rotate_layout(layout, 4)
    assert np.allclose(full.H, layout.H) and np.allclose(full.corners, layout.corners)
