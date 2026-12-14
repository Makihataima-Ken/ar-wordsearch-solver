import cv2
import numpy as np

from tests.synth import EXAMPLE_1_ROWS, place_in_scene, render_sheet


def test_sheet_corners_are_inner_frame_rectangle():
    sheet, corners = render_sheet(EXAMPLE_1_ROWS)
    assert sheet.ndim == 2 and sheet.dtype == np.uint8
    tl, tr, br, bl = corners
    assert tl[1] == tr[1] and bl[1] == br[1] and tl[0] == bl[0] and tr[0] == br[0]
    assert (tr[0] - tl[0]) / (bl[1] - tl[1]) == 10 / 10
    x, y = int(tl[0]), int(tl[1])
    assert sheet[y - 3, x - 3] < 60        # black frame just outside the corner
    assert sheet[y + 3, x + 3] > 200       # paper just inside


def test_non_square_sheet_ratio():
    _, c = render_sheet(["ABCDEFGHIJKLMN"] * 9, cell_px=40)
    assert (c[1][0] - c[0][0]) == 14 * 40 and (c[3][1] - c[0][1]) == 9 * 40


def test_sheet_has_ink_in_every_cell_and_decorations_outside():
    sheet, c = render_sheet(EXAMPLE_1_ROWS, cell_px=60)
    x0, y0 = int(c[0][0]), int(c[0][1])
    for r in range(10):
        for col in range(10):
            cell = sheet[y0 + r * 60:y0 + (r + 1) * 60, x0 + col * 60:x0 + (col + 1) * 60]
            assert (cell < 100).sum() > 20, (r, col)
    assert (sheet[:y0 - 20] < 100).sum() > 100                    # title
    assert (sheet[int(c[3][1]) + 20:] < 100).sum() > 100          # word list
    bare, cb = render_sheet(EXAMPLE_1_ROWS, decorations=False)
    assert (bare[:int(cb[0][1]) - 20] < 100).sum() == 0


def test_gridlines_option_draws_cell_lines():
    plain, c = render_sheet(EXAMPLE_1_ROWS, decorations=False)
    lined, _ = render_sheet(EXAMPLE_1_ROWS, decorations=False, gridlines=True)
    x = int(c[0][0]) + 60
    assert (lined[:, x] < 100).sum() > (plain[:, x] < 100).sum() + 400


def test_scene_homography_maps_corners():
    sheet, corners = render_sheet(EXAMPLE_1_ROWS)
    frame, frame_corners, H = place_in_scene(sheet, corners, rot_deg=30, tilt_deg=20)
    assert frame.shape == (720, 1280, 3) and frame.dtype == np.uint8
    mapped = cv2.perspectiveTransform(corners.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
    assert np.abs(mapped - frame_corners).max() < 1e-3
    assert (frame_corners > 0).all() and (frame_corners[:, 0] < 1280).all() and (frame_corners[:, 1] < 720).all()


def test_scene_shows_paper_and_background():
    sheet, corners = render_sheet(EXAMPLE_1_ROWS)
    frame, fc, _ = place_in_scene(sheet, corners, rot_deg=10)
    cx, cy = fc.mean(axis=0).astype(int)
    patch = frame[cy - 40:cy + 40, cx - 40:cx + 40]
    assert patch.max() > 200                                    # white paper in the grid
    assert frame[5, 5].max() < 200 and frame[5, 5, 2] > frame[5, 5, 0]   # brown background


def test_scene_is_deterministic_and_offset_moves_it():
    sheet, corners = render_sheet(EXAMPLE_1_ROWS)
    a, ca, _ = place_in_scene(sheet, corners, seed=3)
    b, cb, _ = place_in_scene(sheet, corners, seed=3)
    assert np.array_equal(a, b)
    _, cc, _ = place_in_scene(sheet, corners, seed=3, offset=(100, -20))
    assert np.allclose(cc - ca, [100, -20], atol=1e-6)
