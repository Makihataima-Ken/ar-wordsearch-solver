from itertools import permutations

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid_detect import detect_grid, order_corners, refine_corners
from tests.synth import (EXAMPLE_1_IMAGE, EXAMPLE_1_ROWS, EXAMPLE_2_IMAGE, background, place_in_scene, random_rows,
                         render_sheet)


def corner_error(found, truth):
    """Largest distance from a true corner to its nearest found corner."""
    d = np.linalg.norm(truth[:, None, :] - found[None, :, :], axis=2)
    assert sorted(d.argmin(axis=1)) == [0, 1, 2, 3], "corners must pair one to one"
    return d.min(axis=1).max()


def is_clockwise(c):
    a, b, d = c[1] - c[0], c[2] - c[1], c[3] - c[2]
    return a[0] * b[1] - a[1] * b[0] > 0 and b[0] * d[1] - b[1] * d[0] > 0


def quad_area(c):
    return cv2.contourArea(np.asarray(c, np.float32))


def framed_page(draw_inside):
    """White page with a black rectangular border; `draw_inside(img, x0, y0, x1, y1)` fills it."""
    page = np.full((1000, 800), 250, np.uint8)
    x0, y0, x1, y1 = 100, 150, 700, 750
    cv2.rectangle(page, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), 20, 8)
    draw_inside(page, x0, y0, x1, y1)
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    return place_in_scene(page, corners, rot_deg=8, tilt_deg=10)[0]


def test_order_corners_is_permutation_invariant_and_clockwise():
    rect = np.array([[10, 20], [110, 25], [105, 90], [8, 80]], np.float32)
    expected = order_corners(rect)
    assert np.array_equal(expected[0], [10, 20]) and is_clockwise(expected)
    for perm in permutations(range(4)):
        assert np.array_equal(order_corners(rect[list(perm)]), expected)


@pytest.mark.parametrize("rot", [0, 30, 90, 200])
@pytest.mark.parametrize("tilt", [0, 30])
def test_detects_grid_frame_under_rotation_and_tilt(rot, tilt):
    sheet, corners = render_sheet(EXAMPLE_1_ROWS)
    frame, truth, hom = place_in_scene(sheet, corners, rot_deg=rot, tilt_deg=tilt, scale=0.9)
    assert (truth > 5).all() and (truth[:, 0] < 1275).all() and (truth[:, 1] < 715).all()
    det = detect_grid(frame)
    assert det is not None
    assert det.corners.shape == (4, 2) and det.corners.dtype == np.float32
    assert is_clockwise(det.corners)
    assert corner_error(det.corners, truth) < 4


def test_picks_grid_frame_not_paper_outline():
    sheet, corners = render_sheet(EXAMPLE_1_ROWS)
    frame, truth, hom = place_in_scene(sheet, corners, rot_deg=15, tilt_deg=10, scale=0.8)
    h, w = sheet.shape
    paper = cv2.perspectiveTransform(np.float64([[[0, 0], [w, 0], [w, h], [0, h]]]), hom)[0]
    det = detect_grid(frame)
    assert quad_area(det.corners) < 0.7 * quad_area(paper)
    assert corner_error(det.corners, truth) < 4


@pytest.mark.parametrize("size,font", [(8, "arial.ttf"), (12, "timesbd.ttf"), (16, "consolab.ttf")])
def test_detects_all_grid_sizes(size, font):
    sheet, corners = render_sheet(random_rows(size, size, seed=size), font=font,
                                  cell_px=max(36, 720 // size))
    frame, truth, _ = place_in_scene(sheet, corners, rot_deg=-12, tilt_deg=15)
    det = detect_grid(frame)
    assert det is not None and corner_error(det.corners, truth) < 4


def test_detects_non_square_grid():
    sheet, corners = render_sheet(random_rows(9, 14, seed=1), cell_px=50)
    frame, truth, _ = place_in_scene(sheet, corners, rot_deg=20, tilt_deg=10)
    det = detect_grid(frame)
    assert det is not None and corner_error(det.corners, truth) < 4


def test_detects_grid_with_printed_cell_lines():
    sheet, corners = render_sheet(EXAMPLE_1_ROWS, gridlines=True)
    frame, truth, _ = place_in_scene(sheet, corners, rot_deg=10, tilt_deg=15)
    det = detect_grid(frame)
    assert det is not None and corner_error(det.corners, truth) < 5


def test_rejects_blank_background():
    assert detect_grid(background((1280, 720), seed=4)) is None


def test_rejects_framed_text_page():
    def paragraphs(img, x0, y0, x1, y1):
        text = "the quick brown fox jumps over a lazy dog while reading a long page"
        for i, y in enumerate(range(y0 + 40, y1 - 10, 34)):
            line = text[(i * 7) % 20:][:38 + (i * 5) % 9]
            cv2.putText(img, line, (x0 + 15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 20, 2, cv2.LINE_AA)
    assert detect_grid(framed_page(paragraphs)) is None


def test_rejects_empty_frame():
    assert detect_grid(framed_page(lambda *a: None)) is None


def test_rejects_grid_with_a_corner_outside_the_frame():
    sheet, corners = render_sheet(EXAMPLE_1_ROWS)
    frame, truth, _ = place_in_scene(sheet, corners, rot_deg=10, offset=(520, 0))
    assert (truth[:, 0] > 1280).any()
    assert detect_grid(frame) is None


def test_example_2_photo():
    frame = cv2.imread(str(EXAMPLE_2_IMAGE))
    det = detect_grid(frame)
    assert det is not None
    by_eye = np.float32([(447, 136), (893, 203), (841, 678), (360, 602)])
    assert corner_error(det.corners, by_eye) < 12
    assert abs(quad_area(det.corners) / quad_area(by_eye) - 1) < 0.15


def test_example_1_flat_scan():
    det = detect_grid(cv2.imread(str(EXAMPLE_1_IMAGE)))
    assert det is not None
    # 1240x1754 scan is downscaled by VideoSource in the app; here it is used at full size
    truth = np.float32([(101, 251), (1139, 251), (1139, 1289), (101, 1289)])
    assert corner_error(det.corners, truth) < 4


def test_refine_corners_reaches_subpixel_accuracy():
    sheet, corners = render_sheet(EXAMPLE_1_ROWS)
    frame, truth, _ = place_in_scene(sheet, corners, rot_deg=17, tilt_deg=25, scale=0.9)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rough = (truth + np.float32([[2, -2], [-2, 1], [1, 2], [-1, -2]])).astype(np.float32)
    refined = refine_corners(gray, rough)
    assert np.linalg.norm(refined - truth, axis=1).max() < 1.0
    det = detect_grid(frame)
    assert corner_error(det.corners, truth) < 1.0


def test_refine_corners_keeps_original_when_it_would_jump():
    gray = np.full((200, 200), 200, np.uint8)
    gray[120:, 120:] = 20                                   # only corner is 21 px away
    start = np.float32([[100, 105], [50, 50], [60, 150], [150, 60]])
    assert np.abs(refine_corners(gray, start) - start).max() <= 6


# ---- low light ---------------------------------------------------------------------------------

@pytest.mark.parametrize("scale,rot,tilt", [(0.8, 8, 15), (0.5, 8, 15), (0.9, 30, 0), (0.6, -12, 25), (0.5, 200, 30)])
@pytest.mark.parametrize("light,noise", [(0.1, 6), (0.05, 3)])
def test_detects_grid_in_a_dim_frame(scale, rot, tilt, light, noise):
    """The frame is only 5-25 gray levels darker than the paper here."""
    from tests.synth import low_light
    sheet, corners = render_sheet(EXAMPLE_1_ROWS)
    frame, truth, _ = place_in_scene(sheet, corners, rot_deg=rot, tilt_deg=tilt, scale=scale)
    det = detect_grid(low_light(frame, light, noise))
    assert det is not None
    assert corner_error(det.corners, truth) < 4


def test_corner_refinement_works_in_a_dim_frame():
    """The edge of the frame is a step of ~23 gray levels at a tenth of the light: it must
    still be found, or the corners keep the coarse position of the detection scale."""
    sheet, corners = render_sheet(EXAMPLE_1_ROWS)
    frame, truth, _ = place_in_scene(sheet, corners, rot_deg=15, tilt_deg=10, scale=0.8)
    dim = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) * 0.1).astype(np.uint8)
    rough = order_corners(truth) + np.float32([[2, -2], [-2, 2], [2, 2], [-2, -2]])
    refined = refine_corners(dim, rough)
    assert corner_error(rough, truth) > 2.5
    assert corner_error(refined, truth) < 1.0


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
@pytest.mark.parametrize("dark", [0.25, 0.15])
def test_side_light_does_not_cut_rows_off_the_grid(angle, dark):
    """A lamp from one side leaves a strip of the paper as dark as the average ink. That strip
    was taken for the frame line, and up to two rows or columns were cut away with it."""
    from ar_wordsearch.grid_layout import build_layout
    from tests.synth import low_light, random_rows
    sheet, corners = render_sheet(random_rows(12, 12, 12), gridlines=True)
    frame, truth, _ = place_in_scene(sheet, corners, rot_deg=8, tilt_deg=15, scale=0.85, seed=1)
    h, w = frame.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    ramp = x / w * np.cos(np.radians(angle)) + y / h * np.sin(np.radians(angle))
    ramp = (ramp - ramp.min()) / (ramp.max() - ramp.min())
    lit = low_light(frame * (dark + (1 - dark) * ramp)[..., None], 0.6, 2)
    det = detect_grid(lit)
    assert det is not None and corner_error(det.corners, truth) < 1.0
    layout = build_layout(cv2.cvtColor(lit, cv2.COLOR_BGR2GRAY), det.corners)
    assert (layout.rows, layout.cols) == (12, 12)
