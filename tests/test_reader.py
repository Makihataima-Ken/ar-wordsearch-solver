import time

import cv2
import numpy as np
import pytest

from ar_wordsearch import preprocess as pp
from ar_wordsearch.grid_detect import detect_grid
from ar_wordsearch.grid_layout import build_layout, make_layout, rotate_layout, warp_grid
from ar_wordsearch.reader import lead, letters_of, ncc_scores, read_cell, read_grid
from ar_wordsearch.templates import load_templates
from ar_wordsearch.types import CellRead
from tests.helpers import cell_image
from tests.synth import (EXAMPLE_1_IMAGE, EXAMPLE_1_ROWS, EXAMPLE_2_IMAGE, EXAMPLE_2_ROWS, place_in_scene,
                         random_rows, render_sheet)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@pytest.fixture(scope="module")
def templates():
    return load_templates()


def read_image(path, templates, rows):
    """Detect, warp and read; try the 4 rotations and return the letters closest to `rows`."""
    frame = cv2.imread(str(path))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    layout = build_layout(gray, detect_grid(frame).corners)
    best = (-1, None)
    for k in range(4):
        turned = rotate_layout(layout, k)
        got = letters_of(read_grid(warp_grid(gray, turned), turned, templates))
        if len(got) == len(rows) and len(got[0]) == len(rows[0]):
            ok = sum(a == b for g, r in zip(got, rows) for a, b in zip(g, r))
            best = max(best, (ok, got))
    return best


def test_ncc_scores_equal_match_template(templates):
    rng = np.random.default_rng(0)
    glyph = templates.glyphs[rng.integers(len(templates.glyphs))]
    glyph = cv2.GaussianBlur(glyph, (5, 5), 0)
    scores = ncc_scores(glyph, templates)
    assert scores.shape == (len(templates.letters),)
    for i in rng.integers(0, len(templates.letters), 5):
        expected = cv2.matchTemplate(glyph, templates.glyphs[i], cv2.TM_CCOEFF_NORMED)[0, 0]
        assert scores[i] == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("font", ["arialbd.ttf", "timesbd.ttf", "consolab.ttf", "arial.ttf"])
def test_reads_every_letter_of_known_fonts(templates, font):
    for ch in LETTERS:
        got = read_cell(cell_image(ch, font), templates)
        assert got.letter == ch, (font, ch, got)
        assert got.confidence > 0.9


def test_candidates_are_three_distinct_letters_in_descending_order(templates):
    got = read_cell(cell_image("O"), templates)
    assert isinstance(got, CellRead) and len(got.candidates) == 3
    letters = [c[0] for c in got.candidates]
    scores = [c[1] for c in got.candidates]
    assert len(set(letters)) == 3 and scores == sorted(scores, reverse=True)
    assert got.candidates[0] == (got.letter, got.confidence)
    assert 0 <= got.confidence <= 1


def test_blank_cell_reads_as_unknown(templates):
    assert read_cell(np.full((64, 64), 245, np.uint8), templates) == CellRead("?", 0.0, ())


def test_read_grid_and_letters_of_on_synthetic_scene(templates):
    rows = random_rows(9, 14, seed=4)
    sheet, corners = render_sheet(rows, cell_px=50, font="verdanab.ttf")
    frame, truth, _ = place_in_scene(sheet, corners, rot_deg=12, tilt_deg=20)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    layout = make_layout(truth.astype(np.float32), 9, 14)
    reads = read_grid(warp_grid(gray, layout), layout, templates)
    assert len(reads) == 9 and all(len(r) == 14 for r in reads)
    assert letters_of(reads) == rows


def test_example_1_is_read_exactly(templates):
    ok, got = read_image(EXAMPLE_1_IMAGE, templates, EXAMPLE_1_ROWS)
    assert got == EXAMPLE_1_ROWS


def test_example_2_photo_is_read_almost_exactly(templates):
    ok, got = read_image(EXAMPLE_2_IMAGE, templates, EXAMPLE_2_ROWS)
    assert ok >= 140, (ok, got)


def alphabet_sheet(font):
    """(letters, gray camera frame, layout) of a 10 x 13 sheet with every letter five times, cells about 27 px."""
    letters = np.random.default_rng(7).permutation(list(LETTERS * 5))
    rows = ["".join(letters[r * 13:(r + 1) * 13]) for r in range(10)]
    sheet, corners = render_sheet(rows, cell_px=56, font=font)
    frame, truth, _ = place_in_scene(sheet, corners, rot_deg=15, tilt_deg=20, scale=0.85)
    return rows, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), make_layout(truth.astype(np.float32), 10, 13)


@pytest.mark.parametrize("degrade,least", [
    (lambda g: pp.motion_blur(g, 7, 20), 0.70),
    (lambda g: pp.add_gaussian_noise(cv2.GaussianBlur(g, (0, 0), 1.2), 8, seed=3), 0.92),
])
def test_blurred_sheets_are_read_at_the_full_ink_level(templates, degrade, least):
    """Blur spreads every stroke. The light ink level that rescues webcam hairlines takes that
    spread for ink and fills counters and gaps, so a blurred sheet must be read at the full level."""
    right = []
    for font in ("arialbd.ttf", "verdanab.ttf", "calibrib.ttf", "segoeuib.ttf"):
        rows, gray, layout = alphabet_sheet(font)
        got = letters_of(read_grid(warp_grid(degrade(gray), layout), layout, templates))
        right += [a == b for g, r in zip(got, rows) for a, b in zip(g, r)]
    assert np.mean(right) >= least


def test_lead_is_the_mean_distance_to_the_runner_up_and_0_for_unread_cells():
    clear = CellRead("A", 0.8, (("A", 0.8), ("B", 0.5), ("C", 0.4)))
    doubtful = CellRead("O", 0.9, (("O", 0.9), ("Q", 0.88), ("D", 0.8)))
    assert lead([clear]) == pytest.approx(0.3) and lead([doubtful]) == pytest.approx(0.02)
    assert lead([clear, CellRead("?", 0.0, ())]) == pytest.approx(0.15)


def test_read_grid_is_fast(templates):
    sheet, corners = render_sheet(random_rows(16, 16, seed=1), cell_px=45)
    layout = make_layout(corners, 16, 16)
    warp = warp_grid(sheet, layout)
    read_grid(warp, layout, templates)                       # warm-up
    times = []
    for _ in range(3):
        t = time.perf_counter()
        read_grid(warp, layout, templates)
        times.append(time.perf_counter() - t)
    assert min(times) < 0.060        # one frame at 15 FPS is 66 ms; reading runs only in the READ state
