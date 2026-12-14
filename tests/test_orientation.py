import cv2
import numpy as np
import pytest

from ar_wordsearch.grid_detect import detect_grid
from ar_wordsearch.grid_layout import build_layout
from ar_wordsearch.orientation import choose_orientation
from ar_wordsearch.reader import letters_of
from ar_wordsearch.templates import load_templates
from tests.synth import EXAMPLE_1_ROWS, EXAMPLE_WORDS, place_in_scene, random_rows, render_sheet


@pytest.fixture(scope="module")
def templates():
    return load_templates()


def orient(rows, words, templates, rot, **kw):
    sheet, corners = render_sheet(rows, **kw)
    frame, _, _ = place_in_scene(sheet, corners, rot_deg=rot, tilt_deg=10, scale=0.9)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    layout = build_layout(gray, detect_grid(frame).corners)
    return choose_orientation(gray, layout, templates, words)


@pytest.mark.parametrize("rot", [0, 90, 180, 270, 135])
def test_orientation_recovers_upright_grid(templates, rot):
    layout, reads, results = orient(EXAMPLE_1_ROWS, EXAMPLE_WORDS, templates, rot)
    assert letters_of(reads) == EXAMPLE_1_ROWS
    assert sum(r.status == "found" for r in results) == 8
    assert (layout.rows, layout.cols) == (10, 10)


def test_orientation_of_rotation_symmetric_letters_is_decided_by_words(templates):
    rng = np.random.default_rng(0)
    rows = ["".join("NSZHOXI"[i] for i in rng.integers(0, 7, 10)) for _ in range(10)]
    words = [rows[2][1:7], "".join(rows[r][8] for r in range(3, 8))]     # one across, one down
    flipped = [w[::-1] for w in words]
    assert all(not any(f in row for row in rows) for f in flipped[:1])
    layout, reads, results = orient(rows, words, templates, 180)
    assert letters_of(reads) == rows
    assert all(r.status == "found" for r in results)


def test_orientation_of_non_square_grid(templates):
    rows = random_rows(9, 14, seed=8)
    words = [rows[4][2:9], rows[7][5:11]]
    layout, reads, results = orient(rows, words, templates, 90, cell_px=50)
    assert (layout.rows, layout.cols) == (9, 14)
    assert letters_of(reads) == rows


def test_orientation_without_words_falls_back_to_confidence(templates):
    layout, reads, results = orient(EXAMPLE_1_ROWS, [], templates, 90)
    got = letters_of(reads)
    upside_down = [row[::-1] for row in EXAMPLE_1_ROWS[::-1]]
    assert results == [] and len(got) == 10
    assert got == EXAMPLE_1_ROWS or sum(a == b for g, u in zip(got, upside_down) for a, b in zip(g, u)) > 60
