import cv2
import pytest

from ar_wordsearch.pipeline import solve_still
from ar_wordsearch.reader import letters_of
from ar_wordsearch.search import load_words
from ar_wordsearch.templates import load_templates
from tests.synth import (EXAMPLE_1_IMAGE, EXAMPLE_1_ROWS, EXAMPLE_2_IMAGE, EXAMPLE_2_ROWS, EXAMPLE_WORDS_FILE, background,
                         more_example, render_sheet, webcam_view)


@pytest.mark.parametrize("image,rows", [(EXAMPLE_1_IMAGE, EXAMPLE_1_ROWS), (EXAMPLE_2_IMAGE, EXAMPLE_2_ROWS)])
def test_example_images_are_solved(image, rows):
    words = load_words(EXAMPLE_WORDS_FILE)
    layout, reads, results = solve_still(cv2.imread(str(image)), words, load_templates())
    assert letters_of(reads) == rows
    status = {r.word: r.status for r in results}
    assert status.pop("ROBOT") == "missing"
    assert set(status.values()) == {"found"} and len(status) == 8
    assert (layout.rows, layout.cols) == (len(rows), len(rows[0]))


def test_frame_without_grid_gives_none():
    assert solve_still(background((1280, 720), seed=2), ["CAMERA"], load_templates()) is None


def test_serif_sheet_with_grid_lines_seen_through_a_webcam_is_solved():
    """data/examples_more/en_space (15x15, Times Bold, grid lines) held so that a cell is 32 px
    wide. The hairlines of a serif font come out light; they must not be lost."""
    rows, words_file = more_example("en_space")
    sheet, corners = render_sheet(rows, cell_px=90, frame_px=10, font="timesbd.ttf", gridlines=True)
    frame = webcam_view(sheet, corners, len(rows[0]), cell_px=32)
    words = load_words(words_file)
    layout, reads, results = solve_still(frame, words, load_templates())
    got = letters_of(reads)
    right = sum(a == b for g, r in zip(got, rows) for a, b in zip(g, r))
    assert right >= 0.97 * len(rows) * len(rows[0])
    status = {r.word: r.status for r in results}
    assert status.pop(words[-1]) == "missing"
    assert set(status.values()) == {"found"}
