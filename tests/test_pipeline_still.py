from pathlib import Path

import cv2
import pytest

from ar_wordsearch.pipeline import solve_still
from ar_wordsearch.reader import letters_of
from ar_wordsearch.search import load_words
from ar_wordsearch.templates import load_templates
from tests.synth import EXAMPLE_1_IMAGE, EXAMPLE_1_ROWS, EXAMPLE_2_IMAGE, EXAMPLE_2_ROWS, EXAMPLE_WORDS_FILE, background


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
