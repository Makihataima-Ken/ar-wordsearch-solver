import cv2
import numpy as np
import pytest

from ar_wordsearch.scratch.ncc import ncc
from ar_wordsearch.templates import load_templates
from tests.scratch_data import cells


def test_ncc_matches_opencv_on_20_cell_template_pairs():
    glyphs = load_templates().glyphs
    for i, cell in enumerate(cells(20)):
        image = 255.0 - cell.astype(np.float32)            # ink bright, like the templates
        template = glyphs[(i * 13) % len(glyphs)].astype(np.float32)
        ours = ncc(image, template)
        theirs = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
        assert ours.shape == theirs.shape == (33, 33)
        assert np.abs(ours - theirs).max() < 1e-3
        assert np.unravel_index(ours.argmax(), ours.shape) == np.unravel_index(theirs.argmax(), theirs.shape)


def test_ncc_is_one_where_the_template_was_cut_out():
    image = np.random.default_rng(0).uniform(0, 255, (60, 80))
    response = ncc(image, image[12:32, 30:55])
    assert np.unravel_index(response.argmax(), response.shape) == (12, 30)
    assert response.max() == pytest.approx(1.0, abs=1e-6)


def test_ncc_ignores_brightness_and_contrast_change():
    rng = np.random.default_rng(1)
    image = rng.uniform(0, 255, (50, 50))
    template = image[10:30, 15:35]
    assert np.abs(ncc(image * 0.4 + 60, template) - ncc(image, template)).max() < 1e-6


def test_ncc_is_zero_on_flat_windows_and_rejects_a_larger_template():
    image = np.zeros((40, 40))
    image[20:, 20:] = np.random.default_rng(2).uniform(0, 255, (20, 20))
    response = ncc(image, np.random.default_rng(3).uniform(0, 255, (8, 8)))
    assert response[0, 0] == 0.0 and np.isfinite(response).all()
    with pytest.raises(ValueError):
        ncc(np.zeros((5, 5)), np.zeros((6, 6)))
