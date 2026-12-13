import cv2
import numpy as np
import pytest

from tools.ttf import Font, font_path

FONTS = ["arial.ttf", "arialbd.ttf", "verdanab.ttf", "tahomabd.ttf", "consolab.ttf",
         "courbd.ttf", "timesbd.ttf", "calibrib.ttf", "segoeuib.ttf"]


def holes(mask):
    """Background components that do not touch the border."""
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    n, _ = cv2.connectedComponents((padded == 0).astype(np.uint8), connectivity=4)
    return n - 2  # minus label 0 (ink) and the outer background


@pytest.mark.parametrize("name", FONTS)
def test_every_capital_renders_with_cap_height(name):
    font = Font(font_path(name))
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        mask, descent = font.render(ch, 40)
        assert mask.dtype == np.uint8 and mask.max() == 255
        assert mask[0].any() and mask[-1].any() and mask[:, 0].any() and mask[:, -1].any()  # tight
        assert 38 <= mask.shape[0] - descent <= 44, (ch, mask.shape, descent)


@pytest.mark.parametrize("name", FONTS)
def test_hole_counts(name):
    font = Font(font_path(name))
    expected = {"B": 2, "O": 1, "D": 1, "A": 1, "P": 1, "C": 0, "I": 0, "L": 0, "T": 0}
    for ch, n in expected.items():
        mask, _ = font.render(ch, 60)
        assert holes((mask > 127).astype(np.uint8) * 255) == n, ch


def test_shapes_are_plausible():
    font = Font(font_path("arialbd.ttf"))
    i, _ = font.render("I", 40)
    w, _ = font.render("W", 40)
    assert i.shape[1] < i.shape[0] / 2 < w.shape[1]
    ell, _ = font.render("L", 40)
    assert ell[-6:, :].mean() > ell[:6, :].mean() * 2  # foot at the bottom, not the top


def test_q_descends_below_baseline():
    font = Font(font_path("arialbd.ttf"))
    assert font.render("Q", 40)[1] > 0
    assert font.render("H", 40)[1] == 0


def test_outline_contours_are_arrays():
    font = Font(font_path("arial.ttf"))
    contours = font.outline("O")
    assert len(contours) == 2
    assert all(c.ndim == 2 and c.shape[1] == 2 and len(c) > 8 for c in contours)


def test_missing_character_raises():
    font = Font(font_path("arial.ttf"))
    with pytest.raises(KeyError):
        font.outline("￿")
