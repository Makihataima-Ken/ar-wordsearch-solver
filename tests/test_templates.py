import cv2
import numpy as np

from ar_wordsearch import preprocess as pp
from ar_wordsearch.templates import extract_glyph, load_templates, normalize_glyph
from tests.helpers import cell_image


def test_template_set_has_many_fonts_and_all_letters():
    t = load_templates()
    fonts = set(t.fonts.tolist())
    assert len(fonts) >= 4
    for font in fonts:
        assert "".join(sorted(t.letters[t.fonts == font].tolist())) == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    assert t.matrix.shape == (len(t.letters), 1024) and t.matrix.dtype == np.float32
    assert t.glyphs.shape == (len(t.letters), 32, 32)


def test_template_matrix_rows_are_zero_mean_unit_norm():
    m = load_templates().matrix
    assert np.allclose(np.linalg.norm(m, axis=1), 1, atol=1e-5)
    assert np.allclose(m.mean(axis=1), 0, atol=1e-5)


def test_exclude_fonts_removes_them():
    t = load_templates(exclude_fonts=("arial.ttf", "timesbd.ttf"))
    assert "arial.ttf" not in t.fonts and "timesbd.ttf" not in t.fonts
    assert len(t.letters) == len(load_templates().letters) - 52


def test_extract_glyph_ignores_ink_touching_the_border():
    cell = cell_image("R")
    cell[:, :3] = 20                               # strip of frame ink along the left border
    cell[61:, 20:50] = 20                          # piece of a cell line at the bottom
    mask, (x, y, w, h) = extract_glyph(cell)
    clean_mask, clean_box = extract_glyph(cell_image("R"))
    assert (x, y, w, h) == clean_box and x > 5 and y + h < 60
    assert mask.shape == cell.shape
    assert np.abs(mask.astype(int) - clean_mask.astype(int)).max() <= 8      # gray-level mask: junk shifts the levels slightly
    assert mask[:, :8].max() == 0 and mask[58:, :].max() == 0


def test_extract_glyph_returns_none_for_blank_or_noise_cells():
    assert extract_glyph(np.full((64, 64), 245, np.uint8)) is None
    noisy = pp.add_gaussian_noise(np.full((64, 64), 230, np.uint8), 4, seed=0)
    assert extract_glyph(noisy) is None
    speck = np.full((64, 64), 245, np.uint8)
    speck[30:33, 30:33] = 20                       # 9 px: under 1.5 % of the cell
    assert extract_glyph(speck) is None


def test_extract_glyph_keeps_letter_broken_in_two_parts():
    cell = cell_image("H")
    cell[31:33, :] = 250                           # thin strokes can break under blur: cut the bar
    mask, (x, y, w, h) = extract_glyph(cell)
    _, clean_box = extract_glyph(cell_image("H"))
    assert (x, y, w, h) == clean_box


def test_normalize_glyph_keeps_aspect_and_is_scale_invariant():
    mask, box = extract_glyph(cell_image("I"))
    glyph = normalize_glyph(mask, box)
    assert glyph.shape == (32, 32) and glyph.dtype == np.uint8
    ys, xs = np.nonzero(glyph > 127)
    assert ys.max() - ys.min() > 2.5 * (xs.max() - xs.min())
    small = normalize_glyph(*extract_glyph(cell_image("G", size=64, cap=32)))
    big = normalize_glyph(*extract_glyph(cell_image("G", size=128, cap=64)))
    assert pp.psnr(small, big) > 25
