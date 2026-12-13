import numpy as np

from ar_wordsearch.glyphs import fit_glyph


def test_tall_glyph_fills_height_and_is_centered():
    mask = np.full((80, 20), 255, np.uint8)
    out = fit_glyph(mask)
    assert out.shape == (32, 32) and out.dtype == np.uint8
    ys, xs = np.nonzero(out > 127)
    assert ys.min() == 2 and ys.max() == 29          # 28 px tall, centered
    assert 6 <= xs.max() - xs.min() + 1 <= 8         # aspect 1:4 kept
    assert abs((xs.min() + xs.max()) / 2 - 15.5) <= 0.5


def test_wide_glyph_fills_width():
    out = fit_glyph(np.full((10, 50), 255, np.uint8))
    ys, xs = np.nonzero(out > 127)
    assert xs.min() == 2 and xs.max() == 29
    assert 5 <= ys.max() - ys.min() + 1 <= 7


def test_scale_invariant():
    rng = np.random.default_rng(0)
    small = (rng.random((20, 14)) > 0.5).astype(np.uint8) * 255
    small = np.kron(small, np.ones((4, 4), np.uint8))          # blocky shape 80x56
    big = np.kron(small, np.ones((2, 2), np.uint8))
    a, b = fit_glyph(small).astype(float), fit_glyph(big).astype(float)
    assert np.abs(a - b).mean() < 6
