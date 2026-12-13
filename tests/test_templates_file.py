from pathlib import Path

import numpy as np

NPZ = Path(__file__).parent.parent / "ar_wordsearch" / "data" / "templates.npz"


def test_template_file_has_26_letters_for_each_of_9_fonts():
    data = np.load(NPZ)
    letters, fonts, glyphs = data["letters"], data["fonts"], data["glyphs"]
    assert glyphs.shape == (234, 32, 32) and glyphs.dtype == np.uint8
    assert len(set(fonts.tolist())) == 9
    for font in set(fonts.tolist()):
        assert "".join(sorted(letters[fonts == font].tolist())) == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def test_template_glyphs_are_normalized():
    glyphs = np.load(NPZ)["glyphs"]
    for g in glyphs:
        ys, xs = np.nonzero(g > 60)
        assert 27 <= max(ys.max() - ys.min(), xs.max() - xs.min()) + 1 <= 28
        assert g.max() > 200
