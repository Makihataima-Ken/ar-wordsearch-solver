"""Build ar_wordsearch/data/templates.npz: A-Z in several fonts as normalized 32x32 glyphs.

Run once, offline:  uv run python -m tools.make_templates
Glyphs are rasterized by tools/ttf.py (our own TrueType reader); no font library is used.
"""

from pathlib import Path

import numpy as np

from ar_wordsearch.glyphs import fit_glyph
from tools.ttf import Font, font_path

FONTS = ["arial.ttf", "arialbd.ttf", "verdanab.ttf", "tahomabd.ttf", "consolab.ttf",
         "courbd.ttf", "timesbd.ttf", "calibrib.ttf", "segoeuib.ttf"]
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
RENDER_CAP_PX = 96   # render large, then shrink: cleaner edges than rendering at 28 px
OUT = Path(__file__).parent.parent / "ar_wordsearch" / "data" / "templates.npz"


def build() -> dict[str, np.ndarray]:
    letters, fonts, glyphs = [], [], []
    for name in FONTS:
        font = Font(font_path(name))
        for ch in LETTERS:
            mask, _ = font.render(ch, RENDER_CAP_PX)
            letters.append(ch)
            fonts.append(name)
            glyphs.append(fit_glyph(mask))
    return {"letters": np.array(letters), "fonts": np.array(fonts), "glyphs": np.stack(glyphs)}


if __name__ == "__main__":
    data = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **data)
    print(f"wrote {OUT} with {len(data['letters'])} glyphs from {len(FONTS)} fonts")
