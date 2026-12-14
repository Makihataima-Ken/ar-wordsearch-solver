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


AR_FONTS = ["arialbd.ttf", "tahomabd.ttf", "timesbd.ttf", "segoeuib.ttf", "calibrib.ttf", "courbd.ttf",
            "majallab.ttf", "simpbdo.ttf"]
AR_OUT = OUT.with_name("templates_ar.npz")
AR_CELL = 2 * RENDER_CAP_PX     # the letter is put in a cell and read back, exactly as at run time
DISPLAY_FONT, DISPLAY_CAP, DISPLAY_SIZE, DISPLAY_BASELINE = "arialbd.ttf", 18, 40, 27


def build_arabic() -> dict[str, np.ndarray]:
    """Body-only glyphs of the 28 isolated Arabic letters, with the dots measured beside them.

    Each rendered letter goes through ar_wordsearch.arabic.extract_arabic, the same code that
    splits body and dots in a camera image, so templates and reads are measured alike."""
    from ar_wordsearch.arabic import LETTERS as AR_LETTERS, extract_arabic
    from ar_wordsearch.templates import crop_glyph
    letters, fonts, glyphs, ratios, counts = [], [], [], [], []
    for name in AR_FONTS:
        font = Font(font_path(name))
        for ch in AR_LETTERS:
            mask, _ = font.render(ch, RENDER_CAP_PX)
            h, w = mask.shape
            cell = np.full((AR_CELL, AR_CELL), 250, np.uint8)
            top, left = (AR_CELL - h) // 2, (AR_CELL - w) // 2
            cell[top:top + h, left:left + w] = (250 - mask.astype(np.int32) * 230 // 255).astype(np.uint8)
            body, box, ratio, count = extract_arabic(cell, 1, 1)[0]
            letters.append(ch)
            fonts.append(name)
            glyphs.append(crop_glyph(body, box))
            ratios.append(ratio)
            counts.append(count)
            if ch == "ك":
                # the small mark inside ك sits at mid-height and may be seen on either side
                letters.append(ch)
                fonts.append(name)
                glyphs.append(crop_glyph(body, box))
                ratios.append(ratio[::-1])
                counts.append(count[::-1])
            if sum(count) > 0:
                # the same letter as a whole, for cells where the dots have fused with the body
                letters.append(ch)
                fonts.append(name)
                glyphs.append(fit_glyph(mask))
                ratios.append((0.0, 0.0))
                counts.append((0, 0))
    font = Font(font_path(DISPLAY_FONT))
    display = np.zeros((len(AR_LETTERS), DISPLAY_SIZE, DISPLAY_SIZE), np.uint8)
    for i, ch in enumerate(AR_LETTERS):
        mask, descent = font.render(ch, DISPLAY_CAP)
        h, w = mask.shape
        top, left = DISPLAY_BASELINE + descent - h, (DISPLAY_SIZE - w) // 2
        display[i, top:top + h, left:left + w] = mask
    return {"letters": np.array(letters), "fonts": np.array(fonts), "glyphs": np.stack(glyphs),
            "ratios": np.float32(ratios), "counts": np.int32(counts),
            "display_letters": np.array(list(AR_LETTERS)), "display": display}


if __name__ == "__main__":
    for out, data, fonts in ((OUT, build(), FONTS), (AR_OUT, build_arabic(), AR_FONTS)):
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **data)
        print(f"wrote {out} with {len(data['letters'])} glyphs from {len(fonts)} fonts")
