import cv2
import numpy as np

from ar_wordsearch import preprocess as pp
from ar_wordsearch.templates import extract_glyph, load_templates, normalize_glyph, segment, soft_mask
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


def test_extract_glyph_keeps_small_pieces_cut_off_next_to_the_letter():
    """A webcam sharpens: a light seam runs where the bar of a serif T meets the dark stem, and the
    two halves of the bar fall apart from it, each smaller than the noise limit. They still belong
    to the letter; without them the T reads as I or J."""
    from ar_wordsearch.reader import read_cell
    clean = cell_image("T", font="timesbd.ttf")
    _, clean_box = extract_glyph(clean)
    ink = clean < 128
    stem = np.nonzero(ink[40])[0]                              # columns of the stem, below the bar
    bar = np.nonzero(ink[:, stem[0] - 4])[0]                   # rows of the bar, left of the stem
    cell = clean.copy()
    cell[bar[0]:bar[-1] + 1, stem[0] - 2:stem[0]] = 250
    cell[bar[0]:bar[-1] + 1, stem[-1] + 1:stem[-1] + 3] = 250
    assert extract_glyph(cell)[1] == clean_box
    assert read_cell(cell, load_templates()).letter == "T"


def test_extract_glyph_leaves_out_ink_away_from_the_letter():
    """A piece of a cell line that stays inside the cell is not part of the letter."""
    cell = cell_image("T")
    _, clean_box = extract_glyph(cell)
    cell[4:7, 12:52] = 20
    assert extract_glyph(cell)[1] == clean_box


def test_ink_near_a_letter_in_the_next_cell_stays_out_of_both():
    """Only pieces in the letter's own cell join it: a speck just across the cell line, in an empty
    cell, is neither part of the letter nor a letter of its own."""
    from ar_wordsearch.templates import extract_glyphs
    letter = np.roll(cell_image("H"), 14, axis=1)                    # letter close to the right cell line
    blank = np.full((64, 64), 250, np.uint8)
    blank[30:35, 2:7] = 20                                          # 25 px speck just inside the empty cell
    left, right = extract_glyphs(np.hstack([letter, blank]), 1, 2)
    assert right is None and left[1] == extract_glyph(letter)[1]


def test_normalize_glyph_keeps_aspect_and_is_scale_invariant():
    mask, box = extract_glyph(cell_image("I"))
    glyph = normalize_glyph(mask, box)
    assert glyph.shape == (32, 32) and glyph.dtype == np.uint8
    ys, xs = np.nonzero(glyph > 127)
    assert ys.max() - ys.min() > 2.5 * (xs.max() - xs.min())
    small = normalize_glyph(*extract_glyph(cell_image("G", size=64, cap=32)))
    big = normalize_glyph(*extract_glyph(cell_image("G", size=128, cap=64)))
    assert pp.psnr(small, big) > 25


def test_light_stroke_beside_dark_ones_is_ink():
    """A webcam shows thin strokes and small dots much lighter than thick strokes. Each stroke is
    cut at half its own darkness, so a light stroke is kept whole next to dark ones."""
    image = np.full((64, 128), 250, np.uint8)
    image[16:48, 20:32] = 20                       # dark thick bar in the left cell
    image[16:48, 92:96] = 170                      # light thin bar in the right cell, about a third as dark
    image = cv2.GaussianBlur(image, (0, 0), 1.0)
    binary = segment(image, 1, 2)[2]
    assert binary[20:44, 93:95].all()
    assert binary[20:44, 20:32].all() and not binary[:, 40:88].any()


def test_soft_edge_of_dark_strokes_is_not_ink():
    """The blurred edge of a dark stroke is no stroke of its own: a narrow gap between two dark
    strokes (the mouth of a G, the inside of an e) stays open."""
    image = np.full((64, 64), 250, np.uint8)
    image[12:52, 16:28] = 20
    image[12:52, 31:43] = 20                       # 3 px gap
    image = cv2.GaussianBlur(image, (0, 0), 1.5)
    binary = segment(image, 1, 1)[2]
    assert not binary[20:44, 29].any()


def test_soft_mask_can_weigh_light_strokes_like_dark_ones():
    """With a radius, every pixel is measured against the darkest letter pixel near it: a light
    hairline then counts as much as a dark stem when the glyph is matched."""
    flat = np.full((64, 64), 250, np.uint8)
    flat[10:54, 10:20] = 20                        # dark stem
    flat[10:54, 44:47] = 180                       # light hairline far from it
    letters = np.where(flat < 250, 255, 0).astype(np.uint8)
    plain = soft_mask(flat, 250.0, letters)
    even = soft_mask(flat, 250.0, letters, radius=8)
    assert plain[30, 45] < 0.4 * plain[30, 15]
    assert even[30, 45] >= 0.95 * even[30, 15] > 200


def test_sensor_noise_is_not_ink():
    """Noisy frame (webcam in a dim room, gain up): the noise reaches a sixth of the way from paper
    to ink, above the light levels meant for thin strokes. Given the noise (the live pipeline
    measures it), those levels rise above it."""
    image = np.full((128, 128), 200, np.float32)
    image[30:98, 40:56] = 20                       # a dark bar
    noisy = image + np.random.default_rng(0).normal(0, 14, image.shape)
    binary = segment(np.clip(noisy, 0, 255).astype(np.uint8), 2, 2, noise=14)[2]
    away = np.ones(binary.shape, bool)
    away[24:104, 34:62] = False
    assert (binary[away] > 0).mean() < 0.001
    assert (binary[34:94, 44:52] > 0).mean() > 0.95


def test_wide_light_band_over_letters_is_not_ink():
    """A highlighter band drawn over a word (a solved sheet) is as light as a blurred hairline,
    but wide. Inside it only the letters are ink, as without the band."""
    image = np.full((64, 192), 235, np.float32)
    image[22:42, :] = 175                          # the band, a third of a cell wide
    image[12:52, 28:36] = 20                       # letter strokes crossing it
    image[12:52, 92:100] = 20
    image[12:52, 156:164] = 20
    image = cv2.GaussianBlur(image, (0, 0), 1.0)
    binary = segment(image.astype(np.uint8), 1, 3)[2]
    band = binary[24:40]
    assert not band[:, 44:84].any() and not band[:, 108:148].any()
    assert (binary[14:50, 30:34] > 0).all()
