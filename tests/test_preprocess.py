import math

import numpy as np
import pytest

from ar_wordsearch import preprocess as pp
from tests.synth import EXAMPLE_1_ROWS, render_sheet


@pytest.fixture(scope="module")
def sheet():
    return render_sheet(EXAMPLE_1_ROWS)


def _grid(img, corners):
    x0, y0 = corners[0].astype(int)
    x1, y1 = corners[2].astype(int)
    return img[y0:y1, x0:x1]


def test_psnr_identity_and_known_offset():
    a = np.full((50, 50), 100, np.uint8)
    assert pp.psnr(a, a) == math.inf
    assert pp.psnr(a, a + 10) == pytest.approx(20 * math.log10(255 / 10), abs=1e-6)


def test_downscale_returns_image_and_scale():
    small, scale = pp.downscale(np.zeros((720, 1280, 3), np.uint8), 640)
    assert small.shape == (360, 640, 3) and scale == 2.0
    same, scale = pp.downscale(np.zeros((300, 400), np.uint8), 640)
    assert same.shape == (300, 400) and scale == 1.0


def test_noise_is_seeded_and_has_requested_strength():
    img = np.full((200, 200), 128, np.uint8)
    a, b = pp.add_gaussian_noise(img, 10, seed=1), pp.add_gaussian_noise(img, 10, seed=1)
    assert np.array_equal(a, b)
    assert 9 < a.astype(float).std() < 11
    sp = pp.add_salt_pepper(img, 0.05, seed=1)
    assert 0.04 < np.isin(sp, (0, 255)).mean() < 0.06


def test_median_beats_gaussian_on_salt_and_pepper(sheet):
    img = sheet[0]
    noisy = pp.add_salt_pepper(img, 0.05, seed=0)
    base = pp.psnr(img, noisy)
    med = pp.psnr(img, pp.denoise(noisy, "median"))
    gau = pp.psnr(img, pp.denoise(noisy, "gaussian"))
    assert med > gau > base


def test_denoise_methods_and_unknown_method(sheet):
    img = sheet[0][:200, :200]
    assert np.array_equal(pp.denoise(img, "none"), img)
    assert pp.denoise(img, "bilateral").shape == img.shape
    with pytest.raises(ValueError):
        pp.denoise(img, "wavelet")


def test_binarize_marks_ink_as_255(sheet):
    img, corners = sheet
    for method in ("otsu", "adaptive"):
        binary = pp.binarize(img, method)
        assert set(np.unique(binary)) <= {0, 255}
        g = _grid(binary, corners)
        assert 0.03 < (g == 255).mean() < 0.25      # letters only, paper is 0
    with pytest.raises(ValueError):
        pp.binarize(img, "magic")


def test_adaptive_survives_uneven_light_where_otsu_fails(sheet):
    img, corners = sheet
    faded = (90 + img * 0.6).astype(np.uint8)               # weaker print: ink ~102, paper ~240
    shaded = pp.add_illumination_gradient(faded, 0.75, 0)   # shaded paper gets darker than lit ink
    clean_ink = (_grid(pp.binarize(faded, "adaptive"), corners) == 255).mean()
    adaptive_ink = (_grid(pp.binarize(shaded, "adaptive"), corners) == 255).mean()
    otsu_ink = (_grid(pp.binarize(shaded, "otsu"), corners) == 255).mean()
    assert abs(adaptive_ink - clean_ink) < 0.3 * clean_ink
    assert abs(otsu_ink - clean_ink) > 0.3 * clean_ink


def test_normalize_background_flattens_light_so_otsu_works(sheet):
    img, corners = sheet
    faded = (90 + img * 0.6).astype(np.uint8)
    shaded = pp.add_illumination_gradient(faded, 0.75, 0)
    flat = pp.normalize_background(shaded)
    assert flat.dtype == np.uint8
    clean_ink = (_grid(pp.binarize(faded, "otsu"), corners) == 255).mean()
    flat_ink = (_grid(pp.binarize(flat, "otsu"), corners) == 255).mean()
    assert abs(flat_ink - clean_ink) < 0.3 * clean_ink
    paper = _grid(flat, corners)
    assert np.percentile(paper, 60) - np.percentile(paper, 30) < 12   # paper is uniform again


def test_illumination_gradient_darkens_one_side():
    img = np.full((100, 200), 200, np.uint8)
    out = pp.add_illumination_gradient(img, 0.5, 0)
    assert out[:, -1].mean() == pytest.approx(200, abs=2)
    assert out[:, 0].mean() == pytest.approx(100, abs=2)
    assert np.array_equal(pp.add_illumination_gradient(img, 0.0, 0), img)


def test_motion_blur_halves_sharpness(sheet):
    img = sheet[0]
    assert pp.sharpness(pp.motion_blur(img, 15, 0)) < 0.5 * pp.sharpness(img)
    assert np.array_equal(pp.motion_blur(img, 1, 0), img)


def test_motion_blur_direction(sheet):
    line = np.zeros((41, 41), np.uint8)
    line[20, :] = 255                                        # horizontal line
    along = pp.motion_blur(line, 9, 0)
    across = pp.motion_blur(line, 9, 90)
    assert along[20, 20] > 250 and across[20, 20] < 60


def test_clahe_raises_local_contrast():
    rng = np.random.default_rng(0)
    low = (120 + rng.integers(0, 12, (128, 128))).astype(np.uint8)
    out = pp.clahe(low)
    assert out.shape == low.shape and out.dtype == np.uint8
    assert out.std() > 2 * low.std()


# ---- low light ---------------------------------------------------------------------------------

def test_stretch_contrast_gives_a_dim_image_the_full_range(sheet):
    img = sheet[0]
    dim = (img * 0.08).astype(np.uint8)                      # ink ~2, paper ~20
    lo, hi = pp.contrast_span(dim)
    assert hi - lo < 25
    out = pp.stretch_contrast(dim)
    assert out.dtype == np.uint8 and out.shape == dim.shape
    lo, hi = pp.contrast_span(out)
    assert lo < 10 and hi > 245
    assert np.abs(pp.stretch_contrast(img).astype(int) - img).max() <= 30   # already full range: about the same


def test_stretch_contrast_leaves_a_flat_image_alone():
    flat = pp.add_gaussian_noise(np.full((100, 100), 120, np.uint8), 1, seed=0)
    assert np.array_equal(pp.stretch_contrast(flat), flat)   # no contrast: nothing but noise to amplify


def test_normalized_sharpness_does_not_depend_on_brightness(sheet):
    img, corners = sheet
    grid = _grid(img, corners)
    dim = (grid * 0.1).astype(np.uint8)
    assert pp.sharpness(dim) < 0.02 * pp.sharpness(grid)     # plain measure: a dim frame looks blurred
    bright, dark = pp.sharpness(grid, normalize=True), pp.sharpness(dim, normalize=True)
    assert 0.6 * bright < dark < 1.6 * bright


def test_sharpness_without_the_noise_part_still_sees_blur(sheet):
    img, corners = sheet
    grid = _grid(img, corners)
    blurred = pp.denoise(pp.denoise(grid, "gaussian", 9), "gaussian", 9)
    noisy_blurred = pp.add_gaussian_noise(blurred, 10, seed=0)
    assert pp.sharpness(noisy_blurred) > 10 * pp.sharpness(blurred)          # noise looks like detail
    corrected = pp.sharpness(noisy_blurred, noise_sigma=10)
    assert corrected < 0.1 * pp.sharpness(noisy_blurred)
    assert corrected < 0.1 * pp.sharpness(grid)
    assert pp.sharpness(np.full((50, 50), 90, np.uint8), noise_sigma=5) == 0.0   # never negative
