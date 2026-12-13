import cv2
import numpy as np

from ar_wordsearch import preprocess as pp
from ar_wordsearch.grid_layout import make_layout, warp_grid
from ar_wordsearch.occlusion import OcclusionMask
from ar_wordsearch.reader import letters_of, read_grid
from ar_wordsearch.templates import load_templates
from tests.synth import EXAMPLE_1_ROWS, place_in_scene, random_rows, render_sheet


def small_warp(rows=EXAMPLE_1_ROWS, shift=(0.0, 0.0)):
    sheet, corners = render_sheet(rows)
    layout = make_layout(corners + np.float32(shift), len(rows), len(rows[0]))
    return warp_grid(sheet, layout, cell_px=16)


def test_identical_view_has_no_occlusion():
    mask = OcclusionMask(10, 10)
    warp = small_warp()
    mask.set_reference(warp)
    for _ in range(3):
        out = mask.update(warp)
    assert out.shape == (10, 10) and out.dtype == bool and not out.any()
    assert mask.fraction == 0.0


def test_small_misalignment_and_noise_are_not_occlusion():
    mask = OcclusionMask(10, 10)
    mask.set_reference(small_warp())
    for i in range(3):
        view = pp.add_gaussian_noise(small_warp(shift=(1.5, -1.0)), 6, seed=i)   # ~0.4 px at 16 px/cell
        out = mask.update(view)
    assert out.mean() < 0.05


def test_hand_like_blob_is_flagged_after_two_frames():
    mask = OcclusionMask(10, 10)
    warp = small_warp()
    mask.set_reference(warp)
    covered = warp.copy()
    rng = np.random.default_rng(0)
    covered[80:160, 0:80] = np.clip(165 + rng.normal(0, 6, (80, 80)), 0, 255)    # rows 5-9, cols 0-4: 25 %
    first = mask.update(covered)
    assert not first.any()                                                       # one frame is not enough
    out = mask.update(covered)
    assert out[5:10, 0:5].all()
    outside = out.copy()
    outside[4:10, 0:6] = False                                                   # allow a 1-cell border
    assert not outside.any()
    assert 0.25 <= mask.fraction <= 0.36
    clear = mask.update(warp)
    assert not clear.any()                                                       # uncovering is immediate


def test_brightness_change_and_soft_shadow_are_not_occlusion():
    mask = OcclusionMask(10, 10)
    warp = small_warp()
    mask.set_reference(warp)
    darker = np.clip(warp.astype(int) - 40, 0, 255).astype(np.uint8)
    shadow = pp.add_illumination_gradient(warp, 0.5, 35)
    for view in (darker, shadow):
        for _ in range(3):
            out = mask.update(view)
        assert out.mean() < 0.05


def test_reader_survives_uneven_lighting():
    templates = load_templates()
    total = correct = 0
    for seed in range(3):
        rows = random_rows(10, 10, seed)
        sheet, corners = render_sheet(rows, font=["arialbd.ttf", "verdanab.ttf", "segoeuib.ttf"][seed])
        frame, truth, _ = place_in_scene(sheet, corners, rot_deg=10 * seed, tilt_deg=15, seed=seed)
        gray = pp.add_illumination_gradient(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 0.6, 40 * seed)
        layout = make_layout(truth.astype(np.float32), 10, 10)
        got = letters_of(read_grid(warp_grid(gray, layout), layout, templates))
        total += 100
        correct += sum(a == b for g, r in zip(got, rows) for a, b in zip(g, r))
    assert correct / total >= 0.98
