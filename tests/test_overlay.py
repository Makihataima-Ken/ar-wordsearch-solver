import time

import cv2
import numpy as np

from ar_wordsearch import overlay as ov
from ar_wordsearch.grid_detect import detect_grid
from ar_wordsearch.grid_layout import make_layout, scaled_H_inv
from ar_wordsearch.search import solve
from ar_wordsearch.state_machine import State
from ar_wordsearch.types import Occurrence, WordResult
from tests.helpers import perfect_reads
from tests.synth import EXAMPLE_1_ROWS, EXAMPLE_WORDS, place_in_scene, random_rows, render_sheet

P = 32
RESULTS = solve(perfect_reads(EXAMPLE_1_ROWS), EXAMPLE_WORDS)


def center(r, c, p=P):
    return int((r + 0.5) * p), int((c + 0.5) * p)          # (y, x)


def word(results, name):
    return next(r for r in results if r.word == name)


def line(name, cells, status="found"):
    cells = tuple(cells)
    d = (np.sign(cells[-1][0] - cells[0][0]), np.sign(cells[-1][1] - cells[0][1]))
    return WordResult(name, status, (Occurrence(cells[0], (int(d[0]), int(d[1])), cells),))


# ---- T5.1 canvas ------------------------------------------------------------------

def test_palette_has_ten_distinct_colors_and_wraps():
    assert len(set(ov.PALETTE)) == 10
    assert ov.color_for(3) == ov.PALETTE[3] and ov.color_for(13) == ov.PALETTE[3]
    assert ov.MISSING_COLOR not in ov.PALETTE


def test_canvas_marks_word_cells_only():
    canvas = ov.render_canvas(10, 10, RESULTS, P)
    assert canvas.shape == (320, 320, 4) and canvas.dtype == np.uint8
    camera = word(RESULTS, "CAMERA")
    assert [tuple(c) for c in camera.occurrences[0].cells] == [(4, i) for i in range(6)]
    others = {tuple(c) for r in RESULTS if r.word != "CAMERA" for o in r.occurrences for c in o.cells}
    own = [tuple(c) for c in camera.occurrences[0].cells if tuple(c) not in others]
    assert len(own) >= 3
    for cell in camera.occurrences[0].cells:
        assert canvas[center(*cell)][3] > 0
    for cell in own:                                        # cells shared with a crossing word may show either color
        assert tuple(int(v) for v in canvas[center(*cell)][:3]) == ov.color_for(EXAMPLE_WORDS.index("CAMERA"))
    drawn = {tuple(c) for r in RESULTS for o in r.occurrences for c in o.cells}
    for r in range(10):
        for c in range(10):
            if (r, c) not in drawn:
                assert canvas[center(r, c)][3] == 0, (r, c)


def test_line_ends_are_round():
    canvas = ov.render_canvas(10, 10, [line("CAMERA", [(4, i) for i in range(6)])], P)
    assert canvas[4 * P + P // 2, 2, 3] == 0                # beyond the half-width at the start
    assert canvas[4 * P + 8, 7, 3] == 0                     # corner of the end cell's square
    assert canvas[4 * P + P // 2, 8, 3] > 0                 # round cap reaches left of the first center


def test_crossing_words_keep_their_colors():
    results = [line("ACROSS", [(4, i) for i in range(6)]), line("DOWN", [(i, 2) for i in range(2, 7)])]
    canvas = ov.render_canvas(10, 10, results, P)
    assert tuple(int(v) for v in canvas[center(4, 0)][:3]) == ov.color_for(0)
    assert tuple(int(v) for v in canvas[center(4, 5)][:3]) == ov.color_for(0)
    assert tuple(int(v) for v in canvas[center(2, 2)][:3]) == ov.color_for(1)
    assert tuple(int(v) for v in canvas[center(6, 2)][:3]) == ov.color_for(1)
    assert canvas[center(4, 2)][3] > 0


def test_missing_words_draw_nothing_and_repeats_draw_all():
    assert not ov.render_canvas(10, 10, [WordResult("ROBOT", "missing", ())], P)[..., 3].any()
    twice = WordResult("AB", "found", (Occurrence((0, 0), (0, 1), ((0, 0), (0, 1))),
                                       Occurrence((5, 5), (1, 0), ((5, 5), (6, 5)))))
    canvas = ov.render_canvas(10, 10, [twice], P)
    assert canvas[center(0, 1)][3] > 0 and canvas[center(6, 5)][3] > 0


def test_uncertain_word_is_drawn_differently_from_found():
    found = ov.render_canvas(10, 10, [line("CAMERA", [(4, i) for i in range(6)])], P)
    unsure = ov.render_canvas(10, 10, [line("CAMERA", [(4, i) for i in range(6)], "uncertain")], P)
    assert unsure[center(4, 0)][3] > 0 and unsure[center(4, 5)][3] > 0
    assert (unsure[..., 3] > 0).sum() < 0.8 * (found[..., 3] > 0).sum()      # outline / dashed, less ink


def test_canvas_cache_rerenders_only_on_change():
    cache = ov.CanvasCache()
    a = cache.get(10, 10, RESULTS)
    assert cache.get(10, 10, list(RESULTS)) is a
    changed = [WordResult(r.word, "missing", ()) if r.word == "EDGE" else r for r in RESULTS]
    b = cache.get(10, 10, changed)
    assert b is not a and not np.array_equal(a, b)
    assert cache.get(12, 12, changed) is not b


# ---- T5.2 projection ---------------------------------------------------------------

def scene():
    sheet, corners = render_sheet(EXAMPLE_1_ROWS)
    frame, truth, _ = place_in_scene(sheet, corners, rot_deg=40, tilt_deg=30)
    return frame, truth.astype(np.float32), make_layout(truth.astype(np.float32), 10, 10)


def frame_point(layout, r, c):
    p = cv2.perspectiveTransform(np.float32([[[(c + 0.5) * layout.cell_px, (r + 0.5) * layout.cell_px]]]), layout.H_inv)
    return int(round(p[0, 0, 1])), int(round(p[0, 0, 0]))


def test_overlay_lands_on_word_cells_in_the_frame():
    frame, truth, layout = scene()
    out = frame.copy()
    canvas = ov.render_canvas(10, 10, RESULTS, P)
    returned = ov.project_overlay(out, canvas, scaled_H_inv(layout, P))
    assert returned is out
    drawn = {tuple(c) for r in RESULTS for o in r.occurrences for c in o.cells}
    for r in range(10):
        for c in range(10):
            y, x = frame_point(layout, r, c)
            changed = not np.array_equal(out[y, x], frame[y, x])
            assert changed == ((r, c) in drawn), (r, c)
    mask = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(truth).astype(np.int32), 255)
    outside = cv2.dilate(mask, np.ones((5, 5), np.uint8)) == 0
    assert np.array_equal(out[outside], frame[outside])


def test_overlay_is_translucent_so_letters_stay_visible():
    frame, _, layout = scene()
    out = frame.copy()
    ov.project_overlay(out, ov.render_canvas(10, 10, RESULTS, P), scaled_H_inv(layout, P))
    values = [out[frame_point(layout, 4, c)] for c in range(6)]
    assert all(v.max() > 60 for v in values)                 # not a solid dark or opaque patch
    quad_y, quad_x = frame_point(layout, 4, 0)
    patch_before = frame[quad_y - 8:quad_y + 8, quad_x - 8:quad_x + 8].astype(int)
    patch_after = out[quad_y - 8:quad_y + 8, quad_x - 8:quad_x + 8].astype(int)
    assert patch_after.std() > 0.4 * patch_before.std()      # the letter is still there


def test_occluded_cells_are_not_drawn():
    frame, _, layout = scene()
    occluded = np.zeros((10, 10), bool)
    occluded[4, 2] = occluded[4, 3] = True
    canvas = ov.render_canvas(10, 10, RESULTS, P)
    masked = ov.mask_occluded(canvas, occluded, P)
    assert masked is not canvas and canvas[center(4, 2)][3] > 0
    out = frame.copy()
    ov.project_overlay(out, masked, scaled_H_inv(layout, P))
    for c in (2, 3):
        y, x = frame_point(layout, 4, c)
        assert np.array_equal(out[y, x], frame[y, x])
    y, x = frame_point(layout, 4, 0)
    assert not np.array_equal(out[y, x], frame[y, x])
    assert ov.mask_occluded(canvas, np.zeros((10, 10), bool), P) is canvas     # nothing to do, no copy


def test_reprojection_error_of_detected_grid_is_small():
    frame, truth, _ = scene()
    detection = detect_grid(frame)
    square = np.float32([[0, 0], [640, 0], [640, 640], [0, 640]])
    H = cv2.getPerspectiveTransform(square, detection.corners)
    errors = [ov.reprojection_error(H, square, np.roll(truth, k, axis=0)) for k in range(4)]
    assert min(errors) < 2.0
    assert ov.reprojection_error(np.eye(3), square, square + [3, 4]) == 5.0


def test_projection_is_fast():
    rows = random_rows(16, 16, 0)
    sheet, corners = render_sheet(rows, cell_px=45)
    frame, truth, _ = place_in_scene(sheet, corners, rot_deg=20, tilt_deg=20)
    layout = make_layout(truth.astype(np.float32), 16, 16)
    results = [line(f"W{i}", [(i, c) for c in range(2, 12)]) for i in range(10)]
    canvas = ov.render_canvas(16, 16, results, P)
    H = scaled_H_inv(layout, P)
    times = []
    for _ in range(10):
        out = frame.copy()
        t = time.perf_counter()
        ov.project_overlay(out, canvas, H)
        times.append(time.perf_counter() - t)
    assert min(times) < 0.008


def test_projection_survives_quad_partly_outside_the_frame():
    frame, truth, _ = scene()
    layout = make_layout(truth + np.float32([900, 300]), 10, 10)
    out = frame.copy()
    ov.project_overlay(out, ov.render_canvas(10, 10, RESULTS, P), scaled_H_inv(layout, P))
    assert out.shape == frame.shape


# ---- T5.3 status bar ---------------------------------------------------------------

def has_color(img, color, tol=12):
    return bool((np.abs(img.astype(int) - np.array(color)).max(axis=2) <= tol).any())


def test_status_bar_shows_every_word_with_its_state():
    frame = np.full((720, 1280, 3), 128, np.uint8)
    before = frame.copy()
    top = ov.draw_status_bar(frame, RESULTS, State.TRACK, 23.4)
    assert frame.shape == before.shape and 500 < top < 720
    assert np.array_equal(frame[:top], before[:top])
    assert not np.array_equal(frame[top:], before[top:])
    bar = frame[top:]
    for i, result in enumerate(RESULTS):
        assert has_color(bar, ov.color_for(i)) == (result.status == "found"), result.word
    assert has_color(bar, ov.MISSING_COLOR)


def test_status_bar_with_no_results_and_each_state():
    for state in State:
        frame = np.full((720, 1280, 3), 128, np.uint8)
        top = ov.draw_status_bar(frame, [WordResult(w, "missing", ()) for w in EXAMPLE_WORDS], state, 0.0)
        assert not np.array_equal(frame[top:], np.full_like(frame[top:], 128))


def test_status_bar_wraps_long_word_lists_inside_the_frame():
    words = [f"LONGWORD{i:02d}XYZ" for i in range(10)]
    results = [line(w, [(i, c) for c in range(6)], "uncertain" if i % 3 == 0 else "found") for i, w in enumerate(words)]
    wide = np.full((720, 1280, 3), 128, np.uint8)
    narrow = np.full((480, 640, 3), 128, np.uint8)
    top_wide = ov.draw_status_bar(wide, results, State.TRACK, 30.0)
    top_narrow = ov.draw_status_bar(narrow, results, State.TRACK, 30.0)
    assert 480 - top_narrow > 720 - top_wide                 # more rows needed when narrow
    assert top_narrow > 240
    for i in range(10):
        assert has_color(narrow[top_narrow:], ov.color_for(i))


def test_status_bar_label_is_written_before_the_state():
    plain = np.full((720, 1280, 3), 128, np.uint8)
    labelled = plain.copy()
    top_plain = ov.draw_status_bar(plain, RESULTS, State.TRACK, 30.0)
    top_labelled = ov.draw_status_bar(labelled, RESULTS, State.TRACK, 30.0, label="en_space | EN")
    assert top_plain == top_labelled
    right = slice(1280 - 420, 1280 - 200)                      # just left of "TRACK  30.0 FPS"
    assert not np.array_equal(plain[top_plain:, right], labelled[top_labelled:, right])


def test_notice_is_drawn_near_the_top_and_leaves_the_rest_alone():
    frame = np.full((480, 640, 3), 128, np.uint8)
    ov.draw_notice(frame, "words: en_space (12) | EN")
    assert not np.array_equal(frame[:80], np.full_like(frame[:80], 128))
    assert np.array_equal(frame[120:], np.full_like(frame[120:], 128))
    assert (frame[:80] == 255).any()                           # white text on a dark box


def test_long_notice_is_made_smaller_to_fit_the_frame():
    frame = np.full((480, 640, 3), 128, np.uint8)
    text = "warning: cannot read words file C:/Users/someone/Documents/word search/lists/animals/words.txt: No such file"
    assert cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0][0] > 640       # too wide at the normal size
    ov.draw_notice(frame, text)
    xs = np.nonzero((frame == 255).all(axis=2).any(axis=0))[0]
    assert xs.size and xs.min() > 4 and xs.max() < 640 - 4
