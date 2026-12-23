"""The live pipeline on synthetic videos built frame by frame."""

import cv2
import numpy as np
import pytest

from ar_wordsearch import config
from ar_wordsearch import preprocess as pp
from ar_wordsearch.pipeline import Pipeline
from ar_wordsearch.search import find_exact
from ar_wordsearch.state_machine import State
from ar_wordsearch.templates import load_templates
from tests.synth import EXAMPLE_1_ROWS, EXAMPLE_WORDS, place_in_scene, random_rows, render_sheet

SHEET, CORNERS = render_sheet(EXAMPLE_1_ROWS)
SCALE = 0.8


@pytest.fixture(scope="module")
def templates():
    return load_templates()


def make(sheet=SHEET, **kw):
    kw.setdefault("scale", SCALE)
    frame, quad, hom = place_in_scene(sheet, CORNERS, **kw)
    return frame, quad.astype(np.float32), hom


def cell_point(hom, r, c, cell=60):
    """True frame position (y, x) of a grid cell center."""
    sheet_xy = CORNERS[0] + np.float32([(c + 0.5) * cell, (r + 0.5) * cell])
    p = cv2.perspectiveTransform(sheet_xy.reshape(1, 1, 2).astype(np.float64), hom)[0, 0]
    return int(round(p[1])), int(round(p[0]))


def word_cells(rows=EXAMPLE_1_ROWS, words=EXAMPLE_WORDS):
    return {tuple(c) for w in words for o in find_exact(rows, w) for c in o.cells}


def run_until_track(pipeline, frame, limit=40):
    states = []
    for _ in range(limit):
        pipeline.process(frame)
        states.append(pipeline.state)
        if pipeline.state is State.TRACK:
            break
    assert pipeline.state is State.TRACK, states
    return states


def statuses(pipeline):
    return {r.word: r.status for r in pipeline.results}


EXPECTED = {w: ("missing" if w == "ROBOT" else "found") for w in EXAMPLE_WORDS}


def test_static_scene_goes_through_the_states_and_solves(templates):
    frame, quad, hom = make(rot_deg=8, tilt_deg=10)
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    assert pipeline.state is State.SEARCH and set(statuses(pipeline).values()) == {"missing"}
    states, out = [], None
    untouched = frame.copy()
    for _ in range(60):
        out = pipeline.process(frame)
        states.append(pipeline.state)
    assert np.array_equal(frame, untouched)                           # the input frame is not modified
    order = [s for i, s in enumerate(states) if i == 0 or s is not states[i - 1]]
    assert order == [State.LOCK, State.READ, State.TRACK]
    assert statuses(pipeline) == EXPECTED
    assert pipeline.letters == EXAMPLE_1_ROWS
    assert pipeline.stats["frames"] == 60
    assert pipeline.stats["full_detections"] / pipeline.stats["frames"] <= 0.20
    assert pipeline.stats["solves"] == 1
    # the highlights are on the video frame itself, on the word cells and nowhere else in the grid
    assert out.shape == frame.shape
    marked = word_cells()
    for r in range(10):
        for c in range(10):
            y, x = cell_point(hom, r, c)
            assert (not np.array_equal(out[y, x], frame[y, x])) == ((r, c) in marked), (r, c)


def test_moving_scene_keeps_tracking_without_reading_again(templates):
    frame, _, _ = make()
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    run_until_track(pipeline, frame)
    detections_before = pipeline.stats["full_detections"]
    marked = word_cells()
    for i in range(1, 46):
        frame, quad, hom = make(rot_deg=1.0 * i, tilt_deg=0.6 * i, offset=(2.0 * i, -1.0 * i))
        out = pipeline.process(frame)
        assert pipeline.state is State.TRACK, i
        hits = [not np.array_equal(out[cell_point(hom, r, c)], frame[cell_point(hom, r, c)]) for r, c in marked]
        assert np.mean(hits) == 1.0, i                                 # highlights stay on the letters
    assert statuses(pipeline) == EXPECTED and pipeline.stats["solves"] == 1
    assert pipeline.stats["full_detections"] - detections_before <= 3  # only the periodic check


def test_hand_over_the_sheet_cuts_the_highlights(templates):
    frame, quad, hom = make()
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    run_until_track(pipeline, frame)
    covered = frame.copy()                                              # skin-colored object over rows 5-9, cols 0-4
    patch = np.array([quad[3], (quad[3] + quad[2]) / 2, quad.mean(axis=0), (quad[3] + quad[0]) / 2])
    cv2.fillConvexPoly(covered, np.round(patch).astype(np.int32), (140, 170, 215))
    for _ in range(12):
        out = pipeline.process(covered)
        assert pipeline.state is State.TRACK
    marked = word_cells()
    inside = [(r, c) for r, c in marked if r >= 6 and c <= 3]
    outside = [(r, c) for r, c in marked if r <= 3 or c >= 6]
    assert inside and outside
    for r, c in inside:
        assert np.array_equal(out[cell_point(hom, r, c)], covered[cell_point(hom, r, c)]), (r, c)
    for r, c in outside:
        assert not np.array_equal(out[cell_point(hom, r, c)], covered[cell_point(hom, r, c)]), (r, c)
    assert statuses(pipeline) == EXPECTED
    for _ in range(3):                                                  # hand away: highlights return
        out = pipeline.process(frame)
    for r, c in inside:
        assert not np.array_equal(out[cell_point(hom, r, c)], frame[cell_point(hom, r, c)])


def test_sheet_sliding_out_of_view_is_lost_then_searched(templates):
    frame, _, _ = make()
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    run_until_track(pipeline, frame)
    states = []
    for i in range(1, 60):
        frame, quad, hom = make(offset=(min(18 * i, 560), 0))           # ends with a third of the grid outside
        out = pipeline.process(frame)
        states.append(pipeline.state)
    assert (quad[:, 0] > 1280).any()
    assert State.LOST in states and states[-1] is State.SEARCH
    assert states.index(State.LOST) < len(states) - 1 - states[::-1].index(State.SEARCH)
    assert set(statuses(pipeline).values()) == {"missing"}
    bar_top = 720 - 120
    assert np.array_equal(out[:bar_top], frame[:bar_top])               # no overlay on a sheet that is not tracked


def test_swapped_sheet_is_noticed_and_read_again(templates):
    frame, _, _ = make()
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    run_until_track(pipeline, frame)
    rows2 = random_rows(10, 10, seed=7)
    sheet2, _ = render_sheet(rows2)
    frame2, _, _ = make(sheet2)
    states = []
    for _ in range(2 * config.VERIFY_EVERY + 40):
        pipeline.process(frame2)
        states.append(pipeline.state)
    assert State.SEARCH in states[:2 * config.VERIFY_EVERY]
    assert pipeline.state is State.TRACK
    assert pipeline.stats["solves"] == 2
    same = np.mean([a == b for got, want in zip(pipeline.letters, rows2) for a, b in zip(got, want)])
    assert same >= 0.97


def test_no_reading_from_motion_blurred_frames(templates):
    sharp, _, _ = make(rot_deg=5)
    blurred = pp.motion_blur(sharp, 25)
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    for _ in range(3):
        pipeline.process(sharp)
    assert pipeline.state is State.LOCK
    for i in range(20):
        pipeline.process(blurred)
        assert pipeline.state in (State.SEARCH, State.LOCK), i
        assert set(statuses(pipeline).values()) == {"missing"}
    run_until_track(pipeline, sharp)
    assert statuses(pipeline) == EXPECTED


def test_absent_word_is_never_reported(templates):
    base, _, _ = make(rot_deg=-12, tilt_deg=20)
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    reached = 0
    for i in range(100):
        if i % 25 == 24:
            pipeline.reset()                                            # force several independent reads
            assert pipeline.state is State.SEARCH
        pipeline.process(pp.add_gaussian_noise(base, 8, seed=i))
        assert statuses(pipeline)["ROBOT"] == "missing", i
        reached += pipeline.state is State.TRACK
    assert reached >= 40 and pipeline.stats["solves"] >= 3


def test_frame_without_a_sheet_stays_in_search(templates):
    from tests.synth import background
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    frame = background()
    for _ in range(5):
        out = pipeline.process(frame, fps=20.0)
        assert pipeline.state is State.SEARCH
    assert out.shape == frame.shape and not np.array_equal(out, frame)   # status bar is always drawn


def test_debug_mode_draws_extra_information(templates):
    frame, _, _ = make()
    plain, debug = Pipeline(EXAMPLE_WORDS, templates), Pipeline(EXAMPLE_WORDS, templates, debug=True)
    for _ in range(25):
        a, b = plain.process(frame), debug.process(frame)
    assert plain.state is State.TRACK and debug.state is State.TRACK
    assert not np.array_equal(a, b)
    debug.debug = False
    assert np.array_equal(plain.process(frame), debug.process(frame))
    assert {"track", "overlay"} <= set(plain.stats["stage_ms"])


def test_fast_rotation_does_not_drift(templates):
    """Optical flow alone drifts by several px over a large rotation; the pipeline corrects it
    with occasional detections and still runs the detector on at most 20 % of the frames."""
    frame, _, _ = make()
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    run_until_track(pipeline, frame)
    start_frames, start_detections = pipeline.stats["frames"], pipeline.stats["full_detections"]
    errors = []
    for i in range(1, 61):
        frame, quad, _ = make(rot_deg=4.5 * i, tilt_deg=0.5 * i)       # 270 degrees in 60 frames
        pipeline.process(frame)
        assert pipeline.state is State.TRACK, i
        errors.append(float(np.linalg.norm(pipeline.corners - quad, axis=1).mean()))
    assert max(errors) < 4.0 and np.mean(errors) < 2.0
    used = pipeline.stats["full_detections"] - start_detections
    assert used / (pipeline.stats["frames"] - start_frames) <= 0.20
    assert pipeline.stats["solves"] == 1


# ---- final review findings -------------------------------------------------------------------

def run_until_state(pipeline, frame, state, limit=40):
    for _ in range(limit):
        pipeline.process(frame)
        if pipeline.state is state:
            return
    raise AssertionError(f"never reached {state}")


@pytest.mark.parametrize("bad_frames", [1, 2])
def test_bad_frame_during_read_does_not_crash_and_the_sheet_is_solved_afterwards(templates, bad_frames):
    frame, _, _ = make()
    blank = np.full_like(frame, 128)
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    run_until_state(pipeline, frame, State.READ)
    for _ in range(bad_frames):
        pipeline.process(blank)                      # tracking fails while the read is unfinished
    assert pipeline.state is not State.TRACK
    run_until_track(pipeline, frame, limit=60)       # crashed here before the fix
    assert statuses(pipeline) == EXPECTED


def test_hand_on_the_sheet_while_reading_is_corrected_after_it_leaves(templates):
    frame, quad, _ = make()
    covered = frame.copy()
    patch = np.array([quad[3], (quad[3] + quad[2]) / 2, quad.mean(axis=0), (quad[3] + quad[0]) / 2])
    cv2.fillConvexPoly(covered, np.round(patch).astype(np.int32), (140, 170, 215))
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    for _ in range(40):
        pipeline.process(covered)                    # the sheet is read with a quarter of it hidden
    assert statuses(pipeline) != EXPECTED
    for _ in range(120):
        pipeline.process(frame)                      # hand away
    assert pipeline.state is State.TRACK
    assert pipeline.letters == EXAMPLE_1_ROWS
    assert statuses(pipeline) == EXPECTED


def test_reads_while_tracking_correct_a_letter_misread_at_first(templates, monkeypatch):
    """The first reads come from nearly the same frames and may share an error. The periodic
    reads while tracking keep voting, so the letter is corrected and the word found."""
    import ar_wordsearch.pipeline as pipeline_module
    from ar_wordsearch.types import CellRead
    real, calls = pipeline_module.read_grid, []

    def first_reads_misread_m(*args, **kwargs):
        reads = real(*args, **kwargs)
        calls.append(1)
        if len(calls) <= 4:                                  # the M of CAMERA read as a confident N
            reads = [list(row) for row in reads]
            reads[4][2] = CellRead("N", 0.97, (("N", 0.97), ("H", 0.60), ("W", 0.50)))
        return reads

    monkeypatch.setattr(pipeline_module, "read_grid", first_reads_misread_m)
    monkeypatch.setattr(config, "VERIFY_EVERY", 5)
    frame, _, _ = make(rot_deg=5)
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    run_until_track(pipeline, frame)
    assert statuses(pipeline)["CAMERA"] == "missing"
    for _ in range(40):
        pipeline.process(frame)
    assert pipeline.state is State.TRACK
    assert pipeline.letters == EXAMPLE_1_ROWS and statuses(pipeline) == EXPECTED


def test_hand_that_stays_on_a_read_sheet_does_not_cause_reading_again(templates):
    frame, quad, _ = make()
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    run_until_track(pipeline, frame)
    covered = frame.copy()
    patch = np.array([quad[3], (quad[3] + quad[2]) / 2, quad.mean(axis=0), (quad[3] + quad[0]) / 2])
    cv2.fillConvexPoly(covered, np.round(patch).astype(np.int32), (140, 170, 215))
    for _ in range(100):
        pipeline.process(covered)
        assert pipeline.state is State.TRACK
    assert pipeline.stats["solves"] == 1 and statuses(pipeline) == EXPECTED


# ---- low light ---------------------------------------------------------------------------------

@pytest.mark.parametrize("light,noise", [(0.2, 25), (0.1, 10), (0.05, 3)])
def test_dim_noisy_video_is_solved(templates, light, noise):
    """A dim room: little contrast, and a new pattern of sensor noise in every frame."""
    from tests.synth import low_light
    frame, _, _ = make(rot_deg=8, tilt_deg=10)
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    for i in range(60):
        pipeline.process(low_light(frame, light, noise, seed=i))
    assert pipeline.state is State.TRACK
    assert statuses(pipeline) == EXPECTED
    assert pipeline.stats["solves"] == 1
    assert pipeline.stats["full_detections"] / pipeline.stats["frames"] <= 0.20


def test_noise_does_not_make_a_blurred_frame_readable(templates):
    """Sensor noise raises the variance of the Laplacian just as sharp letters do."""
    sharp, _, _ = make(rot_deg=5)
    blurred = pp.motion_blur(sharp, 25)
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    for i in range(3):
        pipeline.process(pp.add_gaussian_noise(sharp, 10, seed=i))
    assert pipeline.state is State.LOCK
    for i in range(20):
        pipeline.process(pp.add_gaussian_noise(blurred, 10, seed=100 + i))
        assert pipeline.state in (State.SEARCH, State.LOCK), i
        assert set(statuses(pipeline).values()) == {"missing"}
    for i in range(40):
        pipeline.process(pp.add_gaussian_noise(sharp, 10, seed=200 + i))
    assert pipeline.state is State.TRACK and statuses(pipeline) == EXPECTED


# ---- switching the word list, the reader and the search mode while running -------------------

def test_new_word_list_forgets_the_sheet_and_solves_with_the_new_words(templates):
    frame, _, _ = make(rot_deg=6, tilt_deg=8)
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    run_until_track(pipeline, frame)
    frames_before = pipeline.stats["frames"]
    pipeline.set_words(["EDGE", "PIXEL", "ZEBRA"])
    assert pipeline.state is State.SEARCH and pipeline.words == ["EDGE", "PIXEL", "ZEBRA"]
    assert statuses(pipeline) == {"EDGE": "missing", "PIXEL": "missing", "ZEBRA": "missing"}
    assert pipeline.stats["frames"] == frames_before          # counters belong to the whole run
    run_until_track(pipeline, frame)
    assert statuses(pipeline) == {"EDGE": "found", "PIXEL": "found", "ZEBRA": "missing"}


def test_new_templates_forget_the_sheet_and_read_with_them(templates):
    from ar_wordsearch.arabic import load_arabic_templates
    frame, _, _ = make(rot_deg=6, tilt_deg=8)
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    run_until_track(pipeline, frame)
    arabic = load_arabic_templates()
    pipeline.set_templates(arabic)
    assert pipeline.state is State.SEARCH and pipeline.templates is arabic and pipeline.letters == []
    pipeline.set_templates(templates)
    run_until_track(pipeline, frame)
    assert statuses(pipeline) == EXPECTED


def test_free_path_mode_can_be_switched_while_running(templates):
    bent = "ELGN"                                             # cells (0,0) (0,1) (1,1) (1,0): turns twice
    assert not find_exact(EXAMPLE_1_ROWS, bent)
    frame, _, _ = make(rot_deg=6, tilt_deg=8)
    pipeline = Pipeline(["CAMERA", bent], templates)
    run_until_track(pipeline, frame)
    assert statuses(pipeline)["CAMERA"] == "found" and statuses(pipeline)[bent] != "found"
    pipeline.set_free_path(True)
    assert pipeline.free_path and pipeline.state is State.SEARCH
    run_until_track(pipeline, frame)
    assert statuses(pipeline) == {"CAMERA": "found", bent: "found"}
    pipeline.set_free_path(False)
    assert not pipeline.free_path
    run_until_track(pipeline, frame)
    assert statuses(pipeline)[bent] != "found"


def test_label_is_shown_in_the_status_bar(templates):
    blank = np.full((480, 640, 3), 200, np.uint8)
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    plain = pipeline.process(blank)
    pipeline.label = "fruit | EN"
    assert not np.array_equal(plain, pipeline.process(blank))
    assert not np.array_equal(plain, pipeline.process_still(blank))


def test_live_frames_after_a_still_image_do_not_crash(templates):
    """A still image is solved without votes; live frames of the same scene may follow."""
    frame, _, _ = make(rot_deg=5)
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    pipeline.process_still(frame)
    assert pipeline.state is State.TRACK
    for _ in range(config.VERIFY_EVERY + 5):
        pipeline.process(frame)
    assert statuses(pipeline) == EXPECTED
