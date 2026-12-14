import time

import cv2
import numpy as np
import pytest

from ar_wordsearch.overlay import CANVAS_CELL, color_for, render_canvas_paths
from ar_wordsearch.path_search import Trie, find_paths, solve_paths
from ar_wordsearch.pipeline import Pipeline, solve_still
from ar_wordsearch.templates import load_templates
from tests.helpers import perfect_reads
from tests.synth import BENT_PATHS, BENT_WORDS, bent_rows, fill_paths, place_in_scene, random_rows, render_sheet


def test_trie_walks_letter_by_letter():
    trie = Trie()
    for word in ("CAT", "CAR", "CARD"):
        trie.insert(word)
    node = trie.root
    for ch in "CAR":
        assert ch in trie.children(node)
        node = trie.children(node)[ch]
    assert trie.is_word(node) and set(trie.children(node)) == {"D"}
    assert not trie.is_word(trie.children(trie.root)["C"])
    assert "X" not in trie.children(trie.root)


def test_bent_word_is_found_with_its_exact_cell_order():
    path = ((0, 0), (0, 1), (1, 1), (2, 1), (2, 2), (3, 3))
    grid = fill_paths(5, 5, [("CAMERA", path)], alphabet="XYZ")
    assert find_paths(grid, ["CAMERA"]) == {"CAMERA": [path]}


def test_a_cell_is_not_used_twice():
    grid = ["ABX", "XXX", "XXX"]
    assert find_paths(grid, ["ABA", "AB"]) == {"ABA": [], "AB": [((0, 0), (0, 1))]}


def test_word_with_two_layouts_returns_both():
    grid = ["CAT", "XAX", "XTX"]                       # C-A(0,1)-T(0,2), C-A(1,1)-T(0,2), C-A-T(2,1) ...
    paths = find_paths(grid, ["CAT"])["CAT"]
    assert ((0, 0), (0, 1), (0, 2)) in paths and ((0, 0), (1, 1), (2, 1)) in paths
    assert len(paths) == len(set(paths)) == 3          # also C(0,0) A(1,1) T(0,2)
    assert all(len(set(p)) == 3 for p in paths)


def test_straight_words_are_still_found_and_absent_words_are_empty():
    grid = ["CAMERA", "XXXXXX", "TXXXXX", "OXXXXX", "BXXXXX", "OXXXXX"]
    found = find_paths(grid, ["CAMERA", "ROBOT", "PIXEL"])
    assert found["CAMERA"] == [tuple((0, c) for c in range(6))]
    assert found["ROBOT"] == [] and found["PIXEL"] == []


def test_paths_per_word_are_capped():
    grid = ["AAAA"] * 4
    assert len(find_paths(grid, ["AAAA"], max_paths_per_word=7)["AAAA"]) == 7
    assert find_paths([], ["A"]) == {"A": []}


def test_16x16_grid_with_10_words_is_searched_within_one_frame_time():
    grid = random_rows(16, 16, seed=3)
    words = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE", "ROBOT", "GRADIENT"]
    find_paths(grid, words)
    times = []
    for _ in range(5):
        t = time.perf_counter()
        find_paths(grid, words)
        times.append(time.perf_counter() - t)
    assert min(times) < 0.066


def test_solve_paths_gives_every_path_as_an_occurrence():
    rows = bent_rows()
    results = {r.word: r for r in solve_paths(perfect_reads(rows), BENT_WORDS)}
    for word, path in BENT_PATHS:
        assert results[word].status == "found"
        assert path in [o.cells for o in results[word].occurrences]
    assert results["ROBOT"].status == "missing" and results["ROBOT"].occurrences == ()


# ---- drawing ---------------------------------------------------------------------------------

def cell_alpha(canvas, cell, cell_px=CANVAS_CELL):
    r, c = cell
    return canvas[r * cell_px:(r + 1) * cell_px, c * cell_px:(c + 1) * cell_px, 3]


def test_path_canvas_covers_every_cell_center_and_marks_start_and_end():
    path = ((1, 1), (1, 2), (1, 3), (2, 4), (3, 4), (4, 4))
    canvas = render_canvas_paths(6, 6, [None, path])
    assert canvas.shape == (6 * CANVAS_CELL, 6 * CANVAS_CELL, 4)
    half = CANVAS_CELL // 2
    for r, c in path:
        assert canvas[r * CANVAS_CELL + half, c * CANVAS_CELL + half, 3] > 0
    assert cell_alpha(canvas, (0, 0)).max() == 0 and cell_alpha(canvas, (5, 0)).max() == 0
    ink = {cell: int((cell_alpha(canvas, cell) > 0).sum()) for cell in path}
    middle = ink[(1, 2)]
    assert ink[(1, 1)] > 1.2 * middle                    # start: a disc wider than the line
    width = {cell: int((cell_alpha(canvas, cell) > 0).sum(axis=1).max()) for cell in ((3, 4), (4, 4))}
    assert width[(4, 4)] > 1.6 * width[(3, 4)]           # end: an arrowhead wider than the line
    # the digit 1 is dark and sits in the start cell only
    dark = (canvas[..., :3].max(axis=2) < 70) & (canvas[..., 3] == 255)
    ys, xs = np.nonzero(dark)
    assert len(ys) > 5 and set(zip((ys // CANVAS_CELL).tolist(), (xs // CANVAS_CELL).tolist())) == {(1, 1)}
    # the line has the color of word 1
    assert tuple(int(v) for v in canvas[1 * CANVAS_CELL + half, 2 * CANVAS_CELL + half, :3]) == color_for(1)


def test_arrowhead_points_along_the_last_step():
    right = render_canvas_paths(3, 4, [((1, 0), (1, 1), (1, 2))])
    tip = cell_alpha(right, (1, 2))
    cols = np.nonzero(tip.max(axis=0))[0]
    heights = [(tip[:, c] > 0).sum() for c in (cols[0], cols[-1])]
    assert heights[0] > heights[1]                       # wide at the back, a point at the front


# ---- pipeline ------------------------------------------------------------------------------

def test_still_solver_finds_bent_words_in_free_path_mode():
    rows = bent_rows()
    sheet, corners = render_sheet(rows)
    frame, _, _ = place_in_scene(sheet, corners, rot_deg=7, tilt_deg=15, scale=0.9, seed=2)
    layout, reads, results = solve_still(frame, BENT_WORDS, load_templates(), solver=solve_paths)
    by_word = {r.word: r for r in results}
    for word, path in BENT_PATHS:
        assert path in [o.cells for o in by_word[word].occurrences]
    assert by_word["ROBOT"].status == "missing"


def two_path_frame():
    """EDGE can be traced in two ways: the E-D-G stem ends in a fork with two E."""
    rows = fill_paths(8, 8, [("EDGE", ((2, 2), (2, 3), (2, 4), (1, 5))), ("E", ((3, 5),))], alphabet="XZWQ")
    sheet, corners = render_sheet(rows)
    frame, _, hom = place_in_scene(sheet, corners, scale=0.9, seed=1)
    return frame, hom


def frame_point(hom, r, c, cell=60, x0=88, y0=218):
    p = cv2.perspectiveTransform(np.float64([[[x0 + (c + 0.5) * cell, y0 + (r + 0.5) * cell]]]), hom)[0, 0]
    return int(round(p[1])), int(round(p[0]))


def test_key_n_switches_to_the_next_path_and_wraps_around():
    frame, hom = two_path_frame()
    pipeline = Pipeline(["EDGE"], load_templates(), free_path=True)
    first = pipeline.process_still(frame)
    assert pipeline.alternatives == {"EDGE": 2}
    ends = [frame_point(hom, 1, 5), frame_point(hom, 3, 5)]
    plain = [frame[p].astype(int) for p in ends]

    def drawn(image):
        return [bool(np.abs(image[p].astype(int) - before).max() > 25) for p, before in zip(ends, plain)]

    assert sorted(drawn(first)) == [False, True]             # one of the two endings is highlighted
    pipeline.next_alternative()
    second = pipeline.process_still(frame)
    assert drawn(second) == [not d for d in drawn(first)]     # now the other one
    pipeline.next_alternative()
    assert drawn(pipeline.process_still(frame)) == drawn(first)  # wrapped around


def test_live_pipeline_in_free_path_mode_draws_the_bent_words():
    rows = bent_rows()
    sheet, corners = render_sheet(rows)
    frame, _, _ = place_in_scene(sheet, corners, scale=0.8, rot_deg=5, tilt_deg=8)
    pipeline = Pipeline(BENT_WORDS, load_templates(), free_path=True)
    out = None
    for _ in range(30):
        out = pipeline.process(frame)
    assert pipeline.state.name == "TRACK"
    assert {r.word: r.status for r in pipeline.results} == {w: ("missing" if w == "ROBOT" else "found")
                                                            for w in BENT_WORDS}
    assert np.abs(out.astype(int) - frame).max() > 40
    for word, path in BENT_PATHS:
        assert path in [o.cells for r in pipeline.results if r.word == word for o in r.occurrences]


def test_search_stops_once_every_word_has_its_paths_even_on_a_grid_of_one_letter():
    grid = ["A" * 16] * 16                               # 256 starts, 8 choices per step: no end without a stop
    t = time.perf_counter()
    paths = find_paths(grid, ["AAAAAAAA"], max_paths_per_word=50)["AAAAAAAA"]
    assert time.perf_counter() - t < 0.2
    assert len(paths) == 50


def test_search_gives_up_after_its_step_budget():
    # a palindrome-like word over few cells: many orders of the same cells, few distinct answers
    grid = ["AAA", "AAA", "AAA"]
    t = time.perf_counter()
    paths = find_paths(grid, ["A" * 9], max_paths_per_word=50, max_steps=20000)["A" * 9]
    assert time.perf_counter() - t < 0.5
    assert len(paths) == 1                               # all nine cells: one set of cells


def test_unreadable_cells_are_never_part_of_a_path():
    assert find_paths(["WHO?"], ["WHO?", "WHO"]) == {"WHO?": [], "WHO": [((0, 0), (0, 1), (0, 2))]}
