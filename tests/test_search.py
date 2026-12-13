import time

import pytest

from ar_wordsearch.search import DIRECTIONS, find_exact, find_tolerant, load_words, solve
from ar_wordsearch.types import CellRead
from tests.helpers import perfect_reads, read
from tests.synth import EXAMPLE_1_ROWS, EXAMPLE_2_ROWS, EXAMPLE_WORDS, random_rows


def status(results):
    return {r.word: r.status for r in results}


@pytest.mark.parametrize("rows", [EXAMPLE_1_ROWS, EXAMPLE_2_ROWS])
def test_example_sheets_all_found_except_robot(rows):
    results = solve(perfect_reads(rows), EXAMPLE_WORDS)
    assert [r.word for r in results] == EXAMPLE_WORDS
    st = status(results)
    assert st.pop("ROBOT") == "missing"
    assert set(st.values()) == {"found"}


def test_example_1_positions():
    by_word = {r.word: r for r in solve(perfect_reads(EXAMPLE_1_ROWS), EXAMPLE_WORDS)}
    cam = by_word["CAMERA"].occurrences[0]
    assert cam.start == (4, 0) and cam.direction == (0, 1)
    assert cam.cells == ((4, 0), (4, 1), (4, 2), (4, 3), (4, 4), (4, 5)) and cam.substitutions == ()
    cor = by_word["CORNER"].occurrences[0]
    assert cor.start == (9, 9) and cor.direction == (0, -1)
    vis = by_word["VISION"].occurrences[0]
    assert vis.start == (8, 7) and vis.direction == (-1, 0)
    assert by_word["ROBOT"].occurrences == ()


def test_all_eight_directions():
    assert len(DIRECTIONS) == 8 and len(set(DIRECTIONS)) == 8 and (0, 0) not in DIRECTIONS
    grid = ["A...B",
            ".C.D.",
            "..X..",
            ".E.F.",
            "G...H"]
    grid = [row.replace(".", "Z") for row in grid]
    expected = {"XCA": (-1, -1), "XDB": (-1, 1), "XEG": (1, -1), "XFH": (1, 1)}
    for word, direction in expected.items():
        (occ,) = find_exact(grid, word)
        assert occ.start == (2, 2) and occ.direction == direction
    cross = ["ZZNZZ", "ZZUZZ", "WLXRE", "ZZDZZ", "ZZSZZ"]
    for word, direction in {"XRE": (0, 1), "XLW": (0, -1), "XUN": (-1, 0), "XDS": (1, 0)}.items():
        (occ,) = find_exact(cross, word)
        assert occ.direction == direction


def test_repeated_word_crossing_words_and_palindromes():
    grid = ["CATZZ",
            "AZZZZ",
            "TZZZZ",
            "ZZZZZ",
            "LEVEL"]
    assert len(find_exact(grid, "CAT")) == 2                      # once across, once down
    assert {o.direction for o in find_exact(grid, "CAT")} == {(0, 1), (1, 0)}
    (level,) = find_exact(grid, "LEVEL")                          # read both ways, counted once
    assert level.start == (4, 0) and level.direction == (0, 1)
    results = solve(perfect_reads(grid), ["CAT", "LEVEL", "CZZZL"])
    assert all(r.status == "found" for r in results)
    assert len(results[0].occurrences) == 2
    assert len(find_exact(["ABA"], "ABA")) == 1
    assert len(find_exact(["AAAA"], "AA")) == 3                   # three distinct cell pairs


def test_word_longer_than_grid_and_empty_inputs():
    assert find_exact(["ABC", "DEF", "GHI"], "ABCDEFGHIJ") == []
    res = solve(perfect_reads(["ABC", "DEF", "GHI"]), ["ABCDEFGHIJ"])
    assert res[0].status == "missing" and res[0].occurrences == ()
    assert solve(perfect_reads(["ABC"]), []) == []


def test_load_words_normalizes(tmp_path):
    path = tmp_path / "words.txt"
    path.write_bytes("﻿camera\n\n Pixel \r\nCAMERA\nedge".encode("utf-8"))
    assert load_words(path) == ["CAMERA", "PIXEL", "EDGE"]
    assert load_words(str(path)) == ["CAMERA", "PIXEL", "EDGE"]


def _figure_grid(first, second):
    """A 1x6 strip spelling G?Q-like word 'BGAQLE' where two cells are given explicitly."""
    return [[read("B", .97), first, read("A", .96), second, read("L", .95), read("E", .96)],
            [read("Z", .97)] * 6]


def test_tolerant_search_recovers_two_uncertain_cells():
    reads = _figure_grid(read("O", .85, ("G", .82), ("B", .71)), read("O", .81, ("Q", .80), ("G", .68)))
    (result,) = solve(reads, ["BGAQLE"])
    assert result.status == "uncertain"
    (occ,) = result.occurrences
    assert occ.start == (0, 0) and occ.direction == (0, 1)
    assert occ.substitutions == ((0, 1), (0, 3))
    back = find_tolerant(reads, "ELQAGB")                        # other direction works too
    assert back is not None and back.direction == (0, -1)


def test_tolerant_search_refuses_confident_cells():
    reads = _figure_grid(read("O", .99, ("G", .69), ("B", .60)), read("Q", .95))
    assert solve(reads, ["BGAQLE"])[0].status == "missing"


def test_tolerant_search_needs_the_letter_among_candidates():
    reads = _figure_grid(read("O", .85, ("C", .82), ("B", .71)), read("Q", .95))
    assert solve(reads, ["BGAQLE"])[0].status == "missing"


def test_tolerant_search_limits_substitutions():
    weak = lambda wrong, right: read(wrong, .80, (right, .79))
    three = [[weak("O", "B"), weak("O", "G"), read("A", .96), weak("O", "Q"), read("L", .95), read("E", .96)]]
    assert solve(three, ["BGAQLE"])[0].status == "missing"
    four_letters = [[weak("O", "E"), weak("O", "D"), read("G", .96), read("E", .96)]]
    assert solve(four_letters, ["EDGE"])[0].status == "missing"
    one_sub = [[read("E", .97), weak("O", "D"), read("G", .96), read("E", .96)]]
    assert solve(one_sub, ["EDGE"])[0].status == "uncertain"


def test_exact_match_is_preferred_and_not_marked_uncertain():
    reads = [[read("E", .97), read("D", .80, ("O", .79)), read("G", .96), read("E", .96)]]
    assert solve(reads, ["EDGE"])[0].status == "found"


def test_unknown_cell_never_matches():
    unknown = CellRead("?", 0.0, ())
    reads = [[read("E", .97), unknown, read("G", .96), read("E", .96)]]
    assert solve(reads, ["EDGE"])[0].status == "missing"
    assert find_tolerant(reads, "EDGE") is None
    assert find_exact(["E?GE"], "E?GE") == []


def test_absent_word_is_not_invented_in_a_low_confidence_grid():
    import numpy as np
    rng = np.random.default_rng(0)
    rows = random_rows(16, 16, seed=3)
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    reads = [[read(ch, .7, (letters[rng.integers(26)], .69), (letters[rng.integers(26)], .68)) for ch in row]
             for row in rows]
    words = ["ROBOT", "KERNEL", "VISION", "MATRIX", "FILTER", "CAMERA", "CORNER", "PIXELS", "WARPED", "CANVAS"]
    present = {w for w in words if find_exact(rows, w)}
    results = solve(reads, words)
    assert all(r.status == "missing" for r in results if r.word not in present)


def test_solve_is_fast():
    reads = perfect_reads(random_rows(16, 16, seed=5))
    words = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE", "ROBOT", "WARP"]
    solve(reads, words)
    times = []
    for _ in range(5):
        t = time.perf_counter()
        solve(reads, words)
        times.append(time.perf_counter() - t)
    assert min(times) < 0.005
