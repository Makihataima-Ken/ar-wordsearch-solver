import numpy as np

from ar_wordsearch.stability import LetterVoter, SteadyGate, sheet_changed
from ar_wordsearch.types import CellRead
from tests.helpers import perfect_reads, read

CORNERS = np.float32([[100, 100], [500, 100], [500, 400], [100, 400]])


def test_gate_opens_after_five_still_sharp_frames_and_closes_on_blur():
    gate = SteadyGate()
    assert not any(gate.update(CORNERS + 6 * i, 300.0) for i in range(8))       # moving
    still = CORNERS + 6 * 7
    results = [gate.update(still + 0.3 * (i % 2), 300.0) for i in range(5)]
    assert results == [False, False, False, False, True]
    assert gate.update(still, 310.0)
    assert not gate.update(still, 90.0)                                          # motion blur: sharpness collapses
    assert not gate.update(still, 300.0)                                         # must hold still again


def test_gate_never_opens_on_a_blurred_sheet():
    gate = SteadyGate()
    assert not any(gate.update(CORNERS, 15.0) for _ in range(20))               # below the absolute floor


def test_gate_reset_forgets_history():
    gate = SteadyGate()
    for _ in range(6):
        gate.update(CORNERS, 300.0)
    gate.reset()
    assert not gate.update(CORNERS, 300.0)


def test_voter_resolves_flickering_cell_and_reports_ready_after_needed_reads():
    voter = LetterVoter(1, 2, needed=5)
    sequence = [read("O", .82, ("Q", .80), ("G", .6)), read("Q", .83, ("O", .80), ("G", .6)),
                read("Q", .84, ("O", .79), ("G", .6)), read("O", .81, ("Q", .80), ("G", .6)),
                read("Q", .85, ("O", .80), ("G", .6))]
    for i, cell in enumerate(sequence):
        assert not voter.ready
        voter.add([[cell, read("A", .95, ("R", .7), ("H", .6))]])
        assert voter.count == i + 1
    assert voter.ready
    (q, a), = voter.result()
    assert q.letter == "Q" and [c[0] for c in q.candidates] == ["Q", "O", "G"]
    assert 0.80 < q.confidence < 0.86 and q.candidates[0] == ("Q", q.confidence)
    assert a.letter == "A" and abs(a.confidence - .95) < 1e-6


def test_voter_handles_unknown_reads():
    voter = LetterVoter(1, 2, needed=2)
    unknown = CellRead("?", 0.0, ())
    voter.add([[unknown, unknown]])
    voter.add([[read("K", .9), unknown]])
    (k, u), = voter.result()
    assert k.letter == "K" and u == unknown


def test_sheet_changed_logic():
    rows = ["ABCDEFGHIJ"] * 10
    none = np.zeros((10, 10), bool)
    same = perfect_reads(rows)
    assert not sheet_changed(rows, same, none)
    few = [list(r) for r in perfect_reads(rows)]
    for r in range(3):
        few[r][0] = read("Z", .97)                                   # 3 % disagree
    assert not sheet_changed(rows, few, none)
    other = perfect_reads(["QRSTUVWXYZ"] * 10)
    assert sheet_changed(rows, other, none)
    half = [list(r) for r in perfect_reads(rows)]
    occluded = none.copy()
    for r in range(5):
        for c in range(10):
            half[r][c] = read("Z", .97)
            occluded[r, c] = True
    assert sheet_changed(rows, half, none)
    assert not sheet_changed(rows, half, occluded)                   # every disagreeing cell is covered
    unsure = [[read("Z", .6) for _ in row] for row in rows]
    assert not sheet_changed(rows, unsure, none)                     # low-confidence reads are not evidence
