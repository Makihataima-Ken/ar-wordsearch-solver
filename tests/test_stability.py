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


def test_voter_follows_the_letter_most_reads_agree_on():
    """A faint dot lost in two of five frames: those reads do not even list ذ among their three
    best letters, so summed scores would favor د. The three reads that see the dot win."""
    dal = read("د", .96, ("ز", .60), ("ر", .50))
    thal = read("ذ", .85, ("د", .75), ("ظ", .60))
    voter = LetterVoter(1, 1, needed=5)
    for cell in (dal, dal, thal, thal, thal):
        voter.add([[cell]])
    (cell,), = voter.result()
    assert cell.letter == "ذ" and abs(cell.confidence - .51) < 1e-6      # mean score over the five reads


def test_voter_skips_cells_and_counts_reads_per_cell():
    voter = LetterVoter(1, 2, needed=2)
    voter.add([[read("K", .9), read("A", .8)]])
    voter.add([[read("X", .7), read("A", .9)]], skip=np.array([[True, False]]))
    (k, a), = voter.result()
    assert k.letter == "K" and abs(k.confidence - .9) < 1e-6              # the skipped read is not an absent one
    assert a.letter == "A" and abs(a.confidence - .85) < 1e-6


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


# ---- frame averaging (low light) ---------------------------------------------------------------

def _scene(shift=0):
    img = np.full((240, 320), 200, np.uint8)
    img[60 + shift:180 + shift, 80 + shift:240 + shift] = 40
    return img


def _noisy(img, sigma, seed):
    return np.clip(img + np.random.default_rng(seed).normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def test_averager_lowers_the_noise_of_a_still_scene_and_measures_it():
    from ar_wordsearch.stability import FrameAverager
    averager, scene = FrameAverager(frames=4), _scene()
    first = averager.update(_noisy(scene, 12, 0))
    assert averager.count == 1 and np.array_equal(first, _noisy(scene, 12, 0))   # one frame: unchanged
    for seed in range(1, 8):
        out = averager.update(_noisy(scene, 12, seed))
    assert averager.count == 4
    assert out.dtype == np.uint8 and out.shape == scene.shape
    left = float(np.sqrt(np.mean((out.astype(float) - scene) ** 2)))
    assert 5 < left < 7.5                                                         # 12 / sqrt(4) = 6
    assert 10 < averager.noise < 14
    assert 5 < averager.residual_noise < 7


def test_averager_returns_identical_frames_unchanged():
    from ar_wordsearch.stability import FrameAverager
    averager, scene = FrameAverager(), _scene()
    for _ in range(6):
        assert np.array_equal(averager.update(scene), scene)
    assert averager.noise == 0.0


def test_averager_starts_again_when_the_scene_moves():
    from ar_wordsearch.stability import FrameAverager
    averager = FrameAverager(frames=4)
    for seed in range(5):
        averager.update(_noisy(_scene(), 6, seed))
    assert averager.count == 4
    moved = _noisy(_scene(shift=6), 6, 9)
    assert np.array_equal(averager.update(moved), moved)                          # no ghost of the old position
    assert averager.count == 1
    for i in range(1, 6):                                                         # keeps moving: never averaged
        frame = _noisy(_scene(shift=6 + 3 * i), 6, 10 + i)
        assert np.array_equal(averager.update(frame), frame)
    assert 4 < averager.noise < 8                                                 # motion does not spoil the noise estimate


def test_averager_accepts_a_new_frame_size():
    from ar_wordsearch.stability import FrameAverager
    averager = FrameAverager()
    averager.update(_scene())
    small = _scene()[:120, :160].copy()
    assert np.array_equal(averager.update(small), small) and averager.count == 1
