"""Stability over time: when to read, voting on letters, noticing a replaced sheet."""

import numpy as np

from . import config
from .types import CellRead

UNKNOWN = CellRead("?", 0.0, ())


class SteadyGate:
    """True once the sheet has been still and sharp for several consecutive frames.
    Letters are never read from a moving or motion-blurred frame."""

    def __init__(self, move_px: float = config.STEADY_MOVE_PX, frames: int = config.STEADY_FRAMES,
                 min_sharpness: float = config.SHARP_MIN):
        self.move_px, self.frames, self.min_sharpness = move_px, frames, min_sharpness
        self.reset()

    def reset(self) -> None:
        self._previous = None
        self._count = 0
        self._best = 0.0

    def is_sharp(self, sharpness: float) -> bool:
        """Sharp enough to read: above the floor and near the best sharpness seen for this sheet."""
        return sharpness >= max(self.min_sharpness, config.SHARP_RELATIVE * self._best)

    def update(self, corners: np.ndarray, sharpness: float) -> bool:
        corners = np.asarray(corners, np.float32)
        self._best = max(self._best, sharpness)
        still = (self._previous is not None
                 and float(np.linalg.norm(corners - self._previous, axis=1).mean()) < self.move_px)
        self._previous = corners.copy()
        self._count = self._count + 1 if still and self.is_sharp(sharpness) else 0
        return self._count >= self.frames


class LetterVoter:
    """Combine several reads of the grid: per cell, the candidate scores are summed and the
    letter with the highest sum wins. A cell that flickers between O and Q settles on the
    letter that is ahead over all frames."""

    def __init__(self, rows: int, cols: int, needed: int = config.VOTE_READS):
        self.rows, self.cols, self.needed = rows, cols, needed
        self.count = 0
        self._sums = [[{} for _ in range(cols)] for _ in range(rows)]

    @property
    def ready(self) -> bool:
        return self.count >= self.needed

    def add(self, reads: list[list[CellRead]]) -> None:
        for r in range(self.rows):
            for c in range(self.cols):
                sums = self._sums[r][c]
                for letter, score in reads[r][c].candidates:
                    sums[letter] = sums.get(letter, 0.0) + score
        self.count += 1

    def result(self) -> list[list[CellRead]]:
        out = []
        for row in self._sums:
            line = []
            for sums in row:
                if not sums:
                    line.append(UNKNOWN)
                    continue
                best = sorted(sums.items(), key=lambda kv: -kv[1])[:3]
                candidates = tuple((letter, total / self.count) for letter, total in best)
                line.append(CellRead(candidates[0][0], candidates[0][1], candidates))
            out.append(line)
        return out


def sheet_changed(voted: list[str], fresh: list[list[CellRead]], occluded: np.ndarray,
                  min_conf: float = 0.9, ratio: float = 0.3) -> bool:
    """True when a fresh read disagrees with the known letters in more than `ratio` of the
    cells that are visible and read with confidence: the sheet was swapped for another one."""
    compared = differ = 0
    for r, row in enumerate(fresh):
        for c, cell in enumerate(row):
            if occluded[r, c] or cell.letter == "?" or cell.confidence < min_conf:
                continue
            compared += 1
            differ += cell.letter != voted[r][c]
    if compared < 0.1 * len(fresh) * len(fresh[0]):
        return False
    return differ / compared > ratio
