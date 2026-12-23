"""Stability over time: averaging still frames, when to read, voting on letters, noticing a
replaced sheet."""

from collections import deque

import cv2
import numpy as np

from . import config
from .types import CellRead

UNKNOWN = CellRead("?", 0.0, ())


class FrameAverager:
    """Mean of the last few gray frames while the scene holds still.

    In a dim room the camera raises its gain and every frame carries strong sensor noise.
    Blurring one frame would smear the letters into the grid frame; averaging n frames of a
    still scene lowers the noise by sqrt(n) and leaves the picture as sharp as it is.

    The scene counts as still while a small copy of the new frame agrees with the oldest frame
    of the average. As soon as it does not (the sheet or a hand moved), the average is dropped
    and the new frame is returned unchanged, so nothing ever lags behind a moving sheet."""

    MOTION_WIDTH = 160      # width of the small copy compared for motion
    NOISE_STEP = 8          # every n-th pixel of the full frame is used to measure the noise

    def __init__(self, frames: int = config.AVERAGE_FRAMES):
        self.frames = max(int(frames), 1)
        self.noise = 0.0                # sensor noise of one frame (gray levels, standard deviation)
        self._frames: deque = deque()   # (gray frame, small copy)
        self._sum = None

    @property
    def count(self) -> int:
        """Number of frames in the current average."""
        return len(self._frames)

    @property
    def residual_noise(self) -> float:
        """Noise left in the frame returned by the last update()."""
        return self.noise / max(self.count, 1) ** 0.5

    def reset(self) -> None:
        self._frames.clear()
        self._sum = None

    def update(self, gray: np.ndarray) -> np.ndarray:
        h, w = gray.shape
        width = min(self.MOTION_WIDTH, w)
        small = cv2.resize(gray, (width, max(round(h * width / w), 1)), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._frames and self._frames[0][0].shape != gray.shape:
            self.reset()
        if self._frames:
            self._measure_noise(gray, self._frames[-1][0])
            if self._moved(small, self._frames[0][1], w / width):
                self.reset()
        if self._sum is None:
            self._sum = np.zeros(gray.shape, np.float32)
        elif len(self._frames) == self.frames:
            cv2.subtract(self._sum, self._frames.popleft()[0], self._sum, dtype=cv2.CV_32F)
        cv2.accumulate(gray, self._sum)
        self._frames.append((gray, small))
        if len(self._frames) == 1:
            return gray
        return cv2.convertScaleAbs(self._sum, alpha=1.0 / len(self._frames))

    def _measure_noise(self, gray: np.ndarray, previous: np.ndarray) -> None:
        """Two frames of the same scene differ by noise only. The largest differences are left
        out: those pixels may have changed for another reason (motion)."""
        step = self.NOISE_STEP
        diff = np.abs(gray[::step, ::step].astype(np.float32) - previous[::step, ::step])
        sigma = float(np.mean(diff[diff <= np.percentile(diff, 80)])) * _TRIMMED_MEAN_TO_SIGMA
        self.noise = sigma if self.noise == 0.0 else 0.8 * self.noise + 0.2 * sigma

    def _moved(self, small: np.ndarray, oldest: np.ndarray, shrink: float) -> bool:
        """A pixel of the small copy has moved when it changed by a clear part of the contrast,
        and by more than the noise explains (the small copy averages shrink^2 pixels)."""
        lo, hi = np.percentile(small, (1, 99))
        level = max(config.AVERAGE_MOVE_LEVEL * (hi - lo), 4.0 * 2 ** 0.5 * self.noise / shrink, 1.5)
        return float((np.abs(small - oldest) > level).mean()) > config.AVERAGE_MOVE_AREA


# The mean of the smallest 80 % of |x - y| for x, y ~ N(0, sigma) is 0.789 sigma (the
# difference has deviation sigma * sqrt(2); the factor was checked by simulation).
_TRIMMED_MEAN_TO_SIGMA = 1.0 / 0.789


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
    """Combine several reads of the grid. Per cell, the letter read first most often wins; a tie
    goes to the higher summed score. A cell that flickers between O and Q settles on the letter
    that is ahead over all reads.

    Counting first places, not summing scores: a read keeps only its three best letters, and a
    blurred frame that loses a dot or a thin stroke may not list the true letter at all. Summed
    scores then favor the simpler letter (د over ذ) even when most reads saw the dot.
    The confidence of the winner is its mean score over the reads of that cell."""

    def __init__(self, rows: int, cols: int, needed: int = config.VOTE_READS):
        self.rows, self.cols, self.needed = rows, cols, needed
        self.count = 0
        self._sums = [[{} for _ in range(cols)] for _ in range(rows)]
        self._firsts = [[{} for _ in range(cols)] for _ in range(rows)]
        self._reads = np.zeros((rows, cols), np.int32)

    @property
    def ready(self) -> bool:
        return self.count >= self.needed

    def add(self, reads: list[list[CellRead]], skip: np.ndarray | None = None) -> None:
        """Add one read of the grid. Cells marked in `skip` (covered by a hand) are left out."""
        for r in range(self.rows):
            for c in range(self.cols):
                if skip is not None and skip[r, c]:
                    continue
                cell, sums = reads[r][c], self._sums[r][c]
                for letter, score in cell.candidates:
                    sums[letter] = sums.get(letter, 0.0) + score
                if cell.candidates:
                    firsts = self._firsts[r][c]
                    firsts[cell.letter] = firsts.get(cell.letter, 0) + 1
                self._reads[r, c] += 1
        self.count += 1

    def result(self) -> list[list[CellRead]]:
        out = []
        for r in range(self.rows):
            line = []
            for c in range(self.cols):
                sums, firsts = self._sums[r][c], self._firsts[r][c]
                if not sums:
                    line.append(UNKNOWN)
                    continue
                best = sorted(sums, key=lambda letter: (-firsts.get(letter, 0), -sums[letter]))[:3]
                candidates = tuple((letter, sums[letter] / self._reads[r, c]) for letter in best)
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
