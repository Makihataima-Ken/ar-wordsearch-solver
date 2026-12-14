"""Which grid cells are covered by a hand or a pen."""

import cv2
import numpy as np

from . import config


class OcclusionMask:
    """Compare every cell of the current top-down view with the same cell at reading time.

    The measure is the normalized cross-correlation of the two cell images. It ignores
    brightness and contrast changes (a shadow, a lamp), but a cell covered by a hand no
    longer shows its letter and correlates poorly. A cell counts as covered after `frames`
    consecutive low correlations and as free again at once."""

    def __init__(self, rows: int, cols: int, min_corr: float = config.OCCLUSION_MIN_CORR, frames: int = 2):
        self.rows, self.cols, self.min_corr, self.frames = rows, cols, min_corr, frames
        self._reference = None
        self._count = np.zeros((rows, cols), np.int32)
        self._mask = np.zeros((rows, cols), bool)

    def _cell_vectors(self, warp_small: np.ndarray) -> np.ndarray:
        """(rows, cols, pixels) zero-mean, unit-length vector of every cell."""
        gray = warp_small if warp_small.ndim == 2 else cv2.cvtColor(warp_small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
        p = gray.shape[0] // self.rows
        v = gray.reshape(self.rows, p, self.cols, p).transpose(0, 2, 1, 3).reshape(self.rows, self.cols, p * p)
        v = v - v.mean(axis=2, keepdims=True)
        return v / np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-3)

    def set_reference(self, warp_small: np.ndarray) -> None:
        """Remember the unobstructed view (taken when the letters were read)."""
        self._reference = self._cell_vectors(warp_small)
        self._count[:] = 0
        self._mask[:] = False

    def update(self, warp_small: np.ndarray) -> np.ndarray:
        """Boolean (rows, cols): True where the cell is covered."""
        if self._reference is None:
            return self._mask.copy()
        corr = (self._cell_vectors(warp_small) * self._reference).sum(axis=2)
        low = corr < self.min_corr
        self._count = np.where(low, self._count + 1, 0)
        self._mask = self._count >= self.frames
        return self._mask.copy()

    @property
    def mask(self) -> np.ndarray:
        """Cells currently counted as covered (rows x cols, bool)."""
        return self._mask.copy()

    @property
    def fraction(self) -> float:
        return float(self._mask.mean())
