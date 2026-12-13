"""Dataclasses shared by all pipeline stages."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GridDetection:
    corners: np.ndarray  # (4,2) float32, full-frame px, order TL,TR,BR,BL (clockwise)
    score: float         # periodicity score of the winning candidate


@dataclass(frozen=True)
class GridLayout:
    rows: int
    cols: int
    cell_px: int         # warp resolution per cell
    corners: np.ndarray  # (4,2) frame px, inner edge of the black frame
    H: np.ndarray        # 3x3 frame -> warp
    H_inv: np.ndarray    # 3x3 warp -> frame
    # warp image size is (cols*cell_px, rows*cell_px)


@dataclass(frozen=True)
class Cell:
    row: int
    col: int
    center_warp: tuple[float, float]
    center_frame: tuple[float, float]
    neighbors: tuple[tuple[int, int], ...]  # up to 8, in-bounds only


@dataclass(frozen=True)
class CellRead:
    letter: str                                # 'A'..'Z' or '?'
    confidence: float                          # NCC score of the best candidate, 0..1
    candidates: tuple[tuple[str, float], ...]  # best 3, descending


@dataclass(frozen=True)
class Occurrence:
    start: tuple[int, int]
    direction: tuple[int, int]                 # (drow, dcol), each in -1, 0, 1
    cells: tuple[tuple[int, int], ...]
    substitutions: tuple[tuple[int, int], ...] = ()  # cells read via a non-top candidate


@dataclass(frozen=True)
class WordResult:
    word: str
    status: str                                # "found" | "uncertain" | "missing"
    occurrences: tuple[Occurrence, ...]
