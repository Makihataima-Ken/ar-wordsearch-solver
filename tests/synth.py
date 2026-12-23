"""Synthetic word-search sheets and camera scenes with known ground truth."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from tools.ttf import Font, font_path

EXAMPLE_1_ROWS = ["ELSBKQGBCN", "NGCHCERNBS", "DHDUUSRBSS", "MBHEBRMNEJ", "CAMERAROEN",
                  "PERDTESIJL", "IRVRTFDSSS", "XUILGLDIRW", "EXICSBTVGP", "LFVRRENROC"]
EXAMPLE_2_ROWS = ["MQLEXVGIOCAH", "TOADICWPNOAQ", "UXNSCLYBGRZB", "SLIVFATGXNLS",
                  "YOLSJVMKSECP", "NFWPSEZEORVU", "FFZFRKGVRXQL", "GLEXIPSDIADE",
                  "CDNBSISREISN", "KDLJRJTYORGR", "IEDTZADWZPHE", "KREXMFILTERK"]
EXAMPLE_WORDS = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE", "ROBOT"]
# Expected on both sheets: all found except ROBOT.

# The two example sheets of Examples.zip (example_1.png, example_2.jpg) and their word list.
ESSENTIAL = Path(__file__).parent.parent / "data" / "examples_essential"
EXAMPLE_1_IMAGE = ESSENTIAL / "en_example_1" / "sheet.png"
EXAMPLE_2_IMAGE = ESSENTIAL / "en_example_2_photo" / "photo.jpg"
EXAMPLE_WORDS_FILE = ESSENTIAL / "en_example_1" / "words.txt"

PAPER, INK = 250, 20


@lru_cache(maxsize=None)
def _font(name: str) -> Font:
    return Font(font_path(name))


@lru_cache(maxsize=None)
def _glyph(name: str, ch: str, cap_px: int):
    return _font(name).render(ch, cap_px)


def random_rows(rows: int, cols: int, seed: int = 0) -> list[str]:
    rng = np.random.default_rng(seed)
    return ["".join(chr(65 + v) for v in rng.integers(0, 26, cols)) for _ in range(rows)]


def render_sheet(rows: list[str], cell_px: int = 60, frame_px: int = 8, font: str = "arialbd.ttf",
                 gridlines: bool = False, decorations: bool = True, center: bool = False
                 ) -> tuple[np.ndarray, np.ndarray]:
    """White sheet with a black-framed letter grid. Returns (gray image, inner-frame corners TL,TR,BR,BL).
    `center` puts each glyph's bounding box in the middle of its cell instead of on a baseline."""
    n_rows, n_cols = len(rows), len(rows[0])
    margin = 80
    top = margin + (130 if decorations else 0)
    bottom = margin + (220 if decorations else 0)
    gw, gh = n_cols * cell_px, n_rows * cell_px
    x0, y0 = margin + frame_px, top + frame_px
    sheet = np.full((y0 + gh + frame_px + bottom, x0 + gw + frame_px + margin), PAPER, np.uint8)
    sheet[y0 - frame_px:y0 + gh + frame_px, x0 - frame_px:x0 + gw + frame_px] = INK
    sheet[y0:y0 + gh, x0:x0 + gw] = PAPER
    if gridlines:
        for i in range(1, n_cols):
            sheet[y0:y0 + gh, x0 + i * cell_px - 1:x0 + i * cell_px + 1] = INK
        for i in range(1, n_rows):
            sheet[y0 + i * cell_px - 1:y0 + i * cell_px + 1, x0:x0 + gw] = INK
    cap = int(round(cell_px * 0.5))
    for r, line in enumerate(rows):
        for c, ch in enumerate(line):
            mask, descent = _glyph(font, ch, cap)
            h, w = mask.shape
            baseline = y0 + r * cell_px + (cell_px + cap) // 2
            ty = y0 + r * cell_px + (cell_px - h) // 2 if center else baseline + descent - h
            tx = x0 + c * cell_px + (cell_px - w) // 2
            region = sheet[ty:ty + h, tx:tx + w]
            region[:] = np.minimum(region, PAPER - (mask.astype(np.int32) * (PAPER - INK) // 255)).astype(np.uint8)
    if decorations:
        cv2.putText(sheet, "WORD SEARCH", (x0, top - 40), cv2.FONT_HERSHEY_DUPLEX, 2.0, INK, 4, cv2.LINE_AA)
        ly = y0 + gh + frame_px + 60
        cv2.putText(sheet, "FIND THESE WORDS", (x0, ly), cv2.FONT_HERSHEY_DUPLEX, 0.9, INK, 2, cv2.LINE_AA)
        for i, word in enumerate(EXAMPLE_WORDS):
            pos = (x0 + (i % 3) * max(gw // 3, 150), ly + 45 + (i // 3) * 38)
            cv2.putText(sheet, word, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, INK, 2, cv2.LINE_AA)
    corners = np.array([[x0, y0], [x0 + gw, y0], [x0 + gw, y0 + gh], [x0, y0 + gh]], np.float32)
    return sheet, corners


def fill_grid(rows: int, cols: int, placements: list[tuple[str, tuple[int, int], tuple[int, int]]],
              alphabet: str, seed: int = 0) -> list[str]:
    """Grid of random letters from `alphabet` with words written in: (word, start cell, direction)."""
    rng = np.random.default_rng(seed)
    grid = [[alphabet[v] for v in rng.integers(0, len(alphabet), cols)] for _ in range(rows)]
    for word, (r, c), (dr, dc) in placements:
        for i, ch in enumerate(word):
            grid[r + dr * i][c + dc * i] = ch
    return ["".join(row) for row in grid]


def fill_paths(rows: int, cols: int, paths: list[tuple[str, tuple[tuple[int, int], ...]]],
               alphabet: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", seed: int = 0) -> list[str]:
    """Grid of random letters with words written along given cell paths (free-path puzzles)."""
    rng = np.random.default_rng(seed)
    grid = [[alphabet[v] for v in rng.integers(0, len(alphabet), cols)] for _ in range(rows)]
    for word, cells in paths:
        assert len(word) == len(cells)
        for ch, (r, c) in zip(word, cells):
            grid[r][c] = ch
    return ["".join(row) for row in grid]


# Free-path sheet: words bend at any letter, each cell used once per word. ROBOT is absent.
BENT_PATHS = [
    ("CAMERA", ((0, 0), (0, 1), (1, 1), (2, 1), (2, 2), (3, 3))),
    ("PIXEL", ((0, 9), (1, 8), (1, 7), (2, 7), (3, 8))),
    ("KERNEL", ((9, 0), (8, 0), (8, 1), (7, 2), (6, 2), (6, 1))),
    ("FILTER", ((5, 5), (5, 6), (4, 6), (4, 7), (5, 8), (6, 8))),
    ("VISION", ((9, 9), (9, 8), (8, 7), (9, 6), (9, 5), (8, 5))),
    ("EDGE", ((4, 0), (4, 1), (5, 1), (5, 2))),
    ("MATRIX", ((2, 4), (1, 4), (0, 4), (0, 5), (1, 6), (0, 7))),      # straight start, then bends
]
BENT_WORDS = [w for w, _ in BENT_PATHS] + ["ROBOT"]


def bent_rows(seed: int = 0) -> list[str]:
    return fill_paths(10, 10, BENT_PATHS, seed=seed)


ARABIC_WORDS = ["كتاب", "قلم", "مدرسه", "شمس", "بحر", "نجم", "ثلج", "ظرف", "فيل"]
# Expected on arabic_rows(): all found except the last one. Horizontal words run right to left.
ARABIC_PLACEMENTS = [("كتاب", (0, 9), (0, -1)), ("قلم", (2, 7), (0, -1)), ("مدرسه", (1, 0), (1, 0)),
                     ("شمس", (4, 8), (1, -1)), ("بحر", (9, 6), (0, -1)), ("نجم", (7, 9), (-1, 0)),
                     ("ثلج", (3, 2), (1, 1)), ("ظرف", (8, 3), (0, 1))]


def arabic_rows(seed: int = 0) -> list[str]:
    from ar_wordsearch.arabic import LETTERS
    return fill_grid(10, 10, ARABIC_PLACEMENTS, LETTERS, seed)


def background(size: tuple[int, int] = (1280, 720), seed: int = 0) -> np.ndarray:
    """Brown desk-like texture with horizontal streaks."""
    w, h = size
    rng = np.random.default_rng(seed)
    streaks = cv2.GaussianBlur(rng.normal(0, 14, (h, w)).astype(np.float32), (0, 0), sigmaX=40, sigmaY=1)
    grain = rng.normal(0, 3, (h, w)).astype(np.float32)
    base = np.array([95, 135, 175], np.float32)                 # BGR
    img = base[None, None, :] + (streaks * 6 + grain)[:, :, None]
    return np.clip(img, 0, 255).astype(np.uint8)


def scene_homography(sheet_shape, rot_deg=0.0, tilt_deg=0.0, scale=1.0, size=(1280, 720), offset=(0, 0)) -> np.ndarray:
    """Sheet px -> frame px for a sheet rotated in-plane, tilted about the horizontal axis and viewed by a pinhole camera."""
    sh, sw = sheet_shape[:2]
    w, h = size
    f = 1000.0
    px_per_sheet_px = 0.85 * h / sh * scale
    dist = f / px_per_sheet_px
    a, t = np.deg2rad(rot_deg), np.deg2rad(tilt_deg)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    rot = rx @ rz
    center = np.array([[1, 0, -sw / 2], [0, 1, -sh / 2], [0, 0, 1]], float)
    extrinsic = np.column_stack([rot[:, 0], rot[:, 1], [0, 0, dist]])
    k = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    shift = np.array([[1, 0, offset[0]], [0, 1, offset[1]], [0, 0, 1]], float)
    hom = shift @ k @ extrinsic @ center
    return hom / hom[2, 2]


def place_in_scene(sheet, corners, rot_deg=0.0, tilt_deg=0.0, scale=1.0, size=(1280, 720), seed=0,
                   offset=(0, 0)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render the sheet into a camera frame. Returns (BGR frame, grid corners in the frame, sheet->frame homography)."""
    hom = scene_homography(sheet.shape, rot_deg, tilt_deg, scale, size, offset)
    shrink = np.sqrt(abs(np.linalg.det(hom[:2, :2])))
    src = sheet
    if shrink < 0.9:                                             # avoid aliasing when the sheet gets smaller
        src = cv2.GaussianBlur(sheet, (0, 0), 0.45 / shrink)
    frame = background(size, seed)
    warped = cv2.warpPerspective(src, hom, size, flags=cv2.INTER_LINEAR)
    cover = cv2.warpPerspective(np.full(sheet.shape, 255, np.uint8), hom, size, flags=cv2.INTER_LINEAR)
    alpha = (cover.astype(np.float32) / 255)[:, :, None]
    frame = (frame * (1 - alpha) + warped[:, :, None].astype(np.float32) * alpha).astype(np.uint8)
    frame_corners = cv2.perspectiveTransform(corners.reshape(-1, 1, 2).astype(np.float64), hom).reshape(-1, 2)
    return frame, frame_corners, hom


def low_light(frame: np.ndarray, light: float, noise: float, seed: int = 0) -> np.ndarray:
    """The frame as a camera sees it in a dim room: `light` times the brightness, plus sensor
    noise of standard deviation `noise` gray levels (different for every `seed`)."""
    rng = np.random.default_rng(seed)
    return np.clip(frame.astype(np.float32) * light + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)


def webcam_cell(cell: np.ndarray, cell_px: int, blur: float) -> np.ndarray:
    """A clean cell image as the grid warp returns it from a webcam frame in which the cell is
    `cell_px` px wide: shrunk to that size, softened by the lens (Gaussian `blur` px at that
    size), then enlarged back. Thin strokes and dots come out light and wide."""
    small = cv2.resize(cell, (cell_px, cell_px), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), blur)
    return cv2.resize(small, cell.shape[::-1], interpolation=cv2.INTER_LINEAR)


def webcam_view(sheet, corners, cols: int, cell_px: float, blur: float = 0.8, noise: float = 3.0,
                rot_deg: float = 5.0, seed: int = 1) -> np.ndarray:
    """BGR camera frame of a sheet (with `cols` grid columns) held so that one grid cell is about
    `cell_px` px wide, with lens blur (Gaussian, px) and sensor noise (standard deviation, gray levels)."""
    grid_w = float(np.linalg.norm(corners[1] - corners[0]))
    at_scale_1 = 0.85 * 720 / sheet.shape[0]                    # sheet px -> frame px at scale 1 (scene_homography)
    scale = cell_px * cols / (grid_w * at_scale_1)
    frame, _, _ = place_in_scene(sheet, corners, rot_deg=rot_deg, scale=scale, seed=seed)
    frame = cv2.GaussianBlur(frame, (0, 0), blur)
    noisy = frame + np.random.default_rng(seed).normal(0, noise, frame.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


MORE = Path(__file__).parent.parent / "data" / "examples_more"


def more_example(name: str) -> tuple[list[str], Path]:
    """True grid (rows, top first) and words file of a sheet in data/examples_more/."""
    lines = (MORE / name / "solution" / "answers.txt").read_text(encoding="utf-8").splitlines()[1:]
    return lines[:lines.index("")], MORE / name / "words.txt"
