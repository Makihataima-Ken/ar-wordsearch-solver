"""Shared helpers for the experiment scripts."""

import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"

from tests.synth import place_in_scene, random_rows, render_sheet  # noqa: E402

FONTS = ["arialbd.ttf", "verdanab.ttf", "consolab.ttf", "timesbd.ttf", "calibrib.ttf"]


def make_scenes(n: int = 5):
    """n synthetic 1280x720 scenes with varied grid size, font, rotation and tilt.
    Yields (frame_bgr, truth_rows, grid_corners_in_frame)."""
    for i in range(n):
        size = 8 + 2 * i
        rows = random_rows(size, size, seed=i)
        sheet, corners = render_sheet(rows, font=FONTS[i % len(FONTS)])
        frame, frame_corners, _ = place_in_scene(sheet, corners, rot_deg=-20 + 12 * i,
                                                 tilt_deg=8 * i, scale=1.0, seed=i)
        yield frame, rows, frame_corners


def snapshot_truth(image_path: Path, default_words=None) -> tuple[list[str], list[str]] | None:
    """(true rows, words) from the .json next to a snapshot, None when there is no such file.
    "words" there is the path of a words file (from the project folder) or a list of words."""
    truth_path = image_path.with_suffix(".json")
    if not truth_path.exists():
        print("skip (no ground truth):", image_path.name)
        return None
    from ar_wordsearch.arabic import normalize_word
    from ar_wordsearch.search import load_words
    spec = json.loads(truth_path.read_text(encoding="utf-8"))
    words = spec.get("words", default_words)
    if isinstance(words, list):
        words = [normalize_word(w.upper()) for w in words]
    else:
        words = load_words(ROOT / words)
    return [row.upper() for row in spec["rows"]], words


def snapshot_info(image_path: Path) -> dict:
    """How a snapshot was taken, from its .json: "free_path" (words may bend) and "condition"
    ("normal" unless the file says otherwise, e.g. "dim")."""
    spec = json.loads(image_path.with_suffix(".json").read_text(encoding="utf-8"))
    return {"free_path": bool(spec.get("free_path", False)), "condition": spec.get("condition", "normal")}


def median_ms(fn, repeats: int = 20) -> float:
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def quad_mask(shape, corners) -> np.ndarray:
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(corners).astype(np.int32), 255)
    return mask


def letter_accuracy(frame_bgr, truth_rows) -> float | None:
    """Fraction of grid letters read correctly by the still-image solver.
    None while the reader (task T3) does not exist yet; 0.0 when no grid is found."""
    try:
        from ar_wordsearch.pipeline import solve_still
        from ar_wordsearch.reader import letters_of
        from ar_wordsearch.templates import load_templates
    except ImportError:
        return None
    result = solve_still(frame_bgr, [], _templates(load_templates))
    if result is None:
        return 0.0
    got = letters_of(result[1])
    if len(got) != len(truth_rows) or len(got[0]) != len(truth_rows[0]):
        return 0.0
    # without a word list the orientation is ambiguous: score the best of the 4 rotations
    truth = np.array([list(r) for r in truth_rows])
    read = np.array([list(r) for r in got])
    return float(max((np.rot90(read, k) == truth).mean() for k in range(4)
                     if np.rot90(read, k).shape == truth.shape))


_cache = {}


def _templates(loader):
    if "t" not in _cache:
        _cache["t"] = loader()
    return _cache["t"]


def write_csv(name: str, header: list[str], rows: list[list]) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def fmt(value) -> str:
    return "" if value is None else f"{value:.3f}"
