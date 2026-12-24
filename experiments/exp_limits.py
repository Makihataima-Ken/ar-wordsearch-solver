"""Limits of the still-image solver: smallest cell size and largest tilt.

Synthetic sweep (default) -> results/limits.csv and a summary on screen.
    python -m experiments.exp_limits
The same measurement on real captures (image + ground-truth JSON next to it):
    python -m experiments.exp_limits --snapshots data/snapshots
where every `name.png|jpg` has a `name.json`, see data/snapshots/README.md. The words choose the reader.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from experiments.common import snapshot_info, snapshot_truth, write_csv
from ar_wordsearch.app import load_reader
from ar_wordsearch.pipeline import solve_still
from ar_wordsearch.reader import letters_of
from ar_wordsearch.search import find_exact
from ar_wordsearch.templates import load_templates
from ar_wordsearch.wordlists import script_of
from tests.synth import EXAMPLE_1_ROWS, EXAMPLE_2_ROWS, EXAMPLE_WORDS, place_in_scene, render_sheet

SHEET_CELL = 60
CELL_SIZES = [40, 36, 32, 28, 24, 20, 18, 16, 14, 13, 12, 11, 10, 9, 8]
TILTS = list(range(0, 80, 5))
SEEDS = 3
TILT_SWEEP_CELL = 30
DEFAULT_WORDS = "data/examples_essential/en_example_1/words.txt"   # snapshots whose .json names no words


def measure(frame, rows, words, templates) -> tuple[float, int, int, bool]:
    """(letter accuracy, words with the right status, words, grid found)."""
    expected = {w: bool(find_exact(rows, w)) for w in words}
    result = solve_still(frame, words, templates)
    if result is None:
        return 0.0, 0, len(words), False
    _, reads, word_results = result
    got = letters_of(reads)
    if len(got) != len(rows) or len(got[0]) != len(rows[0]):
        return 0.0, 0, len(words), True
    accuracy = float(np.mean([a == b for g, r in zip(got, rows) for a, b in zip(g, r)]))
    right = 0
    for wr in word_results:
        if expected[wr.word]:
            truth_cells = {frozenset(o.cells) for o in find_exact(rows, wr.word)}
            right += wr.status in ("found", "uncertain") and {frozenset(o.cells) for o in wr.occurrences} == truth_cells
        else:
            right += wr.status == "missing"
    return accuracy, right, len(words), True


def synthetic(templates):
    sheets = [(EXAMPLE_1_ROWS, "arialbd.ttf"), (EXAMPLE_2_ROWS, "verdanab.ttf"), (EXAMPLE_1_ROWS, "segoeuib.ttf")]
    rendered = []
    for rows, font in sheets:
        sheet, corners = render_sheet(rows, cell_px=SHEET_CELL, font=font)
        _, quad, _ = place_in_scene(sheet, corners, scale=1.0)
        cell_at_scale_1 = float(np.linalg.norm(quad[1] - quad[0])) / len(rows[0])
        rendered.append((rows, sheet, corners, cell_at_scale_1))
    out = []
    plan = [("cell_size", cell, 0) for cell in CELL_SIZES] + [("tilt", TILT_SWEEP_CELL, tilt) for tilt in TILTS]
    for sweep, cell, tilt in plan:
        for seed in range(SEEDS):
            rows, sheet, corners, cell_at_scale_1 = rendered[seed]
            frame, quad, _ = place_in_scene(sheet, corners, rot_deg=[0, 12, -25][seed], tilt_deg=tilt,
                                            scale=cell / cell_at_scale_1, seed=seed)
            if (quad < 0).any() or (quad[:, 0] >= frame.shape[1]).any() or (quad[:, 1] >= frame.shape[0]).any():
                continue                                             # grid does not fit in the frame
            sides = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
            shortest_cell = float(sides.min() / len(rows))          # after foreshortening
            acc, right, total, found = measure(frame, rows, EXAMPLE_WORDS, templates)
            out.append([sweep, cell, tilt, seed, f"{shortest_cell:.1f}", int(found), f"{acc:.3f}", right, total])
            print(sweep, "cell", cell, "tilt", tilt, "seed", seed, "grid", found, "letters %.3f" % acc, f"words {right}/{total}")
    path = write_csv("limits.csv", ["sweep", "cell_px", "tilt_deg", "seed", "shortest_cell_px", "grid_found",
                                    "letter_accuracy", "words_right", "words_total"], out)
    print("wrote", path)

    def all_right(sweep, key_index, value):
        runs = [r for r in out if r[0] == sweep and r[key_index] == value]
        return bool(runs) and all(r[7] == r[8] for r in runs)

    ok_cells = [c for c in CELL_SIZES if all_right("cell_size", 1, c)]
    ok_tilts = [t for t in TILTS if all_right("tilt", 2, t)]
    smallest = min((c for c in ok_cells if all(d in ok_cells for d in CELL_SIZES if d >= c)), default=None)
    largest = max((t for t in ok_tilts if all(d in ok_tilts for d in TILTS if d <= t)), default=None)
    print(f"smallest cell size with all words right in all {SEEDS} runs (frontal): {smallest} px")
    print(f"largest tilt with all words right in all {SEEDS} runs (cell {TILT_SWEEP_CELL} px): {largest} deg")


def snapshots(folder: Path):
    out = []
    for image in sorted(p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")):
        truth = snapshot_truth(image, DEFAULT_WORDS)
        if truth is None:
            continue
        if snapshot_info(image)["free_path"]:
            continue                                                 # straight words only; see exp_snapshots
        rows, words = truth
        acc, right, total, found = measure(cv2.imread(str(image)), rows, words, load_reader(script_of(words)))
        out.append([image.name, int(found), f"{acc:.3f}", right, total])
        print(image.name, "grid", found, "letters %.3f" % acc, f"words {right}/{total}")
    print("wrote", write_csv("limits_snapshots.csv", ["image", "grid_found", "letter_accuracy", "words_right", "words_total"], out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshots", type=Path, help="folder with captures and ground-truth JSON files")
    args = parser.parse_args()
    if args.snapshots:
        snapshots(args.snapshots)
    else:
        synthetic(load_templates())
