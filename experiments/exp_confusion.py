"""T3 experiment: confusion matrix of the letter reader, leave-one-font-out.

Each font is read with templates built from the *other* fonts, in synthetic scenes at three tilts
and three image qualities. Writes the 26x26 confusion matrix, accuracy with and without the
second-feature rerank, the most confused pairs, and crops of misread cells.
Run:  uv run python -m experiments.exp_confusion    ->  results/confusion.csv, confusion_summary.json, errors/
"""

import json
from collections import Counter

import cv2
import numpy as np

from ar_wordsearch import preprocess as pp
from ar_wordsearch import reader
from ar_wordsearch.grid_layout import make_layout, warp_grid
from ar_wordsearch.templates import load_templates
from experiments.common import RESULTS, write_csv
from tests.synth import place_in_scene, render_sheet
from tools.make_templates import FONTS

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
TILTS = [0, 25, 45]
QUALITIES = {
    "clean": lambda g: g,
    "blur+noise": lambda g: pp.add_gaussian_noise(cv2.GaussianBlur(g, (0, 0), 1.2), 8, seed=3),
    "motion+noise": lambda g: pp.add_gaussian_noise(pp.motion_blur(g, 5, 30), 6, seed=4),
}


def alphabet_rows(seed: int) -> list[str]:
    """10 x 13 grid holding every letter five times, shuffled."""
    rng = np.random.default_rng(seed)
    letters = rng.permutation(list(LETTERS * 5))
    return ["".join(letters[r * 13:(r + 1) * 13]) for r in range(10)]


def run(use_features: bool, save_errors: bool):
    confusion = np.zeros((26, 26), int)
    per_condition = Counter()
    totals = Counter()
    by_font = Counter()
    errors_saved = Counter()
    for f_i, font in enumerate(FONTS):
        templates = load_templates(exclude_fonts=(font,))
        rows = alphabet_rows(f_i)
        sheet, corners = render_sheet(rows, cell_px=56, font=font)
        for tilt in TILTS:
            frame, truth, _ = place_in_scene(sheet, corners, rot_deg=15 + 20 * f_i, tilt_deg=tilt, scale=0.85, seed=f_i)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            layout = make_layout(truth.astype(np.float32), 10, 13)
            for q_name, degrade in QUALITIES.items():
                warp = warp_grid(degrade(gray), layout)
                reads = reader.read_grid(warp, layout, templates, use_features=use_features)
                for r in range(10):
                    for c in range(13):
                        true, got = rows[r][c], reads[r][c]
                        totals[(tilt, q_name)] += 1
                        if got.letter == true:
                            per_condition[(tilt, q_name)] += 1
                            by_font[font] += 1
                        if got.letter in LETTERS:
                            confusion[LETTERS.index(true), LETTERS.index(got.letter)] += 1
                        if got.letter != true and save_errors and errors_saved[(true, got.letter)] < 3:
                            errors_saved[(true, got.letter)] += 1
                            p = layout.cell_px
                            name = f"{true}_as_{got.letter}_{font[:-4]}_t{tilt}_{q_name.replace('+', '_')}.png"
                            (RESULTS / "errors").mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(str(RESULTS / "errors" / name), warp[r * p:(r + 1) * p, c * p:(c + 1) * p])
    return confusion, per_condition, totals, by_font


def main() -> None:
    summary = {}
    for label, use_features in (("ncc_only", False), ("ncc_plus_features", True)):
        confusion, ok, totals, by_font = run(use_features, save_errors=use_features)
        total, correct = int(sum(totals.values())), int(sum(ok.values()))
        pairs = [(int(confusion[i, j]), LETTERS[i], LETTERS[j]) for i in range(26) for j in range(26)
                 if i != j and confusion[i, j]]
        pairs.sort(reverse=True)
        summary[label] = {
            "accuracy": correct / total, "cells": total, "errors": total - correct,
            "by_condition": {f"tilt{t}_{q}": ok[(t, q)] / totals[(t, q)] for (t, q) in sorted(totals)},
            "by_held_out_font": {f: by_font[f] / (total / len(FONTS)) for f in FONTS},
            "top_confusions": [f"{a}->{b}: {n}" for n, a, b in pairs[:15]],
        }
        print(label, f"accuracy {correct / total:.4f} ({total - correct} errors of {total})")
        print("   ", summary[label]["top_confusions"])
        print("   ", {k: round(v, 3) for k, v in summary[label]["by_held_out_font"].items()})
        if use_features:
            write_csv("confusion.csv", ["true\\read"] + list(LETTERS),
                      [[LETTERS[i]] + confusion[i].tolist() for i in range(26)])
    (RESULTS / "confusion_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
