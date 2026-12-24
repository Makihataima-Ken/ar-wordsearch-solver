"""B1 experiment: the Arabic letter reader, with the same protocol as exp_confusion (English).

Part 1, leave-one-font-out confusion: each font is read with templates of the other fonts at
three tilts and three image qualities, once with the two-step reader (body, then dots) and
once with plain whole-letter matching. Errors inside a body group (ب read as ت) are counted
as dot errors, and those where the read letter has fewer dots as lost dots.
Part 2, cell-size sweep: frontal clean scenes from 60 px down to 14 px per cell; share of
dotted letters whose dots are still seen as separate marks, and reading accuracy.

Run:  uv run python -m experiments.exp_arabic
  ->  results/confusion_ar.csv, results/arabic_summary.json, results/arabic_cell_size.csv
"""

import json
from collections import Counter

import cv2
import numpy as np

from ar_wordsearch import reader
from ar_wordsearch.arabic import DOTS, GROUP_OF, LETTERS, extract_arabic, load_arabic_templates
from ar_wordsearch.grid_layout import make_layout, warp_grid
from ar_wordsearch.templates import TemplateSet, unit_rows
from experiments.common import RESULTS, write_csv
from experiments.exp_confusion import QUALITIES, TILTS
from tests.synth import place_in_scene, render_sheet
from tools.make_templates import AR_FONTS

NAMES = ["alef", "ba", "ta", "tha", "jim", "ha", "kha", "dal", "dhal", "ra", "zay", "sin", "shin", "sad", "dad",
         "tah", "zah", "ain", "ghain", "fa", "qaf", "kaf", "lam", "mim", "nun", "heh", "waw", "ya"]
ROWS, COLS = 10, 14
CELL_SIZES = [60, 50, 44, 38, 32, 28, 24, 20, 17, 14]
SWEEP_FONTS = ["arialbd.ttf", "tahomabd.ttf", "timesbd.ttf", "segoeuib.ttf"]


def alphabet_rows(seed: int) -> list[str]:
    """10 x 14 grid holding every letter five times, shuffled."""
    letters = np.random.default_rng(seed).permutation(list(LETTERS * 5))
    return ["".join(letters[r * COLS:(r + 1) * COLS]) for r in range(ROWS)]


def whole_letter_set(templates) -> TemplateSet:
    """The templates that show complete letters (no separate dots expected), as a plain set."""
    keep = (templates.ratios.sum(axis=1) == 0) & (templates.counts.sum(axis=1) == 0)
    glyphs = templates.glyphs[keep]
    return TemplateSet(templates.letters[keep], templates.fonts[keep], glyphs, unit_rows(glyphs),
                       templates.alphabet, templates.letter_index[keep])


def confusion_run(two_step: bool):
    confusion = np.zeros((28, 28), int)
    ok, totals, by_font, kinds = Counter(), Counter(), Counter(), Counter()
    for f_i, font in enumerate(AR_FONTS):
        templates = load_arabic_templates(exclude_fonts=(font,))
        if not two_step:
            templates = whole_letter_set(templates)
        rows = alphabet_rows(f_i)
        sheet, corners = render_sheet(rows, cell_px=56, font=font, center=True)
        for tilt in TILTS:
            frame, truth, _ = place_in_scene(sheet, corners, rot_deg=15 + 20 * f_i, tilt_deg=tilt, scale=0.85, seed=f_i)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            layout = make_layout(truth.astype(np.float32), ROWS, COLS)
            for q_name, degrade in QUALITIES.items():
                warp = warp_grid(degrade(gray), layout)
                if two_step:
                    reads = reader.read_grid(warp, layout, templates)
                else:                                   # whole letters, dots included in the glyph
                    tries = []                          # at both ink levels, as reader.read_grid does
                    for light in (True, False):
                        found = [f and f[:2] for f in extract_arabic(warp, ROWS, COLS, whole=True, light=light)]
                        tries.append(reader._read_glyphs(found, templates, use_features=False))
                    flat = max(tries, key=reader.lead)
                    reads = [flat[r * COLS:(r + 1) * COLS] for r in range(ROWS)]
                for r in range(ROWS):
                    for c in range(COLS):
                        true, got = rows[r][c], reads[r][c].letter
                        totals[(tilt, q_name)] += 1
                        if got == true:
                            ok[(tilt, q_name)] += 1
                            by_font[font] += 1
                            continue
                        if got in LETTERS:
                            confusion[LETTERS.index(true), LETTERS.index(got)] += 1
                        same_body = got in GROUP_OF.get(true, "")
                        kinds["dot error (same body)" if same_body else "body error"] += 1
                        if same_body and sum(DOTS[got]) < sum(DOTS[true]):
                            kinds[f"lost dots, {q_name}"] += 1
    return confusion, ok, totals, by_font, kinds


def cell_size_sweep(templates):
    out = []
    for cell in CELL_SIZES:
        seen = dotted = right = right_dotted = total = same_body = 0
        for f_i, font in enumerate(SWEEP_FONTS):
            rows = alphabet_rows(100 + f_i)
            sheet, corners = render_sheet(rows, cell_px=56, font=font, decorations=False, center=True)
            _, quad, _ = place_in_scene(sheet, corners, scale=1.0)
            at_scale_1 = float(np.linalg.norm(quad[1] - quad[0])) / COLS
            frame, truth, _ = place_in_scene(sheet, corners, scale=cell / at_scale_1, seed=f_i)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            layout = make_layout(truth.astype(np.float32), ROWS, COLS)
            warp = warp_grid(gray, layout)
            found = extract_arabic(warp, ROWS, COLS)
            reads = reader.read_grid(warp, layout, templates)
            for r in range(ROWS):
                for c in range(COLS):
                    true, got, cell_found = rows[r][c], reads[r][c].letter, found[r * COLS + c]
                    total += 1
                    right += got == true
                    same_body += got != true and got in GROUP_OF[true]
                    if sum(DOTS[true]):
                        dotted += 1
                        right_dotted += got == true
                        seen += cell_found is not None and sum(cell_found[3]) > 0
        out.append([cell, f"{seen / dotted:.3f}", f"{right_dotted / dotted:.3f}", f"{right / total:.3f}", same_body, total])
        print("cell", cell, "dots seen", out[-1][1], "dotted letters right", out[-1][2], "all letters right", out[-1][3],
              "dot errors", same_body)
    return out


def main() -> None:
    summary = {}
    for label, two_step in (("whole_letter_ncc", False), ("two_step_body_and_dots", True)):
        confusion, ok, totals, by_font, kinds = confusion_run(two_step)
        total, correct = int(sum(totals.values())), int(sum(ok.values()))
        pairs = sorted(((int(confusion[i, j]), NAMES[i], NAMES[j]) for i in range(28) for j in range(28)
                        if i != j and confusion[i, j]), reverse=True)
        summary[label] = {
            "accuracy": correct / total, "cells": total, "errors": total - correct,
            "by_condition": {f"tilt{t}_{q}": ok[(t, q)] / totals[(t, q)] for (t, q) in sorted(totals)},
            "by_held_out_font": {f: by_font[f] / (total / len(AR_FONTS)) for f in AR_FONTS},
            "error_kinds": dict(sorted(kinds.items())),
            "top_confusions": [f"{a}->{b}: {n}" for n, a, b in pairs[:15]],
        }
        print(label, f"accuracy {correct / total:.4f} ({total - correct} errors of {total})")
        print("   ", summary[label]["error_kinds"])
        print("   ", summary[label]["top_confusions"])
        print("   ", {k: round(v, 3) for k, v in summary[label]["by_held_out_font"].items()})
        if two_step:
            write_csv("confusion_ar.csv", ["true\\read"] + NAMES, [[NAMES[i]] + confusion[i].tolist() for i in range(28)])
    sweep = cell_size_sweep(load_arabic_templates())
    write_csv("arabic_cell_size.csv", ["cell_px", "dotted_cells_with_dots_seen", "dotted_letters_right",
                                       "all_letters_right", "dot_errors", "cells"], sweep)
    english = json.loads((RESULTS / "confusion_summary.json").read_text())["ncc_plus_features"]
    summary["english_same_protocol"] = {"accuracy": english["accuracy"], "by_condition": english["by_condition"]}
    (RESULTS / "arabic_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
