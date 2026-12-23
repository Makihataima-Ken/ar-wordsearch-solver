"""Deliverable: solve the example sheets and save what the program draws and what it read.

Run:  uv run python -m experiments.exp_examples
  ->  results/examples/<name>_solved.jpg   the output frame (highlights + status bar)
  ->  results/examples.json                grid, letters, letter accuracy, every word with its cells
"""

import json

import cv2

from ar_wordsearch.pipeline import Pipeline
from ar_wordsearch.search import load_words
from ar_wordsearch.templates import load_templates
from experiments.common import RESULTS
from tests.synth import EXAMPLE_1_IMAGE, EXAMPLE_1_ROWS, EXAMPLE_2_IMAGE, EXAMPLE_2_ROWS, EXAMPLE_WORDS_FILE

# keyed by the names of the images in Examples.zip
EXAMPLES = {"example_1.png": (EXAMPLE_1_IMAGE, EXAMPLE_1_ROWS), "example_2.jpg": (EXAMPLE_2_IMAGE, EXAMPLE_2_ROWS)}


def main() -> None:
    out_dir = RESULTS / "examples"
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline = Pipeline(load_words(EXAMPLE_WORDS_FILE), load_templates())
    report = {}
    for name, (image, truth) in EXAMPLES.items():
        frame = cv2.imread(str(image))
        shown = pipeline.process_still(frame)
        out_name = name.rsplit(".", 1)[0] + "_solved.jpg"
        cv2.imwrite(str(out_dir / out_name), shown)
        entry = {"grid_found": pipeline.letters is not None, "output": f"results/examples/{out_name}"}
        if pipeline.letters is not None:
            letters = list(pipeline.letters)
            same_shape = len(letters) == len(truth) and all(len(a) == len(b) for a, b in zip(letters, truth))
            right = sum(a == b for ra, rb in zip(letters, truth) for a, b in zip(ra, rb)) if same_shape else 0
            total = sum(len(r) for r in truth)
            entry.update(rows=len(letters), cols=len(letters[0]), letters=letters,
                         letters_right=right, letters_total=total,
                         words=[{"word": r.word, "status": r.status,
                                 "cells": [list(map(list, o.cells)) for o in r.occurrences]}
                                for r in pipeline.results])
        report[name] = entry
        print(name, {k: v for k, v in entry.items() if k not in ("letters", "words")},
              [(w["word"], w["status"]) for w in entry.get("words", [])])
    (RESULTS / "examples.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
