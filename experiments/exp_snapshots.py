"""T1 experiment: reading accuracy on live snapshots.

Each data/snapshots/<name>.png needs a sibling <name>.json with the true grid, see data/snapshots/README.md.
A "words" entry in the .json names the word list of that sheet (its letters also choose the
alphabet, as in the app); without it the list given on the command line is used. "free_path": true
searches bent words; "condition" (e.g. "dim") groups the accuracy.
Run:  uv run python -m experiments.exp_snapshots [words.txt]   ->  results/snapshots.json
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.app import load_reader
from ar_wordsearch.path_search import solve_paths
from ar_wordsearch.pipeline import solve_still
from ar_wordsearch.reader import letters_of
from ar_wordsearch.search import solve
from ar_wordsearch.wordlists import script_of
from experiments.common import RESULTS, ROOT, snapshot_info, snapshot_truth

SNAPSHOTS = ROOT / "data" / "snapshots"
DEFAULT_WORDS = ROOT / "data" / "examples_essential" / "en_example_1" / "words.txt"


def main() -> None:
    default_words = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_WORDS
    per_image, correct, total = [], 0, 0
    for image_path in sorted(SNAPSHOTS.glob("*.png")):
        spec = snapshot_truth(image_path, default_words)
        if spec is None:
            continue
        rows, words = spec
        truth = np.array([list(r) for r in rows])
        info = snapshot_info(image_path)
        result = solve_still(cv2.imread(str(image_path)), words, load_reader(script_of(words)),
                             solve_paths if info["free_path"] else solve)
        entry = {"image": image_path.name, "grid_found": result is not None, "letters": int(truth.size), **info,
                 "correct": 0, "accuracy": 0.0, "words_found": []}
        if result is not None:
            read = np.array([list(r) for r in letters_of(result[1])])
            ok = int((read == truth).sum()) if read.shape == truth.shape else 0
            entry.update(size=list(read.shape), correct=ok, accuracy=ok / truth.size,
                         words_found=[w.word for w in result[2] if w.status != "missing"])
            correct += ok
        total += truth.size
        per_image.append(entry)
        print(ascii(entry))                                # a Windows console may lack the Arabic letters
    RESULTS.mkdir(exist_ok=True)
    groups = {}
    for entry in per_image:
        groups.setdefault(entry["condition"], []).append(entry)
    summary = {"images": per_image, "overall_accuracy": correct / total if total else None,
               "by_condition": {name: sum(e["correct"] for e in part) / sum(e["letters"] for e in part)
                                for name, part in groups.items()}}
    (RESULTS / "snapshots.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("overall accuracy:", summary["overall_accuracy"], summary["by_condition"])


if __name__ == "__main__":
    main()
