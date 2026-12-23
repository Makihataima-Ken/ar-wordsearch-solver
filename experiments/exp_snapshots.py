"""T1 experiment: reading accuracy on live snapshots.

Each data/snapshots/<name>.png needs a sibling <name>.json with the true grid, see data/snapshots/README.md.
A "words" entry in the .json names the word list of that sheet (its letters also choose the
alphabet, as in the app); without it the list given on the command line is used.
Run:  uv run python -m experiments.exp_snapshots [words.txt]   ->  results/snapshots.json
"""

import json
import sys

import cv2
import numpy as np

from experiments.common import RESULTS, ROOT


def main() -> None:
    try:
        from ar_wordsearch.app import load_reader
        from ar_wordsearch.pipeline import solve_still
        from ar_wordsearch.reader import letters_of
        from ar_wordsearch.search import load_words
        from ar_wordsearch.wordlists import script_of
    except ImportError:
        print("reader not implemented yet (task T3): nothing measured")
        return
    default = ROOT / "data" / "examples_essential" / "en_example_1" / "words.txt"
    default_words = sys.argv[1] if len(sys.argv) > 1 else default
    per_image, correct, total = [], 0, 0
    for image_path in sorted((ROOT / "data" / "snapshots").glob("*.png")):
        truth_path = image_path.with_suffix(".json")
        if not truth_path.exists():
            print("skip (no ground truth):", image_path.name)
            continue
        spec = json.loads(truth_path.read_text(encoding="utf-8"))
        truth = np.array([list(r) for r in spec["rows"]])
        words_path = ROOT / spec["words"] if "words" in spec else default_words
        words = load_words(words_path)
        result = solve_still(cv2.imread(str(image_path)), words, load_reader(script_of(words)))
        entry = {"image": image_path.name, "grid_found": result is not None, "letters": int(truth.size)}
        if result is not None:
            read = np.array([list(r) for r in letters_of(result[1])])
            ok = int((read == truth).sum()) if read.shape == truth.shape else 0
            entry.update(size=list(read.shape), correct=ok, accuracy=ok / truth.size,
                         words_found=[w.word for w in result[2] if w.status != "missing"])
            correct += ok
        total += truth.size
        per_image.append(entry)
        print(entry)
    RESULTS.mkdir(exist_ok=True)
    summary = {"images": per_image, "overall_accuracy": correct / total if total else None}
    (RESULTS / "snapshots.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("overall accuracy:", summary["overall_accuracy"])


if __name__ == "__main__":
    main()
