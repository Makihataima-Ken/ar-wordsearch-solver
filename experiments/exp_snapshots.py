"""T1 experiment: reading accuracy on live snapshots.

Each data/snapshots/<name>.png needs a sibling <name>.json with the true grid, see data/snapshots/README.md.
Run:  uv run python -m experiments.exp_snapshots [words.txt]   ->  results/snapshots.json
"""

import json
import sys

import cv2
import numpy as np

from experiments.common import RESULTS, ROOT


def main() -> None:
    try:
        from ar_wordsearch.pipeline import solve_still
        from ar_wordsearch.reader import letters_of
        from ar_wordsearch.search import load_words
        from ar_wordsearch.templates import load_templates
    except ImportError:
        print("reader not implemented yet (task T3): nothing measured")
        return
    default = ROOT / "data" / "examples_essential" / "en_example_1" / "words.txt"
    words = load_words(sys.argv[1] if len(sys.argv) > 1 else default)
    templates = load_templates()
    per_image, correct, total = [], 0, 0
    for image_path in sorted((ROOT / "data" / "snapshots").glob("*.png")):
        truth_path = image_path.with_suffix(".json")
        if not truth_path.exists():
            print("skip (no ground truth):", image_path.name)
            continue
        truth = np.array([list(r) for r in json.loads(truth_path.read_text())["rows"]])
        result = solve_still(cv2.imread(str(image_path)), words, templates)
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
    (RESULTS / "snapshots.json").write_text(json.dumps(summary, indent=2))
    print("overall accuracy:", summary["overall_accuracy"])


if __name__ == "__main__":
    main()
