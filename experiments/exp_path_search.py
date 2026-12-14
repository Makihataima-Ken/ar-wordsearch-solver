"""B2 experiment: time of the free-path search and number of paths it finds.

Run:  uv run python -m experiments.exp_path_search   ->  results/path_search.json
"""

import json

from ar_wordsearch.path_search import find_paths
from ar_wordsearch.search import find_exact
from experiments.common import RESULTS, median_ms
from tests.synth import BENT_PATHS, BENT_WORDS, bent_rows, fill_paths, random_rows

WORDS = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE", "ROBOT", "GRADIENT"]


def main() -> None:
    report = {}
    cases = {
        "bent sheet 10x10, 8 words": (bent_rows(), BENT_WORDS),
        "random 16x16, 10 words": (random_rows(16, 16, seed=3), WORDS),
        "16x16 with the 7 bent words planted, 10 words": (fill_paths(16, 16, BENT_PATHS, seed=5), WORDS),
        "worst case: 16x16 of one letter, word AAAAAAAA": (["A" * 16] * 16, ["AAAAAAAA"]),
    }
    for name, (grid, words) in cases.items():
        paths = find_paths(grid, words)
        report[name] = {
            "free_path_ms": round(median_ms(lambda: find_paths(grid, words)), 3),
            "straight_search_ms": round(median_ms(lambda: [find_exact(grid, w) for w in words]), 3),
            "words_found": sum(bool(p) for p in paths.values()),
            "paths_per_word": {w: len(p) for w, p in paths.items()},
        }
        print(name, report[name])
    report["frame_budget_ms"] = 66
    (RESULTS / "path_search.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
