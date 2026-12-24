"""Real webcam frames (data/snapshots/, see its README): printed sheets held by hand in front of a
1280x720 webcam, each with its true grid and words file. Hairlines of serif letters and small
Arabic dots come out light in these frames; this checks that the reader keeps them.

The snapshots stay on the computer that took them (the folder is in .gitignore); without any
snapshot of a sheet its test is skipped."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.app import load_reader
from ar_wordsearch.pipeline import solve_still
from ar_wordsearch.reader import letters_of
from ar_wordsearch.search import load_words
from ar_wordsearch.wordlists import script_of

ROOT = Path(__file__).parent.parent
SNAPSHOTS = ROOT / "data" / "snapshots"


def _solve(image_path: Path):
    """(share of letters read right, words found, last word of the list found)."""
    spec = json.loads(image_path.with_suffix(".json").read_text(encoding="utf-8"))
    words = load_words(ROOT / spec["words"])
    layout, reads, results = solve_still(cv2.imread(str(image_path)), words, load_reader(script_of(words)))
    got, rows = letters_of(reads), spec["rows"]
    assert (len(got), len(got[0])) == (len(rows), len(rows[0]))
    right = sum(a == b for g, r in zip(got, rows) for a, b in zip(g, r)) / (len(rows) * len(rows[0]))
    found = sum(r.status == "found" for r in results[:-1])
    return right, found, results[-1].status != "missing"


def _sheet(words_name: str) -> list[Path]:
    return [p for p in sorted(SNAPSHOTS.glob("*.png"))
            if p.with_suffix(".json").exists()
            and words_name in (spec := json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))).get("words", "")
            and spec.get("condition", "normal") == "normal"]      # dim frames: a known limit, see report section 7


@pytest.mark.parametrize("sheet,min_letters,min_words", [("ar_food", 0.88, 0.75), ("en_space", 0.88, 0.6)])
def test_real_webcam_snapshots_are_read(sheet, min_letters, min_words):
    paths = _sheet(sheet)
    if not paths:
        pytest.skip(f"no snapshots of {sheet} in data/snapshots")
    solved = [_solve(p) for p in paths]
    assert np.mean([s[0] for s in solved]) >= min_letters
    assert np.mean([s[1] for s in solved]) >= min_words * 11      # both lists hold 11 words on the sheet
    assert not any(s[2] for s in solved)                          # the word that is not on the sheet stays gray
