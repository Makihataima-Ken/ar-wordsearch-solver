# B2 — Free-path words

Run with `--free-path`. A word may turn at every letter: each next letter lies in one of the 8 neighbors of the current cell, and no cell is used twice within a word. Example: `python -m ar_wordsearch --source data/examples_essential/path_example --words data/examples_essential/path_example/words.txt --free-path`. Key `n` shows the next way to trace every word that has several.

## Method (`ar_wordsearch/path_search.py`)

- **Search.** All words are stored in a trie (prefix tree). A depth-first walk starts at every cell and steps to a neighbor only when its letter continues some word in the trie, so a path is dropped as soon as no word begins with it. One walk serves all words at once. A visited flag per cell prevents using a cell twice; it is cleared on the way back (backtracking).
- **Several answers.** Every path of a word is kept (paths over the same set of cells count once). The pipeline shows one path per word and key `n` moves to the next; the choice survives while the sheet stays the same.
- **Bounds.** On a grid with many equal letters the number of paths grows as 8^length. A word that has 50 paths is removed from the trie, and the whole search stops after 40 000 visited cells.
- **Drawing** (`overlay.render_canvas_paths`). A line through the cell centers in letter order, a disc with the digit 1 on the first letter and an arrowhead on the last, in the word's color; projected onto the paper by the same homography code as the straight highlights, and cut by the same occlusion mask.

## Measured (`experiments/exp_path_search.py`, `results/path_search.json`)

| Grid | Free-path search | Straight 8-direction search | Words found |
|---|---|---|---|
| Bent-word sheet 10×10, 8 words | 0.23 ms | 0.26 ms | 7 (one word is absent) |
| Random 16×16, 10 words | 0.27 ms | 0.90 ms | 0 |
| 16×16 with 7 bent words planted, 10 words | 0.25 ms | 0.73 ms | 7 |
| Worst case: 16×16 of one letter, word of 8 equal letters | 0.13 ms | 2.81 ms | 1 (50 paths, capped) |

The budget was one frame time (66 ms); the search takes under 0.3 ms. It is faster than the straight search because the trie rejects most start cells after one or two letters, while the straight search tests each word in 8 directions separately.

**A fault found while measuring.** The first version stopped *recording* paths at the cap but kept *searching*: on the one-letter grid it did not finish within two minutes. Now a capped word leaves the trie and a step budget ends the search; two tests cover this (a one-letter 16×16 grid must finish in under 0.2 s).

## Limits

- **Chance matches.** With free paths a short word can appear by accident: on the test sheet (random filler letters) EDGE has 6 paths and CAMERA 2, although each was planted once. The program cannot know which one the puzzle author meant; it shows the first and offers the others with `n`. For the same reason an absent short word may be reported as found.
- **No tolerant matching.** Only the best-read letter of each cell is used, so one misread letter loses the word. Allowing substitutions here would connect almost any word somewhere.
- Past the cap (50 paths per word) or the step budget, further paths are not listed.
- On four webcam photos of printed sheets, 0.998 of the letters are right and all 31 words are found (`results/snapshots.json`); its live tracking was not measured separately.
