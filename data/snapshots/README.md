# Live snapshots

1. Print `data/examples_essential/en_example_1/sheet.png` (or any word-search sheet with a black frame).
2. Run `python -m ar_wordsearch --source 0 --words data/examples_essential/en_example_1/words.txt` and press `s` to save a raw frame here as `snap_<timestamp>.png`. Capture about 10: different rotations, distances, tilts and lighting. The picture on screen, with the found words drawn, is saved under the same name in `solved/`; press `s` when the bar shows `TRACK`, otherwise it has no words on it yet. The experiments use the raw frames only.
3. For each snapshot write `snap_<timestamp>.json` with the true grid, rows top to bottom as printed:

```json
{"rows": ["ELSBKQGBCN", "NGCHCERNBS", "DHDUUSRBSS", "MBHEBRMNEJ", "CAMERAROEN",
          "PERDTESIJL", "IRVRTFDSSS", "XUILGLDIRW", "EXICSBTVGP", "LFVRRENROC"]}
```

   A snapshot of another sheet also names its words file, which picks the reader (Latin or Arabic):

```json
{"rows": ["..."], "words": "data/examples_more/en_space/words.txt"}
```

   Two more entries are optional: `"free_path": true` for a sheet with bent words, and
   `"condition": "dim"` (or another name) to count a group of snapshots separately.

4. Run `python -m experiments.exp_snapshots` → `results/snapshots.json`.

Snapshots are ignored by git (`.gitignore`), so that nobody is published by accident. To put one in
the repository, check its background, then add its three files by name:
`git add -f data/snapshots/<name>.png data/snapshots/<name>.json data/snapshots/solved/<name>.png`. `tests/test_snapshots.py` reads the snapshots of ar_food and en_space found
here (with their `.json`) and checks the share of letters and words it gets right; it is skipped
when there are none.
