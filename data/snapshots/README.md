# Live snapshots

1. Print `data/examples_essential/en_example_1/sheet.png` (or any word-search sheet with a black frame).
2. Run `python -m ar_wordsearch --source 0 --words data/examples_essential/en_example_1/words.txt` and press `s` to save a raw frame here as `snap_<timestamp>.png`. Capture about 10: different rotations, distances, tilts and lighting.
3. For each snapshot write `snap_<timestamp>.json` with the true grid, rows top to bottom as printed:

```json
{"rows": ["ELSBKQGBCN", "NGCHCERNBS", "DHDUUSRBSS", "MBHEBRMNEJ", "CAMERAROEN",
          "PERDTESIJL", "IRVRTFDSSS", "XUILGLDIRW", "EXICSBTVGP", "LFVRRENROC"]}
```

4. Run `python -m experiments.exp_snapshots` → `results/snapshots.json`.
