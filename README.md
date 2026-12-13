# Real-Time AR Word Search Solver

Classical computer vision only (OpenCV + NumPy). Show a printed word-search sheet to the camera: the program finds the grid, reads the letters, searches the listed words and draws them on the live video, attached to the paper.

## Run

```
pip install -r requirements.txt
python -m ar_wordsearch --source 0 --words words.txt
```

| Option | Meaning |
|---|---|
| `--source` | camera index (`0`), a video file, or a folder of images (each image is solved on its own) |
| `--words` | text file, one word per line |
| `--mirror` | the camera delivers a mirror image: flip every frame before processing |
| `--debug` | start with the debug view on |
| `--report PATH` | write a JSON report at exit (median FPS, time per stage, detector ratio, word results) |
| `--max-frames N`, `--no-display` | for measurements and tests |

Keys in the window: `q` / `Esc` quit, `Space` pause, `s` save the raw frame to `data/snapshots/`, `d` debug view, `r` forget the sheet and search again.

Try it without a camera: `python -m ar_wordsearch --source data/examples --words data/examples/words.txt`

## What is on screen

- A colored band over every found word, drawn in the plane of the paper. A hand over the sheet stays in front of the bands.
- Bottom bar: `FOUND n/m`, one chip per word (filled = found, outlined with `?` = found with a doubtful letter, gray = not on the sheet), the system state and FPS.
- States: `SEARCH` (looking for a grid), `LOCK` (grid seen, waiting until it is still and sharp), `READ` (reading letters over several frames), `TRACK` (following the sheet), `LOST` (trying to get it back).

## Development

`uv sync`, tests with `uv run pytest -q`, experiments with `uv run python -m experiments.<name>` (results in `results/`).
Plan: `docs/superpowers/plans/2026-12-13-ar-wordsearch-solver.md`. Report notes: `report/report.md`. AI use: `AI_LOG.md`.
