# Real-Time AR Word Search Solver

Classical computer vision only (OpenCV + NumPy). Shows a printed word-search sheet to the camera, reads the grid, finds the listed words and draws them on the live video.

```
pip install -r requirements.txt
python -m ar_wordsearch --source 0 --words words.txt
```

Development: `uv sync`, tests with `uv run pytest -q`.
Work in progress — see `docs/superpowers/plans/2026-12-13-ar-wordsearch-solver.md`.
