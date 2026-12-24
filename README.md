# Real-Time AR Word Search Solver

Classical computer vision only (OpenCV + NumPy, no learned model, no OCR engine). Show a printed word-search sheet to the camera: the program finds the grid, reads the letters, searches the listed words and draws them on the live video, attached to the paper.

![Example output](results/examples/example_2_solved.jpg)

## Install and run

```
pip install -r requirements.txt
python -m ar_wordsearch --source 0 --words words.txt
```

Developed and tested with Python 3.14, NumPy 2.5.5 and opencv-python 5.1.0.95 on Windows 11.

| Option | Meaning |
|---|---|
| `--source` | camera index (`0`), a video file, or a folder of images (each image is solved on its own) |
| `--words` | text file, one word per line, or a folder of such files (its `*.txt` files and every `words.txt` below it). May be given more than once; keys `[` `]` switch between the lists |
| `--lang auto\|en\|ar` | alphabet on the sheet: `en` = A–Z, `ar` = the 28 Arabic letters, `auto` (default) = from the letters of the word list. Key `l` switches it |
| `--free-path` | words may bend at every letter (8 neighbors, no cell twice). Key `f` switches it |
| `--mirror` | the camera delivers a mirror image: flip every frame before processing |
| `--exposure N` | fixed camera exposure instead of automatic (driver units; on Windows usually log2 seconds, `-6` = 1/64 s). A short exposure avoids motion blur in a dim room |
| `--gain N` | fixed camera gain (driver units); raise it together with a short `--exposure` |
| `--camera-size WxH` | ask the camera for another frame size than 1280x720, e.g. `1920x1080`: more pixels per letter read better when the cells are small (a 15 × 15 sheet, or one held far away). Costs speed; a camera that cannot give the size says so at start |
| `--debug` | start with the debug view on |
| `--report FILE` | write a JSON report to this file (in an existing folder) at exit (median FPS, time per stage, detector ratio, word results) |
| `--max-frames N`, `--no-display` | for measurements and tests |

Close the window or press `q` / `Esc` to quit. Other keys: `Space` pause, `s` save the raw frame to `data/snapshots/` and the picture on screen, with the drawn words, to `data/snapshots/solved/` under the same name (wait for `TRACK` first: before that no words are drawn), `d` debug view, `r` forget the sheet and search again, `n` next path of each word (with `--free-path`).

### Switching word lists and language while it runs

To test several papers without restarting, give `--words` a folder:

```
python -m ar_wordsearch --source 0 --words data/examples_more
```

| Key | Action |
|---|---|
| `]` / `[` | next / previous word list (wraps around; a list that cannot be read is skipped with a warning) |
| `o` | pick any words file in a file dialog; it joins the lists after the current one |
| `l` | switch the alphabet of the sheet between `en` and `ar` |
| `f` | switch free-path mode on or off |

A new list sets the alphabet from its own letters (Arabic letters mean `ar`), so `en_space` and `ar_food` can follow each other without pressing `l`. A words file saved again in a text editor is read again by itself within half a second. Every change makes the program find and read the sheet again. On a paused frame or an image folder the shown image is solved again at once. The list name and the alphabet stand in the status bar, and a short message appears at the top after every change.

### Example sheets

`data/examples_essential/` holds the four basic sheets, one folder per sheet with its image and its `words.txt` (the same layout as `data/examples_more/`):

| Folder | Sheet | Extra option |
|---|---|---|
| `en_example_1` | example 1 of `Examples.zip`, flat scan, 10×10, with `solution/` | |
| `en_example_2_photo` | example 2 of `Examples.zip`, photo, 12×12, with `solution/` | |
| `ar_example` | the 28 Arabic letters (details and limits in `report/b1_arabic.md`) | |
| `path_example` | free-path words (details in `report/b2_free_path.md`) | `--free-path` |

Try it without a camera:

```
python -m ar_wordsearch --source data/examples_essential/en_example_1 --words data/examples_essential/en_example_1/words.txt
python -m ar_wordsearch --source data/examples_essential/ar_example --words data/examples_essential/ar_example/words.txt
python -m ar_wordsearch --source data/examples_essential/path_example --words data/examples_essential/path_example/words.txt --free-path
```

With a camera and all four lists: `python -m ar_wordsearch --source 0 --words data/examples_essential` (keys `[` `]`, and `f` for the free-path sheet).

### More example sheets

`data/examples_more/` holds nine more sheets, three per mode. Each folder has the image, its `words.txt` and `solution/` (answer key drawn from the ground truth, and `answers.txt` with the grid and the cells of every word). The last word of every list is not on the sheet and must stay gray. Folders ending in `_photo` show the sheet rotated and tilted on a desk.

| Folder | Grid | Extra option |
|---|---|---|
| `en_animals` | 12×12, Arial | |
| `en_space` | 15×15, Times, with grid lines | |
| `en_kitchen_photo` | 8×8, Verdana, camera view | |
| `ar_animals` | 10×10, Arial | `--lang ar` |
| `ar_food` | 12×12, Tahoma | `--lang ar` |
| `ar_nature_photo` | 8×8, camera view | `--lang ar` |
| `path_sports` | 10×10 | `--free-path` |
| `path_countries` | 12×12, Consolas | `--free-path` |
| `path_music_photo` | 8×8, camera view | `--free-path` |

```
python -m ar_wordsearch --source data/examples_more/en_space --words data/examples_more/en_space/words.txt
python -m ar_wordsearch --source data/examples_more/ar_food --words data/examples_more/ar_food/words.txt --lang ar
python -m ar_wordsearch --source data/examples_more/path_sports --words data/examples_more/path_sports/words.txt --free-path
```

The Arabic lists use normal spelling (`أسد`, `شجرة`, `ذئب`); the program folds them to the 28 letters on the sheet. The sheets are written by `python -m tools.make_more_examples`, which also solves each one and compares it with the ground truth (needs the Windows fonts). To add a sheet, add an entry to `EXAMPLES` in that file.

A missing or empty words file (or a folder without any) ends the program with exit code 2 and a one-line message. While running, an unusable file only gives a warning and the current list stays.

## What is on screen

- A colored band over every found word, drawn in the plane of the paper. A hand over the sheet stays in front of the bands.
- Bottom bar: `FOUND n/m`, one chip per word (filled = found, outlined with `?` = found with a doubtful letter, gray = not on the sheet), the system state and FPS.
- States: `SEARCH` (looking for a grid), `LOCK` (grid seen, waiting until it is still and sharp), `READ` (reading letters over several frames), `TRACK` (following the sheet), `LOST` (trying to get it back).

Hold the sheet still for about half a second after it appears: letters are read only from still, sharp frames.

## Modules

| File in `ar_wordsearch/` | Task | Content |
|---|---|---|
| `video.py`, `preprocess.py` | T1 | frame source (camera, video, image folder), FPS and stage timing, gray conversion, thresholds, background normalization, sharpness |
| `grid_detect.py`, `grid_layout.py` | T2 | frame detection among contour quadrilaterals, sub-pixel corners, warp, rows and columns, cell map |
| `glyphs.py`, `templates.py`, `reader.py`, `features.py` | T3 | glyph extraction and normalization, template matching (NCC), shape features for look-alike letters |
| `search.py`, `orientation.py` | T3 | exact and tolerant search in 8 directions, choice of the sheet orientation |
| `state_machine.py`, `tracker.py`, `stability.py`, `occlusion.py` | T4 | states, optical-flow pose tracking, steadiness gate, voting over reads, covered-cell mask |
| `overlay.py`, `pipeline.py`, `app.py`, `wordlists.py` | T5 | highlight canvas and projection, status bar, per-frame pipeline, window and keys, word lists switched while running |
| `arabic.py`, `data/templates_ar.npz` | B1 | Arabic letters: body and dot separation, two-step classification |
| `path_search.py` | B2 | free-path words: trie and backtracking search |
| `scratch/` | T6 | NumPy-only homography (DLT, RANSAC), warp, NCC, morphology, connected components; not used by the app |
| `config.py`, `types.py` | all | constants and shared data classes |
| `data/templates.npz` | T3 | letter templates, A–Z in 9 fonts, 32×32 |

## Letter templates

`ar_wordsearch/data/templates.npz` (and `templates_ar.npz` for Arabic) is generated once, offline, by `python -m tools.make_templates`. The glyph outlines are read from the Windows TrueType font files by our own parser and rasterizer (`tools/ttf.py`, using only NumPy and `cv2.fillPoly`); no font or text-rendering library is involved. The file is part of the repository, so running the program does not need the fonts. The tests render synthetic sheets with the same parser and therefore need the Windows fonts.

## Tests

```
pip install pytest
python -m pytest -q
```

(or `uv sync` and `uv run pytest -q`). About 615 tests, three minutes. Sheets and camera scenes are synthetic with a known homography (`tests/synth.py`), so corner positions, letters and word positions are checked against exact ground truth.

## Experiments

Run with `python -m experiments.<name>`; output goes to `results/`.

| Script | Output | Question |
|---|---|---|
| `exp_filters` | `filters.csv` | which denoising filter helps reading (PSNR and letter accuracy) |
| `exp_threshold` | `threshold.csv` | thresholding under uneven lighting |
| `exp_confusion` | `confusion.csv`, `confusion_summary.json`, `errors/` | letter accuracy per font and condition, confusion matrix, images of misread cells |
| `exp_limits` | `limits.csv`, `limits_snapshots.csv` | smallest cell size and largest tilt (add `--snapshots data/snapshots` for real captures) |
| `exp_projection` | `projection.csv` | overlay error in pixels: detector, tracker alone, full pipeline |
| `exp_tracking` | `tracking.json` | time per frame and per stage, share of frames with a full detection |
| `exp_examples` | `examples.json`, `examples/*_solved.jpg` | result on the two example sheets |
| `exp_arabic` | `confusion_ar.csv`, `arabic_summary.json`, `arabic_cell_size.csv` | Arabic reader against whole-letter matching and against English; cell size at which dots survive |
| `exp_path_search` | `path_search.json` | time of the free-path search, paths per word |
| `exp_scratch` | `scratch.csv` | from-scratch algorithms (`ar_wordsearch/scratch/`) against OpenCV; answers in `report/t6_answers.md` |
| `exp_snapshots` | `snapshots.json` | reading accuracy on live snapshots (see `data/snapshots/README.md`) |

## Documents

- `report/report.md`: technical report with methods, measurements and limits; `report/report_ar.docx` is the same report in Arabic.
- `AI_LOG.md`: use of AI assistance per task (requested, accepted, rejected).
- `docs/superpowers/plans/2026-12-13-ar-wordsearch-solver.md`: implementation plan.
