# AI Assistance Log

Tool: Claude Code (Claude Fable 5.2 for the first version, Claude Opus 5.5 and 5.6 for later changes). For each task the log lists what was asked, what was kept and what was rejected or corrected. Every team member must be able to explain the kept code without the assistant. Fixes were made test-first: a test was written and seen to fail before the change.

## Planning and setup

- **Asked:** an implementation plan per task, the package skeleton, letter templates without any font library, and synthetic test sheets with known ground truth.
- **Kept:** the plan (`docs/superpowers/plans/`); our own TrueType reader and rasterizer `tools/ttf.py`, which builds `templates.npz` (A–Z, 9 fonts, 32×32); `tests/synth.py` (sheets and camera scenes with an exact homography).
- **Rejected:** rendering the templates with Pillow. The team chose to use no font library at all.

## T1 — Video pipeline and preprocessing

- **Asked:** one source class for camera, video file and image folder; FPS and per-stage timing; keys; preprocessing; the filter and threshold experiments.
- **Kept:** `video.py`, `preprocess.py`, the loop in `app.py`, `exp_filters`, `exp_threshold`, `exp_snapshots`. Later: `--camera-size`, and key `s` also saving the solved view to `data/snapshots/solved/`.
- **Rejected / corrected:**
  - A planned test, "Otsu fails at an illumination gradient of 0.6", was wrong for high-contrast print. It now uses a weak print at a gradient of 0.75.
  - Saving the solved view next to the raw frame was rejected, because the experiments read every image in that folder.

## T2 — Grid detection and perspective transform

- **Asked:** find the frame among convex quadrilaterals (not the largest one), sub-pixel corners, warp, rows and columns from projection profiles, cell map, rejection of frames without a grid.
- **Kept:** `grid_detect.py` and `grid_layout.py`. Corner error is about 0.4 px on synthetic scenes.
- **Rejected / corrected:**
  - Corners from `approxPolyDP` were off by up to 15 px. They are now found by fitting a line to each side and intersecting the lines.
  - Blur and closing before the contour search welded letters to the frame, so both were removed.
  - `cv2.cornerSubPix` did not converge on the thick frame. It was replaced by our own refinement on edge profiles.
  - A binary opening to remove cell lines was replaced by a gray-level closing with 1×L kernels.
  - The score limit was raised from 0.35 to 0.7, because a sheet outline alone scores about 0.6.
- **Open:** in dim light, a single photo can be cut at an inner cell line (13 rows instead of 15). This is reported as a limit.

## T3 — Letter recognition and word search

- **Asked:** a template-matching reader with 3 candidates per cell, a confusion matrix and a second feature for look-alike letters, orientation by word count, exact and tolerant search.
- **Kept:** `templates.py`, `reader.py`, `features.py`, `search.py`, `orientation.py` and `exp_confusion`. Later changes for webcam frames:
  - each stroke is cut at half its own darkness, so hairlines and dots survive;
  - the grid is read with and without light ink, and the read with the larger lead is kept;
  - broken pieces near a letter are joined to it;
  - a rule for the T/I pair.
- **Rejected / corrected:**
  - Binary glyph masks (R read as P) were replaced by gray-level masks.
  - Thresholding each cell on its own (about 80 ms) was replaced by one pass over the whole grid (about 30 ms).
  - The hole rule applied both ways caused 56 new P→F errors. Now only a hole that is seen counts.
  - Telling Q from O by ink in the lower-right corner failed, because the fonts overlap. It was replaced by top-bottom asymmetry.
  - These were tried and dropped:
    - one lower global threshold, which swelled bold letters;
    - the best score per cell;
    - choosing the read by mean score;
    - reading with the sheet's font only.
  - The faint-ink change on its own lowered held-out accuracy from 0.905 to 0.821. This was found by re-running the results and fixed by the two-level read (0.910).
- **Limits:** unseen serif and monospace fonts read 0.74–0.84 of letters correctly; 15 px of motion blur cannot be read.

## T4 — Tracking and robustness

- **Asked:** state machine, pose tracking, smoothing, a gate that reads only still and sharp frames, voting, a check for a replaced sheet, occlusion mask, the limits experiment.
- **Kept:** `state_machine.py`, `tracker.py`, `stability.py`, `occlusion.py` and `exp_limits`. Later: the voter counts first places instead of summing scores, and the read of the periodic check also votes.
- **Rejected / corrected:**
  - Occlusion by gray difference was replaced by per-cell correlation, which ignores lighting.
  - A smoother with a fixed weight lagged behind motion. It now uses an adaptive weight.
  - Optical flow with a shallow pyramid first locked onto the next cell of a sheet moving 18 px per frame. The deep pyramid now goes first.
  - The limits experiment labelled cell sizes wrongly. This was fixed before any number went into the report.
  - An independent review by a second AI agent found two bugs, both fixed:
    - a tracking failure in READ crashed the program (`TypeError`); it now goes back to SEARCH;
    - a hand on the sheet at reading time left cells "covered" for ever; they are now read again once they are readable.

## T5 — AR projection and integration

- **Asked:** highlight canvas and projection, status bar, live pipeline, `--mirror`, reset and debug keys, the projection and tracking experiments.
- **Kept:** `overlay.py`, `pipeline.py`, `app.py`, `exp_projection` and `exp_tracking`. Later: switching word lists, language and free-path mode while the program runs (`wordlists.py`, keys `[` `]` `o` `l` `f`).
- **Rejected / corrected:**
  - Tracking only between the 30-frame checks drifted by up to 16 px. A correction was added every 60 px of corner travel.
  - Blending the whole bounding box took 16 ms. Blending only the highlighted pixels takes under 8 ms.
  - Image folders sent through the live states were replaced by `process_still`.
  - A words file that is not UTF-8, a camera that stops sending frames and a bad `--report` path now give a one-line message and an exit code instead of a traceback.
- **Verified by the team:** live run on en_space at 31 FPS, with full detection in 9.4 % of the frames and all 11 words found.

## T6 — Core algorithms from scratch

- **Kept:** `ar_wordsearch/scratch/`, tests against OpenCV, `exp_scratch` and `report/t6_answers.md`.
- **Rejected / corrected:**
  - A warp with four boolean masks took 113 ms. Zero padding with flat indexing takes 67 ms.
  - Connected components pixel by pixel took about 1 s. Union-find over runs of pixels takes about 16 ms.
- **Note:** the results match OpenCV to rounding, but the code is 6–130 times slower, so the app keeps OpenCV.

## B1 — Arabic letters

- **Kept:** `arabic.py`, the Arabic templates (28 letters, 8 fonts), `exp_arabic` and `report/b1_arabic.md`. Later:
  - letters may overhang their cell;
  - merged dots are counted from their dark cores;
  - specks are ignored.
- **Rejected / corrected:**
  - Counting dots from blob area failed, because the ratio varied tenfold between fonts. It was replaced by shape rules and the share of dot ink.
  - Body-only templates read ب as س, so whole-letter templates were added as a fallback.
  - The count penalty grew with the difference in dots. It is now capped at one step per side.
  - The mark of ك sits at mid-height, so it is stored on either side.
  - The first baseline dropped the dots, which made our reader look better than it is (0.58 vs 0.71). It was fixed to 0.70 vs 0.71: the real gain is on clean images only.

## B2 — Free-path words

- **Kept:** `path_search.py` (trie and backtracking), path drawing with a start mark and an arrowhead, key `n`, `exp_path_search` and `report/b2_free_path.md`.
- **Rejected / corrected:**
  - The search did not stop after 50 paths and hung on a grid of one letter. Words now leave the trie once they reach the cap, and there is a step budget.
  - Tolerant matching is left out on purpose, because it would give chance matches.
  - The `?` of an unreadable cell could match a word that contained `?`.

## Deliverables

- **Kept:**
  - `README.md`, `report/report.md` (shortened to five pages) and `report/report_ar.docx`;
  - the files in `results/`;
  - 26 measured snapshots: 22 in normal light (0.929 of the letters, 200 of 209 words), plus 4 dim-light frames that fail as single photos and are kept in the results.
- **Corrected:** report text that still described old behavior (flow order, Otsu in the detector); old result files were re-run.
- **Snapshots:** git ignores them until they are checked for bystanders. Seven were cropped.
- **Left to the team:** PDF export, demo video, member contributions, choosing which snapshots to commit.
- This log was shortened by Claude Code (Claude Opus 5.5). Nothing of substance was removed: the full version is in the git history.
