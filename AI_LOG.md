# AI Assistance Log

Tool: Claude Code (Claude Fable 5.2). Every entry lists what was requested, what was accepted and what was rejected. Team members must be able to explain all accepted code without the assistant.

## Planning

- **Requested:** read the project description and write an implementation plan split by the tasks T1–T5, T6, B1, B2.
- **Accepted:** `docs/superpowers/plans/2026-12-13-ar-wordsearch-solver.md`.
- **Rejected:** the assistant's proposal to render letter templates with Pillow (offline). Decision by the team: no field-specific library at all, templates are generated from scratch.

## Task 0 — Project setup and test fixtures

- **Requested:** package skeleton, shared dataclasses, command-line parsing, letter templates without any font library, synthetic sheets and scenes with known ground truth for tests.
- **Accepted:**
  - `tools/ttf.py`: own TrueType reader (`cmap` formats 4 and 12, `loca`, `glyf` simple and composite glyphs), quadratic curves flattened to polygons, filled with `cv2.fillPoly`, 4x supersampling.
  - `tools/make_templates.py` → `ar_wordsearch/data/templates.npz` (A–Z, 9 fonts, 32×32).
  - `ar_wordsearch/glyphs.py::fit_glyph` (one normalization recipe for templates and reader).
  - `tests/synth.py`: sheet renderer and pinhole-camera scene with exact homography; ground truth for the two example sheets typed in by reading the images.
- **Rejected / corrected:** first baseline computation in `Font.render` reported a 1 px descent for `H` (off by one from the polygon boundary row); fixed after the test caught it.
- **To verify by the team:** `EXAMPLE_1_ROWS` / `EXAMPLE_2_ROWS` in `tests/synth.py` against the example images.

## T1 — Video pipeline and preprocessing

- **Requested:** one frame-source class for camera / video file / image folder, FPS and per-stage timing, preprocessing primitives, the live loop with keys, and the comparison experiments.
- **Accepted:**
  - `ar_wordsearch/video.py`: `VideoSource`, `FpsMeter` (rolling + median), `StageTimer`.
  - `ar_wordsearch/preprocess.py`: `downscale`, `denoise` (Gaussian / median / bilateral), `binarize` (Otsu / adaptive), `normalize_background`, `clahe`, `sharpness`, `psnr`, and the synthetic degradations (Gaussian noise, salt-and-pepper, motion blur, illumination gradient).
  - `ar_wordsearch/app.py`: loop shell with FPS counter, keys `q`/`Esc`, `Space`, `s`, `d`, flags `--no-display`, `--max-frames`, `--report`.
  - `experiments/exp_filters.py`, `exp_threshold.py`, `exp_snapshots.py` and first results in `results/filters.csv`, `results/threshold.csv`.
- **Rejected / corrected:**
  - Planned test "Otsu fails under an illumination gradient of 0.6" was wrong for a high-contrast sheet: black ink stays darker than shaded paper, so Otsu still works. The test now uses a weaker print (ink ≈ 102, paper ≈ 240) and gradient 0.75, where shaded paper really becomes darker than lit ink.
  - First version of the FPS-meter test mixed one slow interval into the rolling window; window reduced to 3 intervals.
- **Open:** letter-accuracy columns of the experiments stay empty until the reader (T3) exists; the scripts fill them automatically when re-run. Live snapshots must be captured by the team (`data/snapshots/README.md`).

## T2 — Grid detection and perspective transform

- **Requested:** find the grid frame among contour quadrilaterals (not the largest one), order and refine corners to sub-pixel accuracy, warp, infer rows and columns from projection profiles, build the cell map with neighbors, reject frames without a grid.
- **Accepted:**
  - `ar_wordsearch/grid_detect.py`: `find_quad_candidates`, `order_corners`, `score_candidate`, `refine_corners`, `detect_grid`.
  - `ar_wordsearch/grid_layout.py`: `make_layout`, `warp_grid`, `scaled_H_inv`, `rotate_layout`, `remove_long_lines`, `count_lines`, `estimate_grid_size`, `build_layout`, `neighbors`, `build_cell_map`.
  - Measured on 56 synthetic scenes (sizes 8–16, tilt 0–60°, with and without printed cell lines): corner error about 0.4 px and correct row/column count for every case with cells ≥ 18 px; failures only below ~17 px cells combined with 60° tilt, or below ~12 px cells. Both example images: correct corners, 10×10 and 12×12. Detection takes about 15 ms.
- **Rejected / corrected (found by tests and by looking at debug images):**
  - `approxPolyDP` corners alone were off by up to 15 px (it cuts corners). Replaced by fitting a line to the contour points of each side and intersecting the lines.
  - Gaussian blur + morphological closing before contour extraction welded wide letters (`W`) to the frame at 640 px width and bent the contour. Both removed.
  - `cv2.cornerSubPix` did not converge on the frame's inner corner: its window also sees the outer edge of the thick frame. Replaced by our own refinement: sample intensity profiles across each side, take the dark→bright gradient peak with parabola interpolation, robust line fit, intersect.
  - Removing printed cell lines with a binary opening failed because thin lines break up after warping and thresholding. Replaced by a gray-level closing with 1×L kernels, which also catches faint lines.
  - Score threshold raised from 0.35 to 0.7: the sheet outline alone scores about 0.6, real grids 1.2–2.3.
  - A sheet with printed cell lines yields only the frame's outer contour; added `_inset_frame` to move the corners to the inner edge.

## T3 — Letter recognition and word search

- **Requested:** template-matching reader with connected-component glyph extraction, confidence and three candidates per cell; confusion-matrix evaluation and a second feature for look-alike letters; orientation by word count; exact and tolerant 8-direction search; still-image solver.
- **Accepted:**
  - `ar_wordsearch/templates.py` (`load_templates`, `extract_glyphs`, `crop_glyph`, `normalize_glyph`, `smooth`), `reader.py` (`ncc_scores`, `read_cell`, `read_grid`, `letters_of`), `features.py` (`count_holes`, `shape_features`, `decide`, `rerank`), `search.py` (`load_words`, `find_exact`, `find_tolerant`, `solve`), `orientation.py` (`choose_orientation`), `pipeline.py` (`solve_still`).
  - `experiments/exp_confusion.py` and results; both example images are solved completely (8 words found, ROBOT missing, all letters correct).
- **Rejected / corrected (each decided by a measurement, see `report/report.md`):**
  - Binary glyph masks: R was read as P in 30 px cells. Replaced by gray-level masks; later also made unsaturated (0.889 → 0.901 accuracy).
  - Per-cell thresholding and connected components (256 OpenCV calls per grid, about 80 ms). Replaced by one background normalization, one threshold and one component pass for the whole grid (about 30 ms).
  - Lowering the ink threshold to keep thin strokes: accuracy fell to 0.853, reverted.
  - Hole-count rule applied in both directions: created 56 new P→F errors under blur. Restricted to "a seen hole is evidence, a missing hole is not".
  - The planned Q/O feature "ink in the lower-right corner" did not separate the letters over the 9 fonts (ranges overlap); replaced by top-bottom mirror asymmetry.
  - An attempted `cv2.LUT` shortcut and a 256-channel blur call failed on this OpenCV build (channel limit 128); fixed.
  - Planned 30 ms limit for reading a 16×16 grid relaxed to 60 ms in the test: reading takes 27–40 ms and runs only in the READ state.
- **Known limits (reported, not hidden):** fonts without a relative among the templates (monospace, serif) read at 0.74–0.81 in the leave-one-font-out test under blur and noise; motion blur of 15 px makes reading impossible.

## T4 — Tracking and robustness

- **Requested:** explicit state machine; pose tracking between detections; corner smoothing; a gate that allows reading only from still, sharp frames; voting over several reads; detection of a replaced sheet; a per-cell occlusion mask; an experiment for the smallest cell size and largest tilt.
- **Accepted:** `state_machine.py` (`State`, `Signals`, `next_state`), `tracker.py` (`PoseTracker`, `CornerSmoother`, `TrackResult`), `stability.py` (`SteadyGate`, `LetterVoter`, `sheet_changed`), `occlusion.py` (`OcclusionMask`), `experiments/exp_limits.py`, and their tests.
- **Rejected / corrected:**
  - Optical flow with a 3-level pyramid only: lost the sheet when a quarter of the grid was covered (11 of 117 points left). Replaced by shallow-first, deep-second flow after measuring both.
  - Occlusion by mean absolute gray difference (the planned measure): replaced by per-cell correlation before it was built, because the brightness and shadow tests require invariance to lighting.
  - Corner smoother with a fixed weight and an 8 px snap (planned): a fixed weight strong enough to halve jitter lags several pixels behind slow motion. Replaced by an adaptive weight.
  - First version of the limits experiment labelled cell sizes wrongly (the scene scale is not pixels per sheet pixel) and compared words against an empty ground truth. Both found by checking the output (100 % letters but "1/9 words"; measured cell 13 px in a row labelled 24) and fixed before any number went into the report.
- **Not done here:** `experiments/exp_tracking.py` needs the live pipeline and is written with T5.4.

## T5 — AR projection and integration

- **Requested:** highlight canvas and its projection onto the frame, status bar, the live per-frame pipeline over the five states, application integration (`--mirror`, reset key, report), projection and tracking experiments.
- **Accepted:** `overlay.py` (`render_canvas`, `CanvasCache`, `mask_occluded`, `project_overlay`, `reprojection_error`, `draw_status_bar`), `pipeline.py` (`Pipeline.process`, `process_still`, `reset`), final `app.py`, `experiments/exp_tracking.py`, `experiments/exp_projection.py`, tests.
- **Rejected / corrected:**
  - Tracker order "shallow optical flow first" (written in T4): on a sheet moving 18 px per frame it locked onto the neighbouring grid cell and reported a valid pose 180 px away from the sheet. Found by the "sheet slides out of view" pipeline test, which never reached LOST. Order reversed (deep first, shallow only when the deep one fails), regression test added.
  - Bare optical-flow tracking between the 30-frame checks: the projection experiment showed up to 9 px (once 16 px) of drift after a large rotation. Added a drift correction triggered by distance travelled (one detection per 60 px of corner travel, at most every 6 frames).
  - Blending the overlay over the whole bounding rectangle: 16 ms. Restricted to highlighted pixels: under 8 ms.
  - A test of mine expected a crossing cell to keep the first word's color; the later word is drawn over it. The test was wrong and was changed to check only cells that belong to one word.
  - The image-folder source cannot go through the live states (each image is unrelated to the previous one); added `process_still`.
- **Not verified by AI:** the live camera run. The command, keys and FPS on a real webcam are for the team to check.

## Deliverables — README, report, results

- **Requested:** final `README.md` (install, run, options, keys, module map, tests, experiments, how the templates were made), the technical report assembled from the per-task notes, and a results file for the example sheets.
- **Accepted:** `README.md`, `report/report.md` (sections 1–10), `experiments/exp_examples.py` with `results/examples.json` and the two output images in `results/examples/`.
- **Rejected / corrected:**
  - The T4 report notes still described the optical-flow order "shallow first", which T5 had reversed; the report now describes the final order.
  - A first draft of the T2 section said "Otsu threshold" for the detector; the code uses an adaptive threshold. Corrected after checking `detect_grid`.
- **Left to the team (cannot be done by the assistant):** live-camera measurements (FPS, snapshots with ground truth, live limits), the demonstration video, the member-contributions section and the PDF export of the report. The report lists these in section 8 and does not claim values for them.

## T6 — Core vision algorithms from scratch

- **Requested:** NumPy-only versions of homography estimation (normalized DLT, RANSAC), perspective warp with bilinear interpolation, normalized cross-correlation, morphology and connected components; tests against OpenCV on project images; a comparison experiment and written answers.
- **Accepted:** `ar_wordsearch/scratch/` (`homography.py`, `warp.py`, `ncc.py`, `morphology.py`, `components.py`), `tests/test_scratch_*.py`, `tests/scratch_data.py`, `experiments/exp_scratch.py` → `results/scratch.csv`, `report/t6_answers.md`.
- **Rejected / corrected:**
  - First warp version masked out-of-image neighbors with four boolean arrays: 113 ms for 768×768, too close to the 100 ms limit. Replaced by padding the input with one ring of zeros and flat indexing: 67 ms, same output.
  - Connected components pixel by pixel in Python would take about a second per warp. The two-pass union-find algorithm is applied to runs of pixels instead (same algorithm, about 16 ms).
- **Honest note:** the results match OpenCV to rounding, but the code is 6–130 times slower, so the application keeps using OpenCV.

## B1 — Arabic letters

- **Requested:** Arabic templates without a font library, separation of body and dots, two-step classification, `--lang ar`, and a comparison with the English reader.
- **Accepted:** `ar_wordsearch/arabic.py` (`extract_arabic`, `split_body_dots`, `read_cell_arabic`, `read_grid_arabic`, `normalize_word`, `load_arabic_templates`), Arabic part of `tools/make_templates.py` → `ar_wordsearch/data/templates_ar.npz` (28 letters, 8 fonts), dispatch in `reader.read_grid`, Arabic words in the status bar (`overlay._word_strip`), `tools/make_arabic_sheet.py` → `data/examples_ar/`, `experiments/exp_arabic.py`, `tests/test_arabic.py`, `report/b1_arabic.md`.
- **Rejected / corrected:**
  - Counting dots from blob area in units of the stroke width (first idea): measured over 11 fonts the ratio varied by a factor of ten. Replaced by shape rules (number of marks, width/height, convexity) plus the amount of dot ink relative to the body.
  - Body-only templates alone: in 33 px cells the dots fuse with the body, and ب was read as س (15 errors on a 100-cell sheet). Added whole-letter templates as a fallback (0 errors on the same sheet).
  - A count penalty proportional to the difference in dots made a blurred three-dot blob (counted as 1) closer to ت than to ث. The count now adds at most one step per side and the ink amount separates these cases.
  - The mark inside ك lies at mid-height and was assigned to different sides in template and image (ك read as ز). ك is stored with the mark on either side.
  - First baseline in the experiment (whole-letter matching through the English glyph extraction) discarded the dots as noise and made the two-step reader look far better than it is (0.58 against 0.71). The baseline now keeps the dots (0.70 against 0.71); the honest gain is on clean images only.
  - A patch script of mine emptied `tools/make_templates.py` when it failed half-way; the file was restored from the last commit and the change applied again. `templates.npz` (English) was rebuilt and is unchanged.
- **Known limits:** see `report/b1_arabic.md`. Not verified with a printed Arabic sheet and a camera.

## B2 — Free-path words

- **Requested:** search for words that bend at every letter (trie + backtracking), several paths per word with a key to step through them, drawing of a path with start marker and arrowhead, a test sheet, `--free-path`.
- **Accepted:** `ar_wordsearch/path_search.py` (`Trie`, `find_paths`, `solve_paths`), `overlay.render_canvas_paths`, `CanvasCache.get_paths`, `Pipeline(free_path=True)` with `alternatives` and `next_alternative`, key `n`, `solver` argument of `solve_still` and `choose_orientation`, `tools/make_path_sheet.py` → `data/examples_path/`, `experiments/exp_path_search.py`, `tests/test_path_search.py`, `report/b2_free_path.md`.
- **Rejected / corrected:**
  - First `find_paths` stopped recording at 50 paths per word but went on searching. The timing experiment's worst case (a grid of one letter) did not finish in two minutes. Fixed by removing a capped word from the trie and by a step budget; regression tests written first and seen to hang on the old code.
  - A test of mine compared the ink area of the arrowhead cell with a cell the line crosses fully; the areas are about equal (483 against 480 px). The test now compares widths, which is what "arrowhead" means.
  - Tolerant matching (2nd and 3rd letter candidates) was left out of free-path mode on purpose: with free paths it would produce chance matches.
- **Known limits:** chance matches of short words in random letters (see `report/b2_free_path.md`). Not verified with a camera.

## Final review of the whole branch

- **Requested:** an independent review of all commits by a second AI agent that had not seen the work, then fixes.
- **Accepted (each fix has a test that failed first):**
  - Crash: when tracking failed during READ the state went to LOST and from there to TRACK with nothing read (`TypeError` in `_track`). READ now falls back to SEARCH.
  - Stale result: a hand on the sheet while it was read became part of the occlusion reference; after it left, those cells stayed "covered" with wrong letters for ever. The periodic check now reads again when most "covered" cells are clearly readable.
  - A words file that is not UTF-8 ended in a traceback; now one line and exit code 2.
  - A camera that stops delivering frames ended silently with code 0; now a message and exit code 3.
  - Free-path search matched the `?` of an unreadable cell when a word contained `?`.
  - Report corrections: timings in `t6_answers.md` brought in line with `results/scratch.csv`; the 13 px limit stated as word-level with the letter-level limit (16 px) beside it; a caveat on the shape-feature gain; the Otsu / adaptive comparison added; test count in the README.
- **Not changed (decisions for the team):** version floors in `requirements.txt`; requesting MJPG from the camera (cannot be tested without one); the deliverables only people can produce (PDF, video, snapshots, contributions).

## Switching word lists and language while running

Tool for this entry: Claude Code (Claude Opus 5.5).

- **Requested:** change the words file and the sheet language from the running window instead of restarting with another `--words`; the plan was reviewed and approved by the team before any code.
- **Accepted:**
  - `ar_wordsearch/wordlists.py`: `read_list` (one-line errors), `discover` (files and folders: top-level `*.txt` plus every `words.txt` below, so `solution/answers.txt` is left out), `script_of`, `WordLists` (start, step with wrap-around and skipping of unreadable lists, load of any file, reload when the file is saved with other words).
  - `Pipeline.set_words`, `set_templates`, `set_free_path` (each starts a new search of the sheet) and `Pipeline.label` for the status bar.
  - `overlay.draw_status_bar(label=...)`, `overlay.draw_notice` (made smaller when the text is too wide).
  - `app.Controls` with keys `]` `[` `o` (tkinter file dialog) `l` `f`, auto-reload of the words file, `--words` repeatable and accepting folders, `--lang auto` as the new default, report fields `words_file`, `lang`, `free_path`.
  - Tests first: `tests/test_wordlists.py`, new tests in `test_pipeline_live.py`, `test_overlay.py`, `test_app_shell.py`.
- **Rejected / corrected:**
  - The first test for switching free-path mode expected `alternatives` to be empty in straight mode; it counts occurrences in both modes. The test now uses a bent word that only free-path mode finds.
  - The status-bar loop reused the name `label` for the chip text and overwrote the new parameter (`UnboundLocalError`); the loop variable was renamed.
  - The first test for long notices passed before the change (the text still fitted at the normal size), and the first image-folder test passed without the re-solve (the next image held the same word). Both were made stricter and seen to fail first.
  - Key `n` on an image folder solved the image again but the next image replaced it at once; the solved image is now shown again (same mechanism as for a new list).
- **Known limits:** the file dialog is replaced by a stub in the tests and was not tried by hand. Not verified with a camera.

## One folder for the basic example sheets

Tool for this entry: Claude Code (Claude Opus 5.5).

- **Requested:** gather the example sheets that were outside `data/examples_more/` into one folder, `data/examples_essential/`.
- **Accepted:**
  - `data/examples/`, `data/examples_ar/` and `data/examples_path/` moved (git history kept) to `data/examples_essential/{en_example_1, en_example_2_photo, ar_example, path_example}/`, one folder per sheet with `sheet.png` or `photo.jpg`, its `words.txt` and, for the two sheets of `Examples.zip`, `solution/`. The same layout as `data/examples_more/`, so `--words data/examples_essential` gives the four lists and `--source <folder>` solves only that sheet.
  - Paths in one place: `EXAMPLE_1_IMAGE`, `EXAMPLE_2_IMAGE`, `EXAMPLE_WORDS_FILE` in `tests/synth.py`; `tests/helpers.example_image_folder` rebuilds the old four-image folder for the image-folder tests.
  - `experiments/exp_examples.py`, `exp_snapshots.py`, `tools/make_arabic_sheet.py`, `tools/make_path_sheet.py`, README, `data/snapshots/README.md` and the reports updated. `docs/superpowers/plans/` and the older entries of this log keep the old paths as a record.
- **Checked:** `exp_examples` run into a scratch folder gives exactly the committed `results/examples.json`; both sheet generators, run into a scratch folder, write the same sheets and lists as the moved files.

## Faint strokes and dots in webcam frames (ar_food, en_space)

Tool for this entry: Claude Code (Claude Opus 5.5).

- **Requested:** find out why the `ar_food` and `en_space` sheets of `data/examples_more/` are not fully solved through the webcam; the team supplied `--report` files and nine snapshots (`s` key), then approved the fix on a new branch.
- **Found:** the grid was found at the right size in all nine frames; the letters were the problem (ar_food 66–72 of 144 cells wrong, en_space 74–95 of 225). At 31–46 px per cell the webcam blurs thin features to a light gray: the dots of Tahoma Bold and the hairlines and serifs of Times Bold come out at 0.3–0.48 of the ink darkness, below the single ink threshold (0.5). Dotless sibling letters were read (ض→ص, ج→ح, ذ→د) and partial Latin ones (L→I, E→F, T→I). Wide Tahoma letters reaching over a bent cell border were dropped, and the gray-level mask weighed light strokes too low. The two report files ended in SEARCH and held no reads, so they did not help.
- **Accepted:**
  - `templates.segment`: every stroke is cut at half its own darkness (half the darkest pixel within 0.03 cell), between 0.15 and the old 0.5; a light piece counts only if it is 0.2 dark somewhere. Thick strokes keep the old cut. Light levels stay 3–4 deviations above the sensor noise, which the live pipeline passes in (`FrameAverager.residual_noise` through `read_grid(noise=...)`). Light marks on the paper (a highlighter band over a solved word) keep only their dark core. Also returns the core image (the old threshold). 8-bit OpenCV operations so that `read_grid` stays within its 60 ms.
  - `templates.soft_mask(radius=...)`: Latin letters weigh each pixel against the darkest letter pixel within 0.12 cell, so a light hairline counts as much as a stem.
  - `arabic.extract_arabic`: a letter may reach 0.12 cell over its border (membership by the centre of each piece, nothing touching the image border); dots merged into one light blob are counted from their dark cores (ش).
  - Tests first: unit tests for light strokes, sensor noise, highlighter bands and the even mask; Tahoma dots through a simulated webcam; a wide letter over its border; whole ar_food (Tahoma) and en_space (Times, grid lines) sheets through a simulated webcam (`tests/synth.webcam_view`); the nine snapshots as regression tests (`tests/test_snapshots.py`, truth in their `.json`, with a `"words"` key for the reader).
- **Rejected / corrected:**
  - One lower global threshold (and hysteresis) swelled bold Arial: G read as O, the dots of ت merged, the counter of ع closed.
  - Overhang tolerance for Latin letters let pieces of grid lines in; bridging light pieces to strokes helped en_space but hurt Arial at small sizes.
  - The first version estimated the noise from the paper pixels of one frame: on the en_space frames that is paper texture, and the levels rose so far that en_space fell from 0.84 to 0.72. The noise now comes from the frame-to-frame measurement of the live pipeline only.
  - The light levels turned the highlighter bands of the solution images into ink (4 and 1 of 9 words). Three attempts to find the bands (opening the light ink alone, closing it first, the share of light pixels near dark strokes) either left pieces between the letters or merged Times hairlines into "bands" (en_space back to 0.66). The kept rule: an area of everything at least faintly dark, wider than a disk of 0.12 cell, is a mark when a fifth of it is light ink; thick strokes are wide too but their soft edges are not ink.
- **Measured:** snapshots (`experiments/exp_snapshots.py`) 0.577 → 0.862 of the letters; ar_food 0.50–0.54 → 0.81–0.96 per frame, en_space 0.58–0.67 → 0.76–0.89; of the words on the sheets, 50 of 55 (ar_food) and 19 of 44 (en_space) are found or marked uncertain from a single frame. Simulated sheets: ar_food at 40 px 93 → 8 cells wrong, en_space at 32 px 43 → 6.
- **Known limits:** en_space at 31 px per cell with glare stays near 0.8 of the letters (frame 124032 is very soft); hold the sheet closer and flat. Small losses at the smallest cells (ar_animals at 26 px 7 → 13 errors, path_sports at 24 px 0 → 4, en_animals at 20 px 10 → 12), and a lone Times D at 32 px with blur 1.0 reads as O. Not tried with the live camera after the change.

## Votes over time and a larger camera frame (ar_food, en_space)

Tool for this entry: Claude Code (Claude Opus 5.5).

- **Requested:** ar_food and en_space are now found except for one word that is missing or marked uncertain; look for further ways to improve them.
- **Found:**
  - The missing word is the one each list holds on purpose that is not on the sheet (بطيخ, UNICORN; see `tools/make_more_examples.py`).
  - On the snapshots, en_space reads almost every cell below the 0.90 confidence; the words that fail need three or more letters corrected, more than the tolerant search allows. Loosening the search is not an option: it already accepts some three-letter Arabic words of other lists as "uncertain" (بحر, جبل, صقر).
  - The voter lost information: a read keeps only its three best letters, and a frame that loses a dot (ذ read as د) often does not list the true letter at all, so summed scores favored the simpler letter even when most frames saw the dot.
  - The five votes of the READ state come from back-to-back frames (each the mean of the last four), so they share their errors.
- **Accepted:**
  - `LetterVoter`: per cell, the letter read first most often wins, ties go to the higher summed score; reads are counted per cell and covered cells can be left out. On every subset of the snapshots of a sheet: ar_food 12.3 → 8.0 wrong cells, words found 219 → 239 (uncertain 63 → 43); en_space 22.9 → 20.0, found 55 → 64; fewer words of other lists accepted (51 → 43). All frames together: ar_food 11 → 3 wrong cells, en_space 21 → 13.
  - While tracking, the read of the periodic check (every `VERIFY_EVERY` frames) also votes when the frame is steady, leaving out covered cells; the words are searched again when a letter changes (`stats["updates"]`). A sheet solved from a still image starts a new search when live frames follow (it crashed before: no occlusion reference).
  - `--camera-size WxH`: asks the camera for a larger frame and keeps it whole (frames were cut to 1280 px). In the simulation en_space reads 6 letters wrong at 32 px per cell and none at 40 px. A tracking frame at 1920x1080 took 22 ms against 13 ms at 1280x720.
  - Tests first: voter (majority over summed scores, skipped cells), reads while tracking correcting a letter misread at first, still image then live frames, camera size passed and reported.
- **Rejected:** reading with the sheet's font only (en_space 7–13 letters worse per frame: the other fonts stand in for blurred shapes); stronger smoothing of glyphs and templates (no change within ±0.005); scoring every placement of a word by its summed score gaps (single frames do not separate placed words from words of other lists).
- **Known limits:** ت and ث (two or three blurred dots) stay hard to tell apart; Times letters at 31 px per cell lose thin strokes (T read as J or I, L as I, E as F). `--camera-size` was not tried with a camera: a webcam may give 1920x1080 only at a low frame rate.

## Broken letter pieces, the T/I pair and specks between dots; snapshots out of the repository

Tool for this entry: Claude Code (Claude Opus 5.5).

- **Requested:** check three new webcam snapshots (two of en_space, one of ar_food, sharper than the first nine); put `data/snapshots/` in `.gitignore` and take the committed snapshots out of the history of the branch (not pushed yet).
- **Found:**
  - A sharpening webcam draws a light seam where a thin stroke meets a dark one. The bar of a Times T falls apart from its stem into two pieces, each under the 1.5 % noise limit, so the letter was the stem alone (read I or J); the same loses the foot of L and the arms of E. Pieces of cell lines inside a cell, on the other hand, were joined to the letter when large enough.
  - A T whose bar comes out light still scores close to I; the shape rerank had no rule for that pair.
  - ت read as ث with high confidence: its two dots merge into one blob, and a dark speck of two pixels beside the blob's dark core counted as a second core ("a merged pair plus a third dot").
- **Accepted:**
  - `extract_glyphs`: a cell's letter is its largest component plus every piece of the same cell within `GLYPH_JOIN_GAP` (0.12 of the cell) of it and at least `GLYPH_JOIN_MIN_AREA` (0.003); ink farther away is left out (replaces `GLYPH_JOIN_RATIO`). The gap was swept from 0.03 to 0.25 on the snapshots; 0.12–0.15 is best.
  - Rerank rule for T/I: T when `foot_ratio` < `aspect` (template fonts: T at most −0.21, I at least +0.29; snapshots: T at most −0.20, I at least +0.22).
  - `extract_arabic`: dark cores under `ARABIC_DOT_CORE_MIN_AREA` (3 px of a 64 px cell) are specks, not dots. 6 px (the smallest mark) was too much: a merged ش through a simulated webcam has a 5 px dot core.
  - Tests first: a T whose bar is cut off by seams, a cell-line piece away from the letter, a speck across the cell line, the T/I pair in every template font, a merged pair of dots with a speck.
  - Snapshots: `data/snapshots/*` is in `.gitignore` (its README stays); `tests/test_snapshots.py` is skipped where there are none and its floors are raised (ar_food 0.88 letters, en_space 0.88 letters and 0.6 of the words). The images and their `.json` were removed from the branch commits that added them (`git filter-branch`, also on `exp/pillow-fonts`, which shares them); they stay on disk.
- **Measured:** single snapshots, letters / words found of 66: en_space 0.856 → 0.915, 23 → 50; ar_food 0.906 → 0.912, 52 → 56. Voting over every subset of the snapshots of a sheet: en_space 20.0 → 5.8 wrong cells; ar_food words missing 29 → 1. All frames together: both sheets find every word on the sheet (only the word left off on purpose is missing). `experiments/exp_snapshots.py` over the twelve: 0.862 → 0.914. Simulated sheets: unchanged except ar_food at 32 px (14 → 12 wrong letters).
- **Known limits:** in the blurriest frames the thin right arm of a Times Y disappears entirely (read V or X); G/C stays close.

## Letter accuracy under blur; snapshot experiments; results brought up to date

Tool for this entry: Claude Code (Claude Opus 5.6).

- **Requested:** compare the project with the assignment; then fix the two snapshot scripts and recover the letter accuracy that had been lost, without hurting the webcam results.
- **Found:** the results in `results/` were older than the reader. Re-run, held-out letter accuracy was 0.821, not 0.905. The commit before "read faint dots and hairlines" still gave 0.905. Switching its parts off one at a time showed the lower ink threshold as the cause: it takes the spread of a blurred stroke for ink.
- **Accepted:**
  - `reader.read_grid` reads the grid with and without light ink and keeps the read with the larger mean lead of the best letter over the runner-up (`reader.lead`); the same for Arabic. In the read without light ink the strokes keep their shading (no even weighting).
  - `templates.flatten` is shared by both reads, shape features are measured only for the read that is kept, and pieces are joined only where there are loose ones: a 16×16 grid is read in about 55 ms (limit in the tests: 60 ms).
  - `exp_limits --snapshots` took the path of a words file for a list of letters and always used the English reader; `exp_snapshots` stopped before saving on a console without Arabic. `exp_projection` runs one process per rotation. The whole-letter baseline of `exp_arabic` reads at both ink levels too, so that the comparison stays fair.
  - Results and reports updated. Tests first: blurred sheets, the lead, both scripts.
- **Rejected:** taking the better score per cell (webcam letters 0.904 → 0.867); choosing per grid by mean score instead of lead (0.862); a fixed bonus for light ink (trades one case for the other); joining only large pieces in the read without light ink (better on salt-and-pepper noise, worse under blur).
- **Measured:** held-out letters 0.821 → 0.910; webcam snapshots unchanged at 0.914; smallest cell with all words right 16 → 14 px.
- **Known limits:** the five filter scenes at 7 px motion blur reach 0.725 (0.851 before the faint-stroke change): 16×16 Calibri at small cells is still read worse. A read costs about twice as much as before.
- **Afterwards:** the team ran it live on en_space (`results/live_en_space.json`): 31 FPS, full detection in 9.4 % of the frames, all 11 words. `--report` with a folder or a missing folder crashed at exit and lost the run; it is now refused at start (tests first).

## Snapshots with the solved view

Tool for this entry: Claude Code (Claude Opus 5.6).

- **Requested:** key `s` should also record the solved picture, not only the raw frame.
- **Accepted:** `save_snapshot` also writes the picture on screen to `data/snapshots/solved/` under the same name, and the console says the state and how many words were placed. Tests first.
- **Rejected:** saving it next to the raw frame: the experiments read every image in that folder.

## Report update and Arabic version; more snapshots measured

Tool for this entry: Claude Code (Claude Opus 5.6).

- **Requested:** update the report, make an Arabic version as a Word file, and leave the member names empty.
- **Accepted:** `report/report.md` shortened to fit five pages, with the new snapshots, the optional tasks and a contribution table; `report/report_ar.docx` translated from it. `exp_snapshots` solves free-path sheets with the free-path search and groups the accuracy by `condition`.
- **Measured:** 22 snapshots in normal light: 0.929 of the letters, 200 of 209 words, no absent word reported.
- **Found, not fixed:** in four photos in dim light the detector takes an inner cell line of the 15×15 sheet for the frame (13 rows or columns), so solving a single photo fails although the live program solved the sheet. Reported as a limit.
- **Rejected:** leaving the dim photos out of the results.

## Snapshots without bystanders

Tool for this entry: Claude Code (Claude Opus 5.6).

- **Requested:** crop other people out of the snapshots; the team chooses which ones to commit.
- **Accepted:** seven frames cropped and solved again. Snapshots stay ignored by git until added by hand.
- **Measured:** after cropping, letters 0.929 as before (2894 instead of 2893 of 3114), words unchanged at 200 of 209.

## Grid detection with light from one side

Tool for this entry: Claude Code (Claude Opus 5.6).

- **Requested:** fix the detection in dim light.
- **Found:** the frame itself was detected correctly. `_inset_frame`, which moves the corners past the frame line, used one threshold for the whole sheet; with light from one side the darker strip of paper counted as frame and two rows or columns were cut off. The earlier explanation (an inner cell line taken for the frame) was wrong.
- **Accepted:** `_inset_frame` evens out the light before the threshold, as the scoring already did. Test first (a sheet lit from four sides).
- **Measured:** grid size right in 26 of 26 snapshots (22 before); letters in the four dark ones 0 → 0.909; synthetic gradient 0.9: 0.40 → 1.000; time per detection unchanged. In normal light one word fewer is placed (199 instead of 200 of 209) and the letters stay at 0.929.
