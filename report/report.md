# Real-Time AR Word Search Solver — Technical Report

Damascus University, Faculty of Informatics Engineering, Department of Artificial Intelligence. Computer Vision course, final project.

**Team members:** 

**Date:** 

The measurements were produced by the scripts in `experiments/` or by the program's own `--report` option, and are stored in `results/`. The one exception is the live dark-room result in section 8, which was read from the screen. Values marked *synthetic* come from rendered sheets placed in a 1280×720 scene with a known homography; real-camera results are in section 8.

## 1. System overview

The program takes a camera, a video file or a folder of images, and a word list. It uses only OpenCV and NumPy and no learned model, and starts with one command: `python -m ar_wordsearch --source 0 --words words.txt`. Each frame goes through one of five states:

| State | Work done in the frame | Leaves when |
|---|---|---|
| SEARCH | full grid detection | a grid is found |
| LOCK | optical-flow tracking, steadiness and sharpness check | 5 still, sharp frames in a row |
| READ | one letter read per frame | 5 reads voted, words searched |
| TRACK | optical-flow pose, occlusion mask, overlay | tracking fails or another sheet appears |
| LOST | tracker retry, then detection | sheet found again, or 10 frames passed |

Detection and reading run only on state changes and on a periodic check, so most frames cost one optical-flow update and one overlay warp. The code has 627 unit tests; the sheets and camera scenes in them are synthetic, with known ground truth.

![Live output in a dark room, sheet lit from one side](../results/examples/live_dim_solved.jpg)

## 2. T1 — Video and preprocessing

Five *synthetic* scenes (grids 8–16, tilt 0–32°, cells about 30 px). Each cell shows PSNR in dB / letter accuracy after the filter.

| Degradation | No filter | Gaussian 5×5 | Median 5 | Bilateral |
|---|---|---|---|---|
| Gaussian noise σ=10 | 28.5 / 1.000 | 28.0 / 0.973 | 26.5 / 0.855 | 34.0 / 0.996 |
| Gaussian noise σ=20 | 22.6 / 0.999 | 26.9 / 0.977 | 25.9 / 0.839 | 30.0 / 0.995 |
| Salt-and-pepper 5 % | 18.1 / 0.884 | 25.3 / 0.955 | 26.5 / 0.848 | 19.3 / 0.872 |
| Motion blur 7 px | 24.2 / 0.725 | 23.6 / 0.667 | 23.5 / 0.525 | 24.0 / 0.703 |
| Motion blur 15 px | 21.0 / 0.022 | 20.8 / 0.053 | 20.8 / 0.037 | 20.9 / 0.056 |

- **Better PSNR is not better reading.** The median filter has the best PSNR on salt-and-pepper noise but lowers accuracy to 0.85, because it erases strokes 2–3 px wide.
- **No denoising filter is applied.** Against sensor noise, the usual webcam case, none reads better than the unfiltered image. The filters cost 0.1–5 ms.
- **No filter repairs motion blur**, so blurred frames must not be read (section 5).
- **Lighting.** The background is estimated by a large gray-level closing and divided out. Accuracy stays at 1.000 up to an illumination gradient of 0.9, where the dark side keeps 10 % of the light.
- **Thresholds** (overlap with the true ink at gradient 0 / 0.6 / 0.9): Otsu 1.00 / 0.87 / 0.83 in 0.4 ms; adaptive 0.93 / 0.91 / 0.89 in 4 ms; CLAHE then Otsu 0.96 / 0.95 / 0.93 in 1 ms. The detector uses the adaptive threshold, which survives shadows, on a small copy; the reader uses the normalized image.

## 3. T2 — Grid detection and perspective transform

1. **Candidates.** Adaptive threshold on a 640 px wide copy, then all convex four-sided contours. Corners are intersections of lines fitted to the sides; `approxPolyDP` alone was off by up to 15 px.
2. **Choice.** The paper outline is also a quadrilateral, so size does not decide. Each candidate is warped to a square and its ink profile is cut into n = 8..16 equal periods. A real grid scores 1.2–2.3 on the contrast between period middles and boundaries, a paper outline about 0.6; the limit is 0.7. The best n per axis gives rows and columns.
3. **Sub-pixel corners.** The inner edge of the frame is located on intensity profiles at full resolution and fitted with a robust line. Uneven light is removed first: before that, a dark strip of paper could be taken for the frame and two rows or columns were cut off. `cv2.cornerSubPix` did not converge, because its window also sees the outer edge of the thick frame.
4. **Corner order and warp.** The corners are always listed clockwise, starting from the top-left one in the image, so the order does not depend on the contour; which side of the sheet is up is decided later by the word search (section 4). The grid is warped to 64 px per cell; the homography and its inverse are kept, with a map of cell centers and neighbors.

*Synthetic*: mean corner error 0.37 px over 35 poses (7 rotations × 5 tilts up to 60°), worst 2.03 px, all others at most 0.38 px. One detection takes 23–27 ms. Frames without a grid, a page of framed text and a grid with a corner outside the image are rejected.

## 4. T3 — Letter reading and word search

**Reader.** Connected components separate the letters from the normalized warp. Each is scaled to 32×32 and compared by normalized cross-correlation (NCC) with 26 letters in 9 fonts; the three best letters are kept per cell. The templates were rendered offline by our own TrueType reader (`tools/ttf.py`).

**Two ink levels.** A webcam shows hairlines at a third of the darkness of thick strokes. A low threshold keeps them but closes gaps in blurred letters: alone, it lowered held-out accuracy under blur and noise from 0.89 to 0.74. The grid is therefore read at both levels, and the read whose best letters lead their runners-up by the larger mean margin is kept.

**Evaluation** (*synthetic*; each font is read with the templates of the other eight; 10 530 cells of 20–30 px):

| | NCC only | NCC + shape features |
|---|---|---|
| All conditions | 0.902 | 0.910 |
| Clean, tilt 0° / 25° / 45° | 0.982 / 0.979 / 0.972 | 0.985 / 0.981 / 0.974 |
| Blur + noise, tilt 0° / 45° | 0.932 / 0.847 | 0.934 / 0.862 |
| Motion blur + noise, tilt 0° / 45° | 0.856 / 0.785 | 0.874 / 0.794 |

The feature thresholds were set by looking at all nine fonts, so the gain of 0.008 is not a clean held-out result. By held-out font, accuracy ranges from 0.990 (Verdana, Tahoma) to 0.840 (Times), 0.812 (Consolas) and 0.739 (Courier): a serif or monospace font with no relative among the templates reads worse. Both course examples are read without error (100/100 and 144/144 letters).

**Five analyzed errors** (images in `results/errors/`, matrix in `results/confusion.csv`):

1. **D read as O** (88 cases, 38 after the fix). Blur rounds the left corners. Added feature: straightness of the left edge.
2. **Q read as O** (33 → 1), but **O read as Q** (27 → 38). Added feature: top-bottom asymmetry. It finds the tail of Q, but noise makes some O look asymmetric.
3. **K as X, M as H, T as Y** (54, 45, 29). Almost all in Consolas and Courier: missing font coverage.
4. **E, Z, J, L read as I** (98). Under motion blur the slab-serif I matches any letter with bars and a vertical mass. The true letter is usually the 2nd or 3rd candidate.
5. **P read as F** (56 new errors from our own rule, now 20). Small holes fill in under blur, so a seen hole is evidence and a missing hole is not.

**Search.** Exact search in 8 directions first. If a word is not found, up to two uncertain cells (one for words of up to four letters) may take their 2nd or 3rd candidate, and the word is shown as "uncertain". A word with no placement is reported missing. All four rotations are solved and the one with the most words is kept. A word that occurs several times is marked at every place, crossing words may share cells, and a palindrome, which reads both ways over the same cells, is counted once.

## 5. T4 — Tracking and robustness

- **Pose.** Corner features are followed with pyramidal Lucas-Kanade optical flow (forward-backward check), and a homography is fitted with RANSAC. Points on a hand are rejected as outliers.
- **When to read.** After 5 consecutive frames with corner motion under 2 px and sharpness above 60 % of the best seen. Five reads are combined by majority per cell; the periodic check adds further votes. The words are searched again only when a letter changes.
- **Another sheet.** The periodic check compares a fresh read with the stored letters. If more than 30 % of the visible, confidently read cells differ, the sheet was replaced and the program starts again from SEARCH.
- **Covered cells.** Each cell is correlated with its appearance at reading time. A shadow flags under 5 % of the cells; a hand-colored blob over 25 % of the grid flags exactly those cells, and they are cut out of the overlay.

**Limits of the still-image solver** (*synthetic*, 3 sheets × 3 fonts, 9 words each):

| Cell size (frontal) | 40–16 px | 14 px | 13 px | 12 px | 11 px | 10 px | 9 px |
|---|---|---|---|---|---|---|---|
| Grid found (of 3) | 3 | 3 | 3 | 2 | 3 | 3 | 1 |
| Words right (of 27) | 27 | 27 | 24 | 18 | 26 | 26 | 0 |

| Tilt (cell 30 px before tilt) | 0–60° | 65° | 70° | 75° |
|---|---|---|---|---|
| Grid found (of 3) | 3 | 3 | 3 | 2 |
| Words right (of 27) | 27 | 27 | 26 | 9 |

The smallest cell with every word right is **14 px** (every single letter: **16 px**); the largest tilt is **65°**.

## 6. T5 — AR projection and integration

Highlights are drawn once on a flat canvas, one color per word, warped into the frame with the current homography and blended at 45 %. Corners are smoothed over time with an adaptive weight. The status bar shows the found count, every word, the state and FPS. The option `--mirror` corrects cameras that deliver a mirror image, key `d` shows a debug view (tracked points, letters with confidence, time per stage) and key `r` resets the search.

| Projection error at the grid corners (*synthetic*, px) | Mean | Worst pose |
|---|---|---|
| Fresh detection | 0.37 | 2.03 |
| Optical-flow tracker alone, after a 30-frame sweep | 5.50 | 16.52 |
| Full pipeline, end of the same sweep (34 of 35 poses) | 0.60 | 2.03 |
| Full pipeline, worst frame during the sweep | 2.31 | 4.98 |

The tracker alone drifts, so the pipeline corrects the pose with one detection whenever the corners have moved 60 px, and every 30 frames otherwise. In one sweep (270° rotation, 60° tilt, 9° per frame) it lost the sheet and had to search again.

| Speed (*synthetic* 240-frame videos, processing only) | Median | 95th percentile | Median FPS | Frames with full detection |
|---|---|---|---|---|
| Static, 10×10 | 15.8 ms | 42.8 ms | 63 | 4 % |
| Moving, 10×10 | 13.6 ms | 44.6 ms | 74 | 6 % |
| Moving, 12×12 | 11.6 ms | 48.3 ms | 86 | 6 % |

The slowest frame (160–280 ms) is the first read, which tries four orientations. **A fault found by testing:** a sheet moving 18 px per frame was tracked one cell away from its real place with perfect inlier statistics, because the grid is periodic. Trying the deep optical-flow pyramid first fixed it.

## 7. Limits of the system

- Serif and monospace fonts far from the templates read at 0.74–0.84 per letter; the tolerant search hides only part of this.
- Motion blur above about 7 px prevents reading, so a sheet that never rests is never solved.
- No solution for cells under 14 px, tilt above 65°, a frame corner outside the image or a grid outside 8–16 rows or columns.
- The sheet must be flat: a folded page breaks the single-homography model.
- The frame must be visible when the sheet is first read; a hand may cover letters only afterwards.
- During fast sweeps the overlay may lag the paper by 2–5 px.
- With free paths (B2), a short word can appear by chance among the filler letters, and one misread letter loses the word, because the tolerant search is not used there.

## 8. Results on a real camera

**Snapshots** (`results/snapshots.json`): 26 frames at 1280×720, 22 in normal room light and 4 in a dark room lit from one side, 11 printed sheets held by hand, upright, at 90° and at 180°, cells about 27–65 px. Every frame is solved on its own. Seven frames were cropped to remove bystanders.

| Sheets | Frames | Letters right | Words placed |
|---|---|---|---|
| English | 9 | 0.925 | 82 of 86 |
| Arabic (B1) | 9 | 0.909 | 86 of 92 |
| Bent words (B2) | 4 | 1.000 | 31 of 31 |
| English, dark room | 4 | 0.909 | 42 of 44 |
| All | 26 | 0.925 | 241 of 253 |

The grid had the right size in all 26, and the word that is not on the sheet was never reported. The worst frame reads 0.81 of its letters.

**Dark room.** The live program, before the correction of uneven light in section 3, placed 9 of 11 words at 27 FPS (figure in section 1). Solved one by one, the same four frames were then measured as 13 rows or columns instead of 15 and gave no right letter; with the correction they give the values above. Two photos with a hand over the grid cannot be solved alone; the sheet must be read before the hand arrives.

**Live run** (`results/live_en_space.json`, 1358 frames, capture and display included):

| Measure | Result | Required |
|---|---|---|
| Median speed | 31 FPS | at least 15 FPS |
| Frames with a full detection, first search included | 9.4 % | at most 20 % |
| Words on the sheet | 11 of 11 (1 uncertain) | |
| Word that is not on the sheet | reported missing | |

The limits for cell size and tilt were measured on synthetic scenes only.

## 9. Optional tasks

- **T6, algorithms from scratch** (`report/t6_answers.md`). Homography (DLT, RANSAC), warping, NCC, morphology and connected components in NumPy only. Morphology and components match OpenCV exactly, the warp to 0.0002 gray levels on average, NCC to 9e-7. OpenCV is 6 to 130 times faster.
- **B1, Arabic letters** (`report/b1_arabic.md`). The body is matched first, then the number and place of the dots decide. On clean *synthetic* images of unseen fonts this raises accuracy from 0.92 to 0.95 and lost-dot errors fall from 83 to 8. Over all conditions it reaches 0.684 (English: 0.910), because blur destroys small bodies. Dots stay visible down to about 28 px per cell.
- **B2, free-path words** (`report/b2_free_path.md`). A trie with backtracking finds bent words in under 0.3 ms on a 16×16 grid; key `n` shows other paths.

## 10. Member contributions

| Task | Content | Member |
|---|---|---|
| T1 | Video pipeline and preprocessing | |
| T2 | Grid detection and perspective transform | |
| T3 | Letter recognition and word search | |
| T4 | Tracking and robustness | |
| T5 | AR projection and final integration | |
| T6 (optional) | Core vision algorithms from scratch | |
| B1 (bonus) | Arabic letters | |
| B2 (bonus) | Free-path words | |

## 11. Use of AI assistance

An AI assistant (Claude Code) was used for planning, code, tests and the experiment scripts. `AI_LOG.md` lists, per task, what was requested, accepted and rejected.
