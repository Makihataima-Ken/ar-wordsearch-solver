# Real-Time AR Word Search Solver — Technical Report

Computer Vision course, final project. Every number below was produced by a script in `experiments/` and is stored in `results/`. Values marked *synthetic* were measured on rendered sheets placed in a 1280×720 scene with a known homography; results from a real camera, and what is still missing there, are in section 8.

## 1. System overview

The program takes a camera, a video file or a folder of images and a word list. It uses only OpenCV and NumPy and no learned model: letters are recognized by template matching.

Each frame goes through one of five states:

| State | Work done in the frame | Leaves when |
|---|---|---|
| SEARCH | full grid detection | a grid is found |
| LOCK | optical-flow tracking, steadiness and sharpness check | 5 still, sharp frames in a row |
| READ | one letter read per frame, 5 reads combined (per cell, the letter read first most often) | 5 reads collected, words searched |
| TRACK | optical-flow pose, occlusion mask, overlay; the periodic check's read also votes | tracking fails or another sheet appears |
| LOST | tracker retry, then detection | sheet found again, or 10 frames passed |

The expensive steps (detection, reading) run only on state changes and on a periodic check, so most frames cost one optical-flow update and one overlay warp.

![Output frame for example 2](../results/examples/example_2_solved.jpg)

## 2. T1 — Preprocessing

Five synthetic scenes (grids 8–16, tilt 0–32°, cells about 30 px). Each cell shows PSNR in dB / letter accuracy of the full reader after the filter.

| Degradation | No filter | Gaussian 5×5 | Median 5 | Bilateral |
|---|---|---|---|---|
| Gaussian noise σ=10 | 28.5 / 1.000 | 28.0 / 0.973 | 26.5 / 0.855 | 34.0 / 0.996 |
| Gaussian noise σ=20 | 22.6 / 0.999 | 26.9 / 0.977 | 25.9 / 0.839 | 30.0 / 0.995 |
| Salt-and-pepper 5 % | 18.1 / 0.884 | 25.3 / 0.955 | 26.5 / 0.848 | 19.3 / 0.872 |
| Motion blur 7 px | 24.2 / 0.725 | 23.6 / 0.667 | 23.5 / 0.523 | 24.0 / 0.703 |
| Motion blur 15 px | 21.0 / 0.053 | 20.8 / 0.053 | 20.8 / 0.034 | 20.9 / 0.059 |

- A higher PSNR does not mean better reading. The median filter has the best PSNR on salt-and-pepper noise but lowers letter accuracy to 0.85: a 5×5 median erases strokes that are 2–3 px wide.
- The pipeline applies no denoising filter. A Gaussian filter would help against salt-and-pepper noise, which a webcam does not produce; against sensor noise, the usual case, no filter reads better than none. The filters cost 0.1–4 ms.
- No filter repairs motion blur, so the system must not read blurred frames (sharpness gate, section 5).
- Lighting: the background is normalized by a large gray-level closing, then the ink is cut relative to that background. With a linear illumination gradient up to strength 0.6 accuracy stays at 1.000. At 0.9 (the dark side keeps 10 % of the light) it falls to 0.40, because the frame is no longer detected.
- Thresholding alone (overlap of the thresholded ink with the true ink, at gradient 0 / 0.6 / 0.9; `results/threshold.csv`): Otsu 1.00 / 0.87 / 0.83 in 0.4 ms; adaptive 0.93 / 0.91 / 0.89 in 4 ms; CLAHE then Otsu 0.96 / 0.95 / 0.93 in 1 ms. Otsu is best under even light and worst under a gradient; adaptive thresholding is steadier but slow and thickens strokes. The detector uses the adaptive threshold on a small copy (it must survive shadows), the reader the normalized image, cut at two ink levels (section 4).

## 3. T2 — Grid detection and perspective transform

1. Adaptive threshold on a 640 px wide copy (no blur before it: blur welds wide letters to the frame), all contours, convex four-sided candidates. The corners of a candidate are the intersections of lines fitted to the contour points of each side; `approxPolyDP` alone was off by up to 15 px because it cuts rounded corners.
2. The grid is not the largest quadrilateral (the paper outline is one too). Each candidate is warped to a square and scored by periodicity: the ink profile along rows and columns is cut into n equal periods for n = 8..16, and the contrast between ink in the middle of the periods and ink at their boundaries is measured. A real grid scores 1.2–2.3, a paper outline about 0.6; the limit is 0.7. The best n per axis gives the number of rows and columns.
3. Corners are refined at full resolution: intensity profiles are sampled across each side, the dark-to-bright edge is located with parabola interpolation, a robust line is fitted and neighboring lines are intersected. `cv2.cornerSubPix` was tried first and did not converge, because its window also sees the outer edge of the thick frame.
4. The grid is warped with the homography to 64 px per cell.

Measured (*synthetic*): mean corner error 0.36 px over 35 poses (7 rotations × 5 tilts up to 60°). One pose (135°, tilt 60°) is off by 2.03 px, all others by at most 0.38 px. Rows and columns are correct for every tested sheet with cells of 18 px or more. One detection takes 21–26 ms. Frames with no grid, a framed text page and a grid with a corner outside the image are rejected. Both example images give the right corners and sizes (10×10, 12×12).

## 4. T3 — Letter reading and word search

**Reader.** One background normalization covers the whole warped grid; a threshold and one connected-components pass then separate the letters. The component of each cell is cropped, scaled to 32×32 and kept as a gray-level mask. It is compared by normalized cross-correlation with 9 fonts × 26 letter templates; the best score per letter counts and the three best letters are kept per cell. The templates were rendered offline by our own TrueType reader (`tools/ttf.py`); no font or text library is used.

**Two ink levels.** A webcam shows hairlines and small dots at a third of the darkness of thick strokes, so a single threshold loses them. A lower, local threshold keeps them, but in a blurred frame it takes the spread of every stroke for ink and closes counters and gaps: with it alone, held-out accuracy under blur and noise fell from 0.89 to 0.74 (raw template matching). The grid is therefore read at both levels, and the read whose best letters lead their runners-up by the larger mean margin is kept. This needs no tuned constant, keeps the webcam accuracy (section 8) and brings the blurred cases back.

**Evaluation** (leave-one-font-out: each font is read with the templates of the other eight; 10 530 cells; tilt 0°, 25°, 45°; cells 20–30 px):

| | NCC only | NCC + shape features |
|---|---|---|
| All conditions | 0.902 | 0.910 |
| Clean, tilt 0° / 25° / 45° | 0.982 / 0.979 / 0.972 | 0.985 / 0.981 / 0.974 |
| Blur + noise, tilt 0° / 45° | 0.932 / 0.847 | 0.934 / 0.862 |
| Motion blur + noise, tilt 0° / 45° | 0.856 / 0.785 | 0.874 / 0.794 |

The thresholds of the shape features were set by looking at all nine fonts, so the gain of 0.008 from the features is not a clean held-out result and is within what that could explain.

By held-out font: Verdana 0.990, Tahoma 0.990, Arial 0.975, Arial Bold 0.974, Segoe 0.963, Calibri 0.906, Times 0.840, Consolas 0.812, Courier 0.739. Sans-serif fonts read well from each other's templates; a monospace or serif font with no relative among the templates does not. Both example sheets are read without error (100/100 and 144/144 letters, `results/examples.json`).

**Five analysed errors** (images in `results/errors/`):

1. **D read as O** (88 cases, 38 after the fix). Blur rounds the left corners of D. Added feature: straightness of the left edge. The remaining cases are cells where blur has really rounded the edge.
2. **Q read as O** (33 → 1) and **O read as Q** (27 → 38). The tail of Q is a few pixels. Added feature: top-bottom asymmetry. It recovers Q but noise makes some O look asymmetric, so part of the gain is lost again.
3. **K as X, M as H, T as Y** (54, 45, 29 cases). Almost all in Consolas and Courier when held out: missing font coverage, not a matching defect.
4. **E, Z, J, L read as I** (98 cases). Serif fonts under motion blur: the slab-serif I correlates with any blurred letter that has a top bar, a bottom bar and a vertical mass. The true letter is usually the 2nd or 3rd candidate, so the tolerant search recovers the word. T was in this group too, until a rule comparing foot width with aspect ratio took it from 27 cases to 1.
5. **P read as F** (at first 56 new errors from our own rule, 20 cases now). A hole-count rule applied in both directions switched to the letter with fewer holes when no hole was seen; small holes fill in under blur. The rule now works one way only: a seen hole is evidence, a missing hole is not.

**Search.** Exact search in 8 directions first. If a word is not found, a tolerant search may replace up to two uncertain cells (one for words of four letters or fewer) by their 2nd or 3rd candidate; such a word is shown as "uncertain". A word with no placement is reported as missing. The sheet orientation is chosen by solving all four rotations and keeping the one that finds the most words.

## 5. T4 — Tracking and robustness

- **Pose between detections.** Corner features on the sheet are followed with pyramidal Lucas-Kanade optical flow (forward-backward check), and a homography from the key frame to the current frame is fitted with RANSAC. Points on a hand do not move with the sheet and are rejected as outliers.
- **Jitter.** Corners are smoothed exponentially with an adaptive weight (strong below 1.5 px of change, none above 3.5 px). On ±1 px corner noise the standard deviation drops by more than half; at 2 px per frame of steady motion the lag stays under 2.5 px.
- **When to read.** Only after 5 consecutive frames with corner motion under 2 px and sharpness (variance of the Laplacian inside the grid) above 60 % of the best value seen. Five reads are combined by majority: per cell, the letter read first most often wins, and the higher summed score breaks a tie. Summing scores alone favored the simpler letter (د over ذ) when some frames lost a dot. The periodic check while tracking adds further votes.
- **Covered cells.** Each cell of a small top-down view is correlated with the same cell at reading time. Correlation ignores brightness and contrast: a −40 gray-level change or a soft shadow flags under 5 % of the cells, while a hand-colored blob over 25 % of the grid flags exactly those cells after 2 frames. Flagged cells are cut out of the overlay.

**Limits of the still-image solver** (*synthetic*, 3 sheets × 3 fonts, 9 words each, `results/limits.csv`):

| Cell size (frontal) | 40–16 px | 14 px | 13 px | 12 px | 11 px | 10 px | 9 px |
|---|---|---|---|---|---|---|---|
| Grid found (of 3) | 3 | 3 | 3 | 2 | 3 | 2 | 1 |
| Words right (of 27) | 27 | 27 | 24 | 18 | 26 | 18 | 0 |

| Tilt (cell 30 px before tilt) | 0–55° | 60° | 65° | 70° | 75° |
|---|---|---|---|---|---|
| Grid found (of 3) | 3 | 3 | 3 | 3 | 2 |
| Words right (of 27) | 27 | 27 | 27 | 26 | 9 |

The smallest cell with every word right in every run is **14 px**; below 13 px grid detection fails too (the frame line becomes 1–2 px wide). Every single letter is right only down to **16 px**: at 14 px mean letter accuracy is 0.980, and the words are still placed because the tolerant search uses the 2nd and 3rd candidates. The largest tilt with every word right is **65°**.

## 6. T5 — AR projection and integration

Highlights are drawn once on a flat top-down canvas (one band with round ends per word, one color per word). The canvas is warped into the frame with the current homography every frame and blended at 45 % so the printed letters stay readable. All text (found count, one chip per word, state, FPS) is drawn in a bar on the same frame.

**Projection error** (*synthetic*, mean distance at the four grid corners, px, `results/projection.csv`):

| | Mean | Worst pose |
|---|---|---|
| Fresh detection | 0.36 | 2.03 |
| Optical-flow tracker alone, after a 30-frame sweep | 5.50 | 16.52 |
| Full pipeline, end of the same sweep (34 of 35 poses) | 0.60 | 2.03 |
| Full pipeline, worst frame during the sweep | 2.31 | 4.98 |

In one sweep (to 270° rotation and 60° tilt, 9° per frame) the pipeline lost the sheet before the end and had to search again.

The tracker alone drifts, because every frame adds a small flow error. The pipeline therefore corrects the pose with one detection whenever the corners have travelled 60 px (at most every 6 frames) and every 30 frames otherwise. The sweeps in this test are fast, up to 9° per frame, with cells of about 26 px.

**Speed and detector load** (*synthetic* 240-frame videos, processing only, `results/tracking.json`):

| Video | Median per frame | 95th percentile | Median FPS | Frames with a full detection |
|---|---|---|---|---|
| Static, 10×10 | 13.6 ms | 35.5 ms | 73 | 4 % |
| Moving, 10×10 | 13.2 ms | 45.3 ms | 76 | 6 % |
| Moving, 12×12 | 10.8 ms | 41.4 ms | 92 | 6 % |

Median per stage: tracking 3–6 ms, frame averaging 2 ms, occlusion mask and overlay 3 ms, status bar 0.4 ms. A detection costs 19–23 ms and a read 27–35 ms when they run. The slowest frame (about 140–170 ms) is the first read, which tries four orientations. The requirement is a detector on at most 20 % of the frames; measured 4–6 %. Camera capture and window display are not included in these times.

**Two faults found by integration tests.** (1) With a shallow optical-flow pyramid tried first, a sheet moving 18 px per frame was tracked one grid cell away from its real place with perfect inlier statistics, because the grid is periodic. The deep pyramid is now tried first and the shallow one only as a fallback for heavy occlusion. (2) The drift in the table above, fixed by the travel-triggered correction.

## 7. Limits of the system

- Fonts far from the nine template fonts (monospace, serif, decorative) are read at 0.74–0.84 per letter (average over clean, blurred and noisy images). The tolerant search hides part of this, but not all.
- Motion blur above about 7 px makes reading unreliable; the system waits for a still frame, so a sheet that never rests is never solved.
- Cells smaller than 14 px, tilt above 65°, or a corner of the frame outside the image: no solution.
- A frame line covered for a long stretch, or lighting that leaves one side with under about 10 % of the light, prevents detection. A hand over the letters after reading is handled.
- The sheet must be flat. A curved or folded page breaks the single-homography model.
- A grid outside 8–16 rows or columns is rejected.
- During fast sweeps the overlay may lag the paper by 2–5 px until the next correction.

## 8. Results on a real camera

**Snapshots** (`results/snapshots.json`, `results/limits_snapshots.csv`): twelve webcam frames at 1280×720 of two printed sheets held by hand, six each, every frame solved on its own.

| Sheet | Letters right | Words placed (of 66) |
|---|---|---|
| Arabic, 12×12, Tahoma Bold | 0.912 | 63 |
| English, 15×15, Times Bold with grid lines | 0.915 | 63 |

The grid was found at the right size in all twelve, and the word that is not on the sheet was never reported. Overall letter accuracy is 0.914 (worst frame 0.812). The live program does better than a single frame, because it votes over several.

**Live run** (`results/live_en_space.json`): the English sheet in front of the webcam at 1280×720, 1358 frames.

| Measure | Result | Required |
|---|---|---|
| Median speed, with capture and display | 31 FPS | 15 FPS |
| Frames with a full detection, searching at the start included | 9.4 % | 20 % at most |
| Words on the sheet | 11 of 11 (10 found, GALAXY uncertain) | |
| Word that is not on the sheet | reported missing | |

Processing takes 17 ms in the median frame. A read takes 69 ms here, longer than on synthetic sheets, but while tracking it runs only once every 30 frames.

**Still to be measured.** The snapshots show nearly upright sheets in one room; captures with strong rotation, tilt, other distances and other light are missing, and so are the live cell-size and tilt limits and the demonstration video.

## 9. Member contributions

*(to be filled in by the team)*

## 10. Use of AI assistance

An AI assistant (Claude Code) was used for planning, code, tests and the experiment scripts. `AI_LOG.md` lists, per task, what was requested, accepted and rejected.
