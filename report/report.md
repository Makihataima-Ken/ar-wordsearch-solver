# Real-Time AR Word Search Solver — Report (working draft)

Numbers below come from the scripts in `experiments/` and the files in `results/`. Sections are filled in task by task; the final text is assembled in the Deliverables step.

## T1 — Preprocessing experiments (`results/filters.csv`, `results/threshold.csv`)

Five synthetic 1280×720 scenes (grid 8–16, tilt 0–32°), cells about 30 px.

| Degradation | No filter | Gaussian 5×5 | Median 5 | Bilateral |
|---|---|---|---|---|
| Gaussian noise σ=10: PSNR dB / letter accuracy | 28.5 / 0.999 | 28.0 / 0.972 | 26.5 / 0.797 | 34.0 / 0.977 |
| Gaussian noise σ=20 | 22.6 / 0.990 | 26.9 / 0.958 | 25.9 / 0.807 | 30.0 / 0.979 |
| Salt-and-pepper 5 % | 18.1 / 0.951 | 25.3 / 0.944 | 26.5 / 0.807 | 19.3 / 0.949 |
| Motion blur 7 px | 24.2 / 0.851 | 23.6 / 0.795 | 23.5 / 0.624 | 24.0 / 0.832 |
| Motion blur 15 px | 21.0 / 0.050 | 20.8 / 0.050 | 20.8 / 0.028 | 20.9 / 0.050 |

Findings:
- A higher PSNR does not mean better reading. The median filter gives the best PSNR on salt-and-pepper noise but lowers letter accuracy to about 0.80, because a 5×5 median erases strokes that are only 2–3 px wide at this cell size.
- The reader needs no denoising filter: gray-level glyph masks, a light blur of glyph and templates, and correlation over 1024 pixels already average the noise out. The pipeline therefore applies no frame-level filter (0 ms instead of 0.2–6 ms).
- No filter repairs motion blur. At 15 px the reading collapses, so the system must not read from blurred frames (T4 sharpness gate).
- Lighting: with a linear illumination gradient up to strength 0.6 the pipeline keeps 0.999 letter accuracy (background normalization by a large closing, then one global threshold). At strength 0.9 (the dark side keeps 10 % of the light) accuracy drops to 0.40 because the frame is no longer detected in some scenes.

## T3 — Letter reader (`results/confusion.csv`, `results/confusion_summary.json`, `results/errors/`)

Method: template matching by normalized cross-correlation on 32×32 size- and position-normalized glyphs, 9 fonts × 26 letters, best score per letter over the fonts, three best candidates per cell.

Evaluation is leave-one-font-out: each font is read with templates from the other eight (the harder, honest case: an unseen font). 10 530 cells, three tilts (0°, 25°, 45°), three qualities (clean; blur σ=1.2 + noise σ=8; motion blur 5 px + noise σ=6), cells 20–30 px in the frame.

| | NCC only | NCC + shape features |
|---|---|---|
| All conditions | 0.901 | 0.905 |
| Clean, tilt 0° / 25° / 45° | 0.981 / 0.977 / 0.972 | 0.985 / 0.980 / 0.974 |
| Blur + noise, tilt 0° / 45° | 0.926 / 0.852 | 0.929 / 0.857 |
| Motion blur + noise, tilt 0° / 45° | 0.852 / 0.792 | 0.863 / 0.790 |

By held-out font (with features): Verdana 0.991, Tahoma 0.990, Arial 0.975, Arial Bold 0.974, Segoe 0.960, Calibri 0.904, Consolas 0.809, Times 0.796, Courier 0.744. Sans-serif fonts read well from each other's templates; a monospace or serif font with no relative among the templates does not. On both example sheets (fonts not identical to any template) the reader gets 100/100 and 144/144.

### Five analysed errors

1. **D read as O (75 cases, 37 after the feature).** Blur rounds the two left corners of D, and both letters are a ring with one hole. Second feature: straightness of the left edge (standard deviation of the first ink column per row: D ≤ 0.49, O ≥ 0.68 over the template fonts). Halved the error; the rest are cells where blur has really rounded the edge.
2. **Q read as O (38 cases, at most 16 after) and O read as Q (26 → 37).** The tail of Q is a few pixels. Second feature: top-bottom mirror asymmetry of the glyph (O ≤ 0.07, Q ≥ 0.14). It recovers most Q, but noise makes some O look asymmetric, so the opposite error grows: net gain is small. This pair stays the main candidate for tolerant search.
3. **K read as X, M read as H, T read as Y (50, 42, 28 cases).** Almost all in Consolas and Courier when they are held out: their K, M and T have proportions no other template font has (monospace M is squeezed into the width of H). This is missing font coverage, not a matching defect; with the font among the templates these errors vanish.
4. **E, T, Z, L, J read as I (about 150 cases together).** Mostly Times and Consolas under motion blur. The slab-serif I of other fonts (a stem with bars on top and bottom) correlates with any blurred letter that has a top bar, a bottom bar and a vertical mass. Same cause as 3 plus blur; the tolerant search covers it because the true letter is usually the 2nd or 3rd candidate.
5. **P read as F when a hole count rule was used both ways (56 new errors, rule removed).** Our first hole rule switched to the letter with fewer holes when no hole was measured. Small holes (P, B, A, R) fill in under blur, so true P became F. The rule now works one way only: a hole that is seen is evidence, a missing hole is not. This is an example of a second feature that helped on clean images and hurt on degraded ones until it was restricted.

Design decisions confirmed by measurement:
- Gray-level, unsaturated glyph masks instead of binary masks: 0.889 → 0.901. A binary mask loses the shading that separates R from P and M from W in small cells.
- Lowering the ink threshold to keep thin strokes made things worse (0.901 → 0.853): glyphs grow fat and bounding boxes unstable.

## T4 — Tracking and robustness (`results/limits.csv`)

State machine: SEARCH → LOCK → READ → TRACK, with LOST as the recovery state (`ar_wordsearch/state_machine.py`, one pure function, one test per transition).

- **Pose between detections:** corner features on the sheet are followed with Lucas-Kanade optical flow (forward-backward check, 1 px), and a homography key frame → current frame is fitted with RANSAC. The grid corners come from that homography, so the detector does not run while tracking. One update takes about 11 ms.
- **Occlusion and the pose:** points on a hand do not move with the sheet; RANSAC rejects them. A measured problem: with a deep image pyramid (3 levels) a dark object over 25 % of the grid left only 11 of 117 points valid, because the coarse levels see the whole sheet. With a shallow pyramid (1 level) 72 stayed valid, but fast motion (40 px per frame) then failed. The tracker tries the shallow setting first and the deep one only when the first does not give enough inliers.
- **Jitter:** exponential smoothing of the corners with an adaptive weight (strong below 1.5 px of change, none above 3.5 px). On ±1 px corner noise the standard deviation drops by more than half; at 2 px per frame of steady motion the lag stays under 2.5 px.
- **When to read:** only after 5 consecutive frames with corner motion under 2 px and sharpness (variance of the Laplacian inside the grid) above 60 % of the best value seen for the sheet. Five reads are combined by summing candidate scores per cell.
- **Covered cells:** each cell of a 16 px/cell top-down view is correlated with the same cell at reading time. Correlation ignores brightness and contrast, so a −40 gray-level change or a soft shadow flags under 5 % of cells, while a hand-colored blob over 25 % of the grid flags exactly those cells after 2 frames. (The planned measure, mean absolute difference, was replaced: it cannot tell a shadow from a hand.)

### Limits of the still-image solver (synthetic, 3 sheets × 3 fonts, 9 words each)

| Cell size in the frame (frontal) | 40–16 px | 14 px | 13 px | 12 px | 11 px | 10 px | 9 px | 8 px |
|---|---|---|---|---|---|---|---|---|
| Grid found (of 3) | 3 | 3 | 3 | 2 | 3 | 2 | 1 | 1 |
| Letter accuracy | 1.000 | 0.987 | 0.957 | 0.660 | 0.973 | 0.610 | 0.294 | 0.241 |
| Words right (of 27) | 27 | 27 | 27 | 18 | 27 | 16 | 9 | 6 |

| Tilt (cell 30 px before tilt) | 0–55° | 60° | 65° | 70° | 75° |
|---|---|---|---|---|---|
| Grid found (of 3) | 3 | 3 | 3 | 3 | 1 |
| Letter accuracy | 1.000 | 0.997 | 0.993 | 0.942 | 0.267 |
| Words right (of 27) | 27 | 27 | 27 | 24 | 4 |

- Smallest cell with every word right in every run: **13 px**; below that the first thing to fail is grid detection (the frame line becomes 1–2 px), not reading. Between 16 and 13 px single letters are misread but the tolerant search still places all words.
- Largest tilt with every word right: **65°**. At 70° letters foreshorten to about 10 px and words are lost; at 75° the frame is no longer found.
- These are synthetic values (clean print, no lens blur). The same script measures real captures: `python -m experiments.exp_limits --snapshots data/snapshots`. *(Live values to be added.)*

## T5 — AR projection and integration (`results/projection.csv`, `results/tracking.json`)

The highlights are drawn once on a flat top-down canvas (32 px per cell, one band with round ends per found word) and that canvas is warped into the frame with the current homography every frame, then blended at 45 % so the printed letters stay readable. Cells marked as covered are cut out of the canvas before warping, so a hand stays in front of the bands. All text (found count, one chip per word, state, FPS) is drawn in a bar on the same frame.

### Projection accuracy (synthetic, true homography known; 7 rotations × 5 tilts)

Mean distance at the four grid corners, in pixels of the 1280×720 frame:

| | Mean | Median | Worst pose |
|---|---|---|---|
| Fresh detection | 0.31 | 0.31 | 0.38 |
| Optical-flow tracker alone, after a 30-frame sweep to the pose | 5.50 | 5.94 | 16.52 |
| Full pipeline, end of the same sweep | 0.52 | 0.34 | 1.46 |
| Full pipeline, worst frame during the sweep | 2.40 | 2.45 | 5.01 |

- Detection is accurate to a third of a pixel at every rotation and tilt up to 60°.
- The tracker alone is not good enough: its error grows with the rotation covered (about 3 px after 60°, 9 px after 180°), because every frame adds a small flow error and new points are placed with the current, already slightly wrong pose.
- The pipeline therefore corrects the pose with one detection whenever the corners have travelled 60 px (at most every 6 frames) and every 30 frames otherwise. With this the overlay stays within about 2.5 px during fast motion (cells are about 26 px) and returns to under 0.5 px when the sheet rests. The sweeps here are fast: up to 9° per frame.

### Speed and detector load (240-frame synthetic videos, processing only, no camera and no window)

| Video | Median per frame | 95th percentile | Median FPS | Frames with a full detection |
|---|---|---|---|---|
| Static, 10×10 | 14.7 ms | 25.2 ms | 68 | 4 % |
| Moving, 10×10 | 14.1 ms | 36.2 ms | 71 | 6 % |
| Moving, 12×12 | 10.2 ms | 29.6 ms | 98 | 6 % |

Median time per stage: tracking 4–8 ms, occlusion mask + overlay 4 ms, status bar 0.6 ms; a detection costs 21–26 ms and a read 14–18 ms when they run. The slowest single frame (about 120 ms) is the first read, which tries the four orientations. The detector runs on 4–6 % of the frames (requirement: at most 20 %); of 240 frames, 229 are spent in TRACK. *(FPS with a real camera to be added: capture and display are not in these numbers.)*

### Two faults found by the integration tests

1. **Confident wrong pose on fast motion.** With the shallow optical-flow setting tried first, a sheet moving 18 px per frame was "tracked" 180 px away from its real place: the grid is periodic, and a point can match the same-looking corner one cell further. The inlier count and residual looked perfect. Fixed by trying the deep pyramid first (its coarse levels see the sheet outline) and adding a test for exactly this motion.
2. **Drift invisible to the tracker's own checks** (table above), fixed by the travel-triggered correction.
