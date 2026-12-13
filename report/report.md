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
