# B1 — Arabic letters

Run with `--lang ar`. The sheet holds the 28 isolated Arabic letters; words are listed in normal spelling and are found in all 8 directions (a horizontal Arabic word runs right to left, which is direction (0, −1) of the same search). Example: `python -m ar_wordsearch --source data/examples_essential/ar_example --words data/examples_essential/ar_example/words.txt --lang ar`.

## Why Arabic is harder than Latin capitals

- **Dots decide the letter.** 18 body shapes carry 28 letters: ب ت ث share one body, as do ج ح خ, د ذ, ر ز, س ش, ص ض, ط ظ, ع غ. A dot is 4–5 px in a 64 px cell, so in whole-letter correlation it weighs a few percent of the score.
- **Letters are small and of unequal size.** At the same font size most Arabic letters are 50–70 % of a Latin capital's height, some (د ر و) much less. A cell that shows a 14 px tall "E" shows an 8 px tall "د".
- **Dots merge.** In most fonts two dots are printed as one wide blob and three as a triangle, and in small cells the dots fuse with the body.

## Method (`ar_wordsearch/arabic.py`)

1. **Split.** One threshold and one connected-components pass over the warped grid. In each cell the largest component is the body; every other component is a mark. A mark is "above" when its center lies in the top 40 % of the body's box or higher, otherwise "below" (this puts the dot of ج below and the dot of ظ above).
2. **Measure the dots** in two ways: a count per side (three marks = 3; two marks = 2 when equal in size, 3 when one is a merged pair; one mark = 2 when wide, 3 when compact but not convex, else 1) and the amount of dot ink relative to the body's area.
3. **Classify in two steps.** The body alone is correlated (NCC) with body-only templates of all 28 letters (8 fonts). From each template's score a penalty is subtracted when the measured dots do not fit that letter: up to 0.25 for the ink amount and side, up to 0.15 for the count. Letters of one body group have the same body score, so the dots decide between them; the others of the group stay in the candidate list, so the tolerant word search can still place a word when a dot was lost.
4. **Fallback.** Every dotted letter is also stored as a whole-letter template that expects no separate marks. When the dots have fused with the body, the "body" is the whole letter and matches these.

Templates are built by the same code path: each letter is rendered by our TrueType reader, placed in a cell and split by step 1 (`tools/make_templates.py`). Word lists are folded to the 28 letters (أ إ آ → ا, ة → ه, ى → ي, vowel marks dropped). OpenCV's built-in fonts have no Arabic, so the words in the status bar are composed from stored letter images, right to left.

## Results (`experiments/exp_arabic.py`)

**Same protocol as the English confusion test** (leave-one-font-out, 8 fonts, 10 080 cells of about 27 px, tilt 0/25/45°, three qualities; `results/confusion_ar.csv`, `results/arabic_summary.json`):

| | Whole-letter NCC | Two-step (body, then dots) | English, same protocol |
|---|---|---|---|
| All conditions | 0.665 | 0.684 | 0.910 |
| Clean, tilt 0° / 25° / 45° | 0.921 / 0.920 / 0.912 | 0.954 / 0.953 / 0.934 | 0.985 / 0.981 / 0.974 |
| Blur + noise, tilt 0° / 45° | 0.558 / 0.488 | 0.601 / 0.491 | 0.934 / 0.862 |
| Motion blur + noise, tilt 0° / 45° | 0.536 / 0.496 | 0.595 / 0.474 | 0.874 / 0.794 |
| Errors inside a body group (wrong dots) | 597 | 461 | — |
| of these, dots lost in clean images | 83 | 8 | — |
| Body errors | 2775 | 2729 | — |

- On clean images the two-step reader removes nine tenths of the lost-dot errors and raises accuracy from 0.92 to 0.95.
- Under blur it helps little: 86 % of all errors are body errors (د read as ه, س as ص, ش as ض, ل as ر). At 27 px cells a blurred Arabic body is a blob of about 10 px, and normalizing every glyph to the same size removes the one thing that still separates them, their size. Arabic at this cell size is 28–37 points worse than English under blur, and 3–4 points worse on clean images.
- By held-out font the range is 0.51 (Tahoma Bold, whose letter shapes differ most from the rest) to 0.81.

**Cell size at which dots survive** (frontal, clean, 4 fonts that are among the templates, 560 cells per size; `results/arabic_cell_size.csv`):

| Cell size | 60–44 px | 38–28 px | 24 px | 20 px | 17 px | 14 px |
|---|---|---|---|---|---|---|
| Dotted cells whose dots are seen as separate marks | 0.97–0.98 | 0.88–0.93 | 0.78 | 0.68 | 0.42 | 0.19 |
| Dotted letters read right | 0.98–1.00 | 0.97–0.98 | 1.000 | 1.000 | 0.983 | 0.883 |
| All letters read right | 0.99–1.00 | 0.98–0.99 | 0.996 | 0.986 | 0.955 | 0.827 |
| Errors inside a body group (of 560 cells) | 0–5 | 5–10 | 0 | 0 | 5 | 30 |

Dots stay visible as separate marks down to about **28 px per cell**. Below that they fuse with the body, and the fallback templates take over: with a sharp image and a known font, letters are still read well down to **17–20 px** (English words: 14 px). At 14 px the errors grow, and a third of them are confusions inside a body group.

## Limits

- Isolated letter forms only (as printed in a letter grid); no joined script.
- Needs sharp frames: with blur or motion blur at 27 px cells and an unknown font, 40–50 % of the letters are wrong.
- A font far from the 8 template fonts reads poorly (0.51 for the worst held-out font).
- The debug view (`d`) cannot print Arabic letters and shows `?` in their place.
- On nine webcam photos of four printed sheets, 0.909 of the letters are right in single frames and 86 of 92 words are placed (`results/snapshots.json`); the weakest is a 10×10 sheet with 30 px cells (0.82). The tables above are synthetic.
