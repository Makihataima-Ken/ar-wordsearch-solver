# Real-Time AR Word Search Solver Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A single-command Python app that sees a printed word-search sheet in live video, reads the letter grid, finds the listed words in 8 directions, and draws colored lines glued to the sheet in the same video.

**Architecture:** A linear pipeline T1→T5 (video/preprocess → grid detection/warp → letter reading/search → tracking/state machine → AR overlay), one module per responsibility, joined by small dataclasses in `types.py`. Expensive work (detect, read, search) runs only on state transitions; per-frame work in steady state is optical-flow tracking, an occlusion check and one overlay warp. Everything is classical CV: contours, homography, projection profiles, connected components, normalized cross-correlation.

**Tech Stack:** Python 3.14, OpenCV (`opencv-python`), NumPy, pytest (dev), `uv` as runner. No other library: font glyphs are rasterized by our own TrueType outline parser (`tools/ttf.py`, `struct` + NumPy + `cv2.fillPoly`).

**Spec:** `CV_Final_Project_AR_WordSearch_Description (1).pdf` (repo root). Example sheets: `Examples.zip`.

## Global Constraints

- Classical computer vision only. No deep learning, no machine learning, no trained classifiers (kNN, SVM), no pre-trained models, no OCR engines (Tesseract, EasyOCR), no library that reads letters or detects the grid.
- Runtime dependencies: Python, OpenCV, NumPy only.
- Sheet: English capital letters inside a black grid frame; grid size 8×8 to 16×16, unknown to the system. Title and word list printed around the frame are ignored, never read.
- Words: text file, one word per line, 5 to 10 words; a word may be absent from the grid. Search in 8 directions.
- Performance: one command, live camera or video file at 1280×720, median FPS ≥ 15.
- Launch command must work exactly as: `python -m ar_wordsearch --source 0 --words words.txt`.
- All results drawn on the camera video itself, never in a separate window.
- Every AI-assisted piece is logged in `AI_LOG.md` (per task: what was asked, what was accepted, what was rejected). Each task below ends by appending its entry.
- Python is not on PATH on this machine: run everything through `uv run ...`.

## Conventions

- Every sub-task follows the same cycle: write the listed tests → run and see them fail → implement the listed interfaces → run and see them pass → append `AI_LOG.md` entry → commit. Steps are written once per sub-task as checkboxes.
- Test command: `uv run pytest tests/<file> -v`. Full suite: `uv run pytest -q`.
- Images are `np.ndarray` uint8. "Binary" means uint8 with ink = 255, paper = 0. Points are `(x, y)` float32. Grid cells are `(row, col)`, zero-based.
- Tunable numbers live in `ar_wordsearch/config.py`. Values given below are starting values; the experiments tune them and the final values are recorded in the report.

## Decisions (confirmed by the user, 2026-12-13)

1. **Templates from scratch.** No field-specific library is allowed, including offline. `tools/ttf.py` parses TrueType files itself (`cmap`, `loca`, `glyf`, quadratic outlines) and fills the contours with `cv2.fillPoly`. `tools/make_templates.py` uses it once to build `ar_wordsearch/data/templates.npz`; the application imports only OpenCV and NumPy.
2. **Optional scope included.** T6, B1 and B2 are executed after the core tasks.
3. **`--mirror`.** The camera delivers a mirrored image, so the frame is flipped horizontally *before* the pipeline. Everything is drawn on the corrected frame.
4. **Execution.** Native (inline), stopping after every task (Task 0, T1, T2, T3, T4, T5, Deliverables, T6, B1, B2) for user review.

## Needs a human (cannot be done by the coding agent)

Printing the sheet, the ~10 live snapshots (T1), live measurements of minimum cell size and maximum tilt (T4), the 2–4 minute screen-recorded demo, the per-member contribution section and the PDF export of the report. The plan prepares scripts and templates for each; the data must be captured by the team.

## Review Focus

Inputs the spec implies but does not spell out. Each has a pinning test in the named task.

1. Words file with lowercase, blank lines, trailing spaces, a UTF-8 BOM or duplicate lines → normalized to unique uppercase words in file order (T3.4).
2. Camera cannot open, video ends, or a read fails mid-stream → clean exit with a message and exit code, no traceback (T1.1, T5.5).
3. Grid partly outside the frame or with one corner hidden → "no grid" / LOST, never a warp from a bogus quadrilateral (T2.1, T4.4).
4. Non-square grid (rows ≠ cols) through the four-rotation orientation step → rows and cols swap correctly on odd rotations (T2.4, T3.5).
5. Cell with no readable glyph (glare, empty, occluded during READ) → letter `?` with confidence 0, never matched by exact or tolerant search (T3.2, T3.4).

## File Structure

```
ar_wordsearch/
  __init__.py
  __main__.py        argument parsing → app.run
  config.py          all tunable constants
  types.py           shared dataclasses
  video.py           VideoSource, FpsMeter, StageTimer            (T1)
  preprocess.py      denoise, binarize, noise/blur synthesis, PSNR (T1)
  grid_detect.py     candidates, scoring, corner order/refine      (T2)
  grid_layout.py     row/col count, warp, cell map, rotation       (T2)
  templates.py       template set loading, glyph normalization     (T3)
  features.py        holes / aspect features, rerank               (T3)
  reader.py          cell and grid reading                         (T3)
  search.py          word loading, exact and tolerant search       (T3)
  orientation.py     choose 1 of 4 rotations                       (T3)
  tracker.py         LK + RANSAC pose tracker, corner smoother     (T4)
  stability.py       steady gate, letter voting, sheet change      (T4)
  state_machine.py   five states, pure transition function         (T4)
  occlusion.py       per-cell occlusion mask                       (T4/T5)
  overlay.py         canvas, projection, status bar                (T5)
  pipeline.py        per-frame orchestration                       (T5)
  app.py             live loop, keys, report                       (T5)
  data/templates.npz
  scratch/           T6 only: homography.py, warp.py, ncc.py, morphology.py
tools/ttf.py                   TrueType outline parser and rasterizer (from scratch)
tools/make_templates.py        offline template builder
experiments/                   exp_*.py → results/*.csv|json
tests/                         synth.py (fixture builder) + test_*.py
data/examples/                 contents of Examples.zip
data/snapshots/                live snapshots + ground-truth json
results/                       measurement outputs
AI_LOG.md  README.md  requirements.txt  requirements-dev.txt  report/report.md
```

Shared types (`ar_wordsearch/types.py`), used by every task:

```python
@dataclass(frozen=True)
class GridDetection:
    corners: np.ndarray        # (4,2) float32, full-frame px, order TL,TR,BR,BL (clockwise)
    score: float               # periodicity score of the winning candidate

@dataclass(frozen=True)
class GridLayout:
    rows: int
    cols: int
    cell_px: int               # warp resolution per cell (config.CELL_PX = 64)
    corners: np.ndarray        # (4,2) frame px, inner edge of the black frame
    H: np.ndarray              # 3x3 frame → warp
    H_inv: np.ndarray          # 3x3 warp → frame
    # warp image size is (cols*cell_px, rows*cell_px)

@dataclass(frozen=True)
class Cell:
    row: int
    col: int
    center_warp: tuple[float, float]
    center_frame: tuple[float, float]
    neighbors: tuple[tuple[int, int], ...]   # up to 8, in-bounds only

@dataclass(frozen=True)
class CellRead:
    letter: str                               # 'A'..'Z' or '?'
    confidence: float                         # NCC score of best candidate, 0..1
    candidates: tuple[tuple[str, float], ...] # best 3, descending

@dataclass(frozen=True)
class Occurrence:
    start: tuple[int, int]
    direction: tuple[int, int]                # (drow, dcol), each in -1,0,1
    cells: tuple[tuple[int, int], ...]
    substitutions: tuple[tuple[int, int], ...] = ()   # cells read via a non-top candidate

@dataclass(frozen=True)
class WordResult:
    word: str
    status: str                               # "found" | "uncertain" | "missing"
    occurrences: tuple[Occurrence, ...]
```

---

## Task 0: Project Setup and Test Fixtures

**Files:** Modify `pyproject.toml`, `README.md`; delete `main.py`; create `ar_wordsearch/{__init__,__main__,config,types}.py`, `requirements.txt`, `requirements-dev.txt`, `AI_LOG.md`, `tools/make_templates.py`, `ar_wordsearch/data/templates.npz`, `tests/synth.py`, `tests/test_synth.py`, `data/examples/*`.

**Produces:**
- `tools/make_templates.py`: renders A–Z from 9 Windows fonts (`arial.ttf`, `arialbd.ttf`, `verdanab.ttf`, `tahomabd.ttf`, `consolab.ttf`, `courbd.ttf`, `timesbd.ttf`, `calibrib.ttf`, `segoeuib.ttf`) through `tools/ttf.py`, each glyph tight-cropped and normalized to 32×32 with `ar_wordsearch.glyphs.fit_glyph` (longer side scaled to 28 px, aspect preserved, centered). Saves `letters` (str array, length 234), `fonts` (str array, length 234), `glyphs` (234,32,32 uint8).
- `tools/ttf.py`: `class Font(path)` with `outline(ch) -> list[np.ndarray]` (closed contours in font units, y up, curves flattened) and `render(ch, cap_px: int) -> tuple[np.ndarray, int]` (tight ink mask, ink = 255, scaled so the cap height of `H` is `cap_px`; second value = rows below the baseline). Handles simple and composite glyphs. Tests in `tests/test_ttf.py`.
- `ar_wordsearch/glyphs.py`: `fit_glyph(mask, size: int = 32, inner: int = 28) -> np.ndarray`, the one normalization recipe shared by the template builder and the reader (T3.1 `normalize_glyph` calls it).
- `tests/synth.py`:
  - `render_sheet(rows: list[str], cell_px=60, frame_px=8, font="arialbd.ttf", gridlines=False, decorations=True) -> tuple[np.ndarray, np.ndarray]` returns a white-paper grayscale sheet and the (4,2) inner-frame corners. `decorations` adds a title above and a word list below the frame, drawn with `cv2.putText`.
  - `place_in_scene(sheet, corners, rot_deg=0.0, tilt_deg=0.0, scale=1.0, size=(1280, 720), seed=0) -> tuple[np.ndarray, np.ndarray, np.ndarray]` returns a BGR frame on a textured brown background, the true corners in the frame and the true sheet→frame homography.
  - `EXAMPLE_1_ROWS`, `EXAMPLE_2_ROWS` ground truth for the two example sheets:

```python
EXAMPLE_1_ROWS = ["ELSBKQGBCN", "NGCHCERNBS", "DHDUUSRBSS", "MBHEBRMNEJ", "CAMERAROEN",
                  "PERDTESIJL", "IRVRTFDSSS", "XUILGLDIRW", "EXICSBTVGP", "LFVRRENROC"]
EXAMPLE_2_ROWS = ["MQLEXVGIOCAH", "TOADICWPNOAQ", "UXNSCLYBGRZB", "SLIVFATGXNLS",
                  "YOLSJVMKSECP", "NFWPSEZEORVU", "FFZFRKGVRXQL", "GLEXIPSDIADE",
                  "CDNBSISREISN", "KDLJRJTYORGR", "IEDTZADWZPHE", "KREXMFILTERK"]
EXAMPLE_WORDS = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE", "ROBOT"]
# Expected on both sheets: all found except ROBOT.
```

- [ ] **Step 1:** Rename the project to `ar-wordsearch` in `pyproject.toml`, add dev group `pytest`; write `requirements.txt` (`numpy`, `opencv-python`) and `requirements-dev.txt`; remove `main.py`; unzip `Examples.zip` into `data/examples/`.
- [ ] **Step 2:** Create the package skeleton and `types.py` exactly as above. `__main__.py` parses `--source`, `--words`, `--mirror`, `--debug`, `--report PATH`, `--max-frames N`, `--no-display` and for now prints the parsed arguments.
- [ ] **Step 3:** Write and run `tools/make_templates.py`; commit the `.npz`.
- [ ] **Step 4:** Write `tests/test_synth.py`: `render_sheet(EXAMPLE_1_ROWS)` returns corners forming an axis-aligned rectangle whose width/height ratio is `cols/rows`; `place_in_scene(..., rot_deg=30)` returns `H` that maps sheet corners to the returned frame corners within 1e-3 px; frame shape is `(720, 1280, 3)`.
- [ ] **Step 5:** Implement `tests/synth.py`; run `uv run pytest tests/test_synth.py -v` → PASS; run `uv run python -m ar_wordsearch --source 0 --words data/examples/words.txt` → prints arguments.
- [ ] **Step 6:** Create `AI_LOG.md` with one section per task and its first entry; commit.

---

## T1: Video Pipeline and Preprocessing

### T1.1 Video source and timing

**Files:** Create `ar_wordsearch/video.py`, `tests/test_video.py`.

**Produces:**
- `class VideoSource(source: str | int, max_side: int = 1280)` with `read() -> tuple[bool, np.ndarray | None]`, `release()`, context-manager support, attributes `kind: "camera" | "video" | "images"` and `is_live: bool`. A digit string or int is a camera index (requested at 1280×720); a directory is an image folder (sorted `png/jpg/jpeg/bmp`); anything else is a video file. Frames whose longer side exceeds `max_side` are downscaled to it; nothing is upscaled. Raises `SourceError(message)` if the source cannot be opened.
- `class FpsMeter(window: int = 30)` with `tick()`, `fps: float` (rolling), `median_fps: float` (over the whole run, from per-frame intervals).
- `class StageTimer` with `stage(name)` context manager, `last_ms: dict[str, float]`, `summary() -> dict[str, float]` (median ms per stage).

- [ ] **Tests:** folder source yields the files in sorted order then `(False, None)`; a 5-frame video written with `cv2.VideoWriter` into `tmp_path` yields 5 frames; a 2560×1440 image comes back 1280×720; `VideoSource("missing.mp4")` raises `SourceError`; `StageTimer` records two named stages with positive values; `FpsMeter` fed 10 ticks at a fake 50 ms spacing (inject clock) reports `median_fps == pytest.approx(20)`.
- [ ] **Implement**, run tests → PASS, log, commit.

### T1.2 Preprocessing primitives

**Files:** Create `ar_wordsearch/preprocess.py`, `tests/test_preprocess.py`.

**Produces:**
- `downscale(img, width: int = 640) -> tuple[np.ndarray, float]` (image, scale factor full/small).
- `denoise(gray, method: str = "gaussian", k: int = 5) -> np.ndarray`, methods `"gaussian" | "median" | "bilateral" | "none"`.
- `binarize(gray, method: str = "adaptive", block: int = 31, C: int = 10) -> np.ndarray`, methods `"otsu" | "adaptive"`; output ink = 255.
- `normalize_background(gray, ksize: int = 51) -> np.ndarray`: divide by a large-kernel morphological-closing estimate of the paper, rescale to 0–255.
- `clahe(gray, clip: float = 2.0, tile: int = 8) -> np.ndarray`.
- `sharpness(gray) -> float`: variance of the Laplacian.
- `psnr(ref, img) -> float`.
- Degradations for experiments: `add_gaussian_noise(img, sigma, seed)`, `add_salt_pepper(img, amount, seed)`, `motion_blur(img, length: int, angle_deg: float)`, `add_illumination_gradient(img, strength: float, angle_deg: float)`.

- [ ] **Tests:** `psnr(a, a) == inf`; `psnr` of an image and the same image +10 gray levels equals `20*log10(255/10)` within 1e-6; median filter raises PSNR on salt-and-pepper noise more than gaussian filter does; on a synthetic sheet with `add_illumination_gradient(strength=0.6)`, adaptive binarization keeps ink fraction inside the frame within ±30 % of the clean sheet while Otsu does not; `motion_blur(length=15)` lowers `sharpness` by more than half; `downscale` of 1280×720 returns 640×360 and scale 2.0.
- [ ] **Implement**, run → PASS, log, commit.

### T1.3 Live loop shell

**Files:** Create `ar_wordsearch/app.py`; modify `ar_wordsearch/__main__.py`; create `tests/test_app_shell.py`.

**Produces:** `run(args) -> int` — opens `VideoSource`, loops, and for now shows the frame with an FPS counter and per-stage times. Keys: `q`/`Esc` quit, `Space` pause, `s` save snapshot to `data/snapshots/snap_<timestamp>.png` (raw frame, without drawings), `d` toggle debug, `r` reset (wired in T5.5). `--no-display` skips the window; `--max-frames N` stops after N frames; `--report PATH` writes `{"median_fps", "frames", "stage_ms"}` as JSON at exit. Returns 0 on normal end, 2 on `SourceError` with a one-line message on stderr.

- [ ] **Tests:** `run` on `data/examples` as an image folder with `--no-display --report tmp.json` returns 0 and the report's `frames` equals the number of image files in that folder (4); `run` with a missing source returns 2 and prints no traceback.
- [ ] **Implement**, run → PASS; manual check with `uv run python -m ar_wordsearch --source 0 --words data/examples/words.txt`; log, commit.

### T1.4 Experiments: noise, blur, thresholding, live snapshots

**Files:** Create `experiments/exp_filters.py`, `experiments/exp_threshold.py`, `experiments/exp_snapshots.py`, `data/snapshots/README.md`.

Reading-accuracy columns need the reader from T3.2, so each script computes the PSNR/time columns now and the accuracy column once `reader` exists (script checks for it). Re-run at the end of T3.

- [ ] **`exp_filters.py`** → `results/filters.csv`. For noise ∈ {gaussian σ=10, 20; salt-pepper 2 %, 5 %; motion blur length 7, 15} × filter ∈ {none, gaussian, median, bilateral}: PSNR against the clean frame, ms per 1280×720 frame (median of 20), letter accuracy on 5 synthetic scenes.
- [ ] **`exp_threshold.py`** → `results/threshold.csv`. Otsu vs adaptive vs adaptive-after-`normalize_background` for illumination gradient strength ∈ {0, 0.3, 0.6, 0.9}: letter accuracy and grid-detection success.
- [ ] **`exp_snapshots.py`** → `results/snapshots.json`. Reads `data/snapshots/*.png` with a sibling `<name>.json` holding `{"rows": [...]}` ground truth; reports per-image and overall letter accuracy and words found.
- [ ] **Human:** print `data/examples/example_1.png`, capture ~10 snapshots with key `s` at different rotations, distances and lighting, write the ground-truth json files (`data/snapshots/README.md` documents the format).
- [ ] Log, commit scripts and results.

---

## T2: Grid Detection and Perspective Transform

### T2.1 Grid frame candidates, selection and rejection

**Files:** Create `ar_wordsearch/grid_detect.py`, `tests/test_grid_detect.py`.

**Consumes:** `preprocess.downscale`, `binarize`, `normalize_background`.

**Produces:**
- `order_corners(pts) -> np.ndarray` — sorts 4 points clockwise around their centroid, starting from the one with the smallest `x + y`. (Which side is the real top is decided in T3.5; frame-to-frame identity during motion is kept by the tracker in T4.2, not by this function.)
- `find_quad_candidates(binary) -> list[np.ndarray]` — `findContours` with `RETR_TREE`, `approxPolyDP` at 2 % of perimeter, keep convex 4-point polygons with area ≥ 3 % of the image, no vertex within 3 px of the image border, opposite-side length ratio ≤ 3. For a nested near-concentric pair (child area 80–99 % of parent) keep only the child: it is the inner edge of the black frame.
- `score_candidate(gray, quad) -> float` — warp the quad to 320×320, binarize, remove long lines (T2.3 helper), take row and column ink profiles and return `min(row_contrast, col_contrast)` from `grid_layout.count_lines`. The sheet outline contains title and word list, so its profiles are not periodic and it scores low.
- `detect_grid(frame_bgr) -> GridDetection | None` — runs on the 640-wide copy, picks the candidate with the highest score (not the largest area), returns `None` when the best score is below `config.GRID_MIN_SCORE` (start 0.35), scales corners back to full resolution.

- [ ] **Tests:**
  - `order_corners` on the 4 corners of a rectangle in each of the 24 permutations returns the same clockwise array.
  - Synthetic scene with decorations at rot ∈ {0, 30, 90, 200}, tilt ∈ {0, 30}: `detect_grid` corners match the true inner corners (as a set, nearest-corner pairing) within 4 px.
  - The chosen quad is the grid frame, not the paper: its area is less than 70 % of the paper quad area.
  - Rejection: blank textured background → `None`; a paper filled with `cv2.putText` paragraphs inside a rectangle border → `None`; a paper with a border and nothing inside → `None`.
  - Review Focus 3: scene shifted so one grid corner is outside the frame → `None`.
  - `data/examples/example_2.jpg` → detection is not `None` and its area is within 15 % of the quad `[(447,136),(893,203),(841,678),(360,602)]` (read off the image by eye; re-measure when writing the test).
- [ ] **Implement**, run → PASS, log, commit.

### T2.2 Sub-pixel corners and perspective warp

**Files:** Modify `ar_wordsearch/grid_detect.py`; create `ar_wordsearch/grid_layout.py`, `tests/test_grid_layout.py`.

**Produces:**
- `refine_corners(gray_full, corners) -> np.ndarray` — `cv2.cornerSubPix`, window 11, at full resolution; a refined corner that moved more than 6 px is discarded in favor of the original. Called at the end of `detect_grid`.
- `make_layout(corners, rows: int, cols: int, cell_px: int = config.CELL_PX) -> GridLayout` — `getPerspectiveTransform` from corners to `(0,0),(W,0),(W,H),(0,H)` with `W = cols*cell_px`, `H = rows*cell_px`; stores `H` and `H_inv`.
- `warp_grid(img, layout, cell_px: int | None = None) -> np.ndarray` — `warpPerspective`; a different `cell_px` rescales the transform (used for the 16 px occlusion warp and the 32 px overlay canvas).
- `scaled_H_inv(layout, cell_px: int) -> np.ndarray` — warp-at-`cell_px` → frame.

- [ ] **Tests:** after refinement, corner error against synthetic truth is < 1.0 px at rot 17°, tilt 25°; `layout.H @ layout.H_inv` is the identity within 1e-6 after normalization; warping a synthetic scene and comparing against the original sheet interior resized to the same size gives PSNR > 20 dB; `warp_grid(..., cell_px=16)` has shape `(rows*16, cols*16)`.
- [ ] **Implement**, run → PASS, log, commit.

### T2.3 Number of rows and columns

**Files:** Modify `ar_wordsearch/grid_layout.py`, `tests/test_grid_layout.py`.

**Produces:**
- `remove_long_lines(binary) -> np.ndarray` — subtracts the morphological opening with a horizontal and a vertical line kernel of half the image side, so printed cell lines (if any) do not count as ink.
- `count_lines(profile: np.ndarray, lo: int = 8, hi: int = 16) -> tuple[int, float]` — for each `n` in `lo..hi` with period `p = len(profile)/n`: contrast = (mean of the profile in the middle 40 % of each period) − (mean in the 20 % around each boundary), normalized by the profile mean. Returns the best `n` and its contrast. A grid with `n` letters has ink at centers and gaps at boundaries only for the true `n`; `2n` and `n/2` put samples on the wrong phase.
- `estimate_grid_size(gray_full, corners) -> tuple[int, int] | None` — warp to 640×640, `normalize_background`, binarize, `remove_long_lines`, column profile → cols, row profile → rows; `None` if either contrast is below `config.COUNT_MIN_CONTRAST` (start 0.5).
- `build_layout(gray_full, corners) -> GridLayout | None` — `estimate_grid_size` then `make_layout`, giving square cells.

- [ ] **Tests:** square synthetic grids of every size 8..16 with random letters (3 seeds each) → exact `(n, n)`; non-square `rows=9, cols=14` → `(9, 14)`; same with `gridlines=True` → unchanged; a grid whose rows are mostly thin letters (`"IIIILLLLJJ"` ×10) → `(10, 10)`; `example_1.png` → `(10, 10)`; `example_2.jpg` → `(12, 12)`.
- [ ] **Implement**, run → PASS, log, commit.

### T2.4 Cell map and neighbors

**Files:** Modify `ar_wordsearch/grid_layout.py`, `tests/test_grid_layout.py`.

**Produces:**
- `neighbors(row, col, rows, cols) -> tuple[tuple[int, int], ...]`.
- `build_cell_map(layout) -> dict[tuple[int, int], Cell]` — `center_warp = ((col+0.5)*cell_px, (row+0.5)*cell_px)`; `center_frame` via `cv2.perspectiveTransform` with `H_inv`.
- `rotate_layout(layout, k: int) -> GridLayout` — `k` clockwise quarter turns: rolls the corner order by `k`, swaps `rows`/`cols` when `k` is odd, rebuilds `H`. After it, "row 0" is the new top.

- [ ] **Tests:** interior cell has 8 neighbors, edge 5, corner 3; cell (5, 6) on a 12×12 grid has exactly `{(4,5),(4,6),(4,7),(5,5),(5,7),(6,5),(6,6),(6,7)}`; `center_frame` of every cell on a tilted synthetic scene is within 1.5 px of the true letter-cell center projected with the true homography; Review Focus 4: `rotate_layout(layout_9x14, 1)` has `rows=14, cols=9` and its warp equals `np.rot90(original_warp, k=-1)` (PSNR > 30 dB); `rotate_layout(l, 4)` equals `l`.
- [ ] **Implement**, run → PASS, log, commit.

---

## T3: Letter Recognition and Word Search

### T3.1 Templates and glyph normalization

**Files:** Create `ar_wordsearch/templates.py`, `tests/test_templates.py`.

**Produces:**
- `@dataclass TemplateSet: letters: np.ndarray (N,) str; fonts: np.ndarray (N,) str; glyphs: np.ndarray (N,32,32) uint8; matrix: np.ndarray (N,1024) float32` — each `matrix` row is the glyph flattened, mean-subtracted and L2-normalized.
- `load_templates(exclude_fonts: tuple[str, ...] = ()) -> TemplateSet` (exclusion is for leave-one-font-out evaluation).
- `extract_glyph(cell_gray) -> tuple[np.ndarray, tuple[int, int, int, int]] | None` — Otsu inside the cell, `connectedComponentsWithStats`, drop components touching the cell border or smaller than 1.5 % of the cell area, keep the largest; returns its mask and bounding box, or `None`.
- `normalize_glyph(mask, bbox) -> np.ndarray` — crop to bbox, scale the longer side to 28 px preserving aspect, center on 32×32 (same recipe as `tools/make_templates.py`).

- [ ] **Tests:** `load_templates()` has ≥ 4 distinct fonts and 26 letters per font; every `matrix` row has norm 1 and mean 0 within 1e-5; `extract_glyph` on a cell containing a letter plus a strip of frame ink at the border returns only the letter; on a blank cell returns `None`; `normalize_glyph` of a rendered `I` is taller than wide (aspect kept), and of a 2×-scaled copy of the same letter is equal within PSNR > 25 dB.
- [ ] **Implement**, run → PASS, log, commit.

### T3.2 Letter reader (template matching)

**Files:** Create `ar_wordsearch/reader.py`, `tests/test_reader.py`.

**Produces:**
- `ncc_scores(glyph, templates) -> np.ndarray (N,)` — `templates.matrix @ v` with `v` the flattened, zero-mean, unit-norm glyph. This is `cv2.matchTemplate(..., TM_CCOEFF_NORMED)` for equal-size images, computed for all templates in one product.
- `read_cell(cell_gray, templates) -> CellRead` — per-letter score = max over fonts; best 3 letters as `candidates`; `CellRead("?", 0.0, ())` when no glyph.
- `read_grid(warp_gray, layout, templates) -> list[list[CellRead]]`.
- `letters_of(reads) -> list[str]` — one string per row.

- [ ] **Tests:** `ncc_scores` equals `cv2.matchTemplate(glyph, t, cv2.TM_CCOEFF_NORMED)` for 5 random templates within 1e-4; each template glyph read back gives its own letter with confidence > 0.99; candidates are 3 distinct letters in descending score; Review Focus 5: blank cell → `("?", 0.0, ())`; end to end on `example_1.png` (`detect_grid` → `build_layout` → `warp_grid` → `read_grid`) → `letters_of == EXAMPLE_1_ROWS`; on `example_2.jpg` ≥ 140 of 144 letters correct before T3.3; `read_grid` on a 16×16 warp takes < 30 ms.
- [ ] **Implement**, run → PASS, log, commit.

### T3.3 Confusion matrix and second feature

**Files:** Create `ar_wordsearch/features.py`, `experiments/exp_confusion.py`, `tests/test_features.py`; modify `ar_wordsearch/reader.py`.

**Produces:**
- `count_holes(mask) -> int` — number of background components not connected to the border.
- `shape_features(mask, bbox) -> dict` — `holes`, `aspect` (bbox width/height), `bottom_right_ink` (ink fraction in the lower-right 30 % square, separates Q from O), `left_edge_straightness` (std of the leftmost ink column per row, separates D from O), `bottom_width_ratio` (ink width at 90 % height / at 50 % height, separates U from V), `foot_ratio` (ink width in the bottom 15 % / top 15 %, separates L from I).
- `rerank(read: CellRead, feats: dict) -> CellRead` — applied only when the top-two margin is below `config.RERANK_MARGIN` (start 0.06) and both letters belong to one confusable group (`OQD`, `IL`, `UV`, `CG`, plus any found by the experiment); swaps to the candidate whose feature rule holds. `read_cell` calls it.
- `experiments/exp_confusion.py` → `results/confusion.csv`, `results/confusion_summary.json`: leave-one-font-out over the 9 fonts, each letter rendered into synthetic scenes at 3 tilts × 3 blur/noise levels; writes the 26×26 confusion matrix, overall accuracy with and without `rerank`, the top confused pairs, and saves crops of misread cells to `results/errors/` for the five-error analysis in the report.

- [ ] **Tests:** holes: `B`→2, `O`,`D`,`Q`,`A`,`P`,`R`→1, `C`,`I`,`L`,`U`,`V`→0 for every font in the set; `rerank` turns `CellRead("O", .81, (("O",.81),("Q",.80),("G",.68)))` with Q-like features into `Q` and keeps the scores re-sorted; leaves it untouched when the margin is 0.2; never introduces a letter outside the original candidates.
- [ ] **Implement**, run tests → PASS; run the experiment; write the five analysed errors into `report/report.md` notes; log, commit.

### T3.4 Search engine (exact and tolerant)

**Files:** Create `ar_wordsearch/search.py`, `tests/test_search.py`.

**Produces:**
- `load_words(path) -> list[str]` — UTF-8 with optional BOM, strip, uppercase, drop empty lines and duplicates, keep order.
- `DIRECTIONS: tuple[tuple[int, int], ...]` — the 8 `(drow, dcol)` pairs.
- `find_exact(grid: list[str], word: str) -> list[Occurrence]` — all occurrences; two occurrences covering the same set of cells (a palindrome read both ways) count once, keeping the one whose start comes first in row-major order.
- `find_tolerant(reads: list[list[CellRead]], word: str) -> Occurrence | None` — runs only when exact search finds nothing. Allows up to `1` substitution for words of length ≤ 4 and `2` otherwise. A cell may be substituted only if it is low-confidence (`confidence < config.LOW_CONF` (start 0.90) or top-two margin < `config.LOW_MARGIN` (start 0.05)) **and** the needed letter is its 2nd or 3rd candidate. Among several matches: fewest substitutions, then highest summed candidate score. `?` cells never match.
- `solve(reads, words) -> list[WordResult]` — status `"found"` (exact), `"uncertain"` (tolerant), `"missing"`.

- [ ] **Tests:**
  - On `EXAMPLE_1_ROWS` and `EXAMPLE_2_ROWS` (wrapped as perfect-confidence reads): 8 words found, `ROBOT` missing; `CAMERA` on sheet 1 has start `(4,0)`, direction `(0,1)`; `CORNER` start `(9,9)`, direction `(0,-1)`; `VISION` start `(8,7)`, direction `(-1,0)`.
  - All 8 directions on a hand-built 5×5 grid.
  - Word present twice in the grid → 2 occurrences; crossing words share a cell and both are found; palindrome `LEVEL` placed once → exactly 1 occurrence; single-row palindrome grid does not double count.
  - Word longer than both grid dimensions → missing, no exception.
  - Review Focus 1: file `"﻿camera\n\n Pixel \nCAMERA\n"` → `["CAMERA", "PIXEL"]`.
  - Tolerant: the spec's figure — cells read `O` with candidates `(O .85, G .82, B .71)` and `(O .81, Q .80, G .68)` inside an otherwise correct word → status `"uncertain"`, 2 substitutions listed. Same grid but the wrong cell has confidence 0.99 and margin 0.3 → missing. Needed letter not among the 3 candidates → missing. 3 substitutions needed → missing. 4-letter word needing 2 → missing.
  - Review Focus 5: a `?` cell on the word's path → missing for both searches.
  - `solve` on a 16×16 grid with 10 words takes < 5 ms.
- [ ] **Implement**, run → PASS, log, commit.

### T3.5 Orientation

**Files:** Create `ar_wordsearch/orientation.py`, `tests/test_orientation.py`.

**Consumes:** `rotate_layout`, `warp_grid`, `read_grid`, `solve`.

**Produces:** `choose_orientation(gray_full, layout, templates, words) -> tuple[GridLayout, list[list[CellRead]], list[WordResult]]` — for `k` in 0..3: rotate, warp, read, solve. Pick the rotation with the most non-missing words (exact counts 1, uncertain 0.5); break ties with mean confidence. Confidence alone is not used first because N, S, Z, H, O, X, I survive a 180° turn.

- [ ] **Tests:** synthetic scene built from `EXAMPLE_1_ROWS` at rot ∈ {0, 90, 180, 270, 135}: returned letters equal `EXAMPLE_1_ROWS` and 8 words are found; a grid made only of `"NSZHOXI"` letters with two listed words, rotated 180°, is still resolved by word count; Review Focus 4: a 9×14 synthetic grid at 90° comes back as 9 rows × 14 cols with correct letters.
- [ ] **Implement**, run → PASS, log, commit.

### T3.6 Still-image solver checkpoint

**Files:** Create `ar_wordsearch/pipeline.py` (first version), `tests/test_pipeline_still.py`.

**Produces:** `solve_still(frame_bgr, words, templates) -> tuple[GridLayout, list[list[CellRead]], list[WordResult]] | None` — `detect_grid` → `build_layout` → `choose_orientation`. Reused by the live pipeline for the READ state.

- [ ] **Tests:** `example_1.png` and `example_2.jpg` → 8 found, `ROBOT` missing, letters equal ground truth (sheet 2: after T3.3, 144/144); a frame with no grid → `None`.
- [ ] **Implement**, run → PASS; re-run T1.4 experiments to fill accuracy columns; log, commit.

---

## T4: Tracking and Robustness

### T4.1 State machine

**Files:** Create `ar_wordsearch/state_machine.py`, `tests/test_state_machine.py`.

**Produces:**
- `class State(Enum): SEARCH, LOCK, READ, TRACK, LOST`.
- `@dataclass Signals: grid_detected: bool = False; steady: bool = False; read_done: bool = False; track_ok: bool = True; lost_frames: int = 0; sheet_changed: bool = False; reset: bool = False`.
- `next_state(state: State, s: Signals) -> State`:

| From | Condition | To |
|---|---|---|
| any | `reset` | SEARCH |
| SEARCH | `grid_detected` | LOCK |
| LOCK | not `track_ok` | SEARCH |
| LOCK | `steady` | READ |
| READ | not `track_ok` | LOST |
| READ | `read_done` | TRACK |
| TRACK | `sheet_changed` | SEARCH |
| TRACK | not `track_ok` | LOST |
| LOST | `track_ok` (re-acquired, same sheet) | TRACK |
| LOST | `lost_frames >= config.LOST_MAX_FRAMES` (start 10) | SEARCH |

- [ ] **Tests:** one test per table row, plus: no row matches → state unchanged; the happy path SEARCH→LOCK→READ→TRACK→LOST→SEARCH.
- [ ] **Implement**, run → PASS, log, commit.

### T4.2 Pose tracking

**Files:** Create `ar_wordsearch/tracker.py`, `tests/test_tracker.py`.

**Produces:**
- `@dataclass TrackResult: ok: bool; corners: np.ndarray; inliers: int; inlier_ratio: float; reproj_err: float`.
- `class PoseTracker`:
  - `start(gray, corners)` — stores the key frame; `goodFeaturesToTrack` (max 300, quality 0.01, min distance 7) restricted to the quad dilated by 15 % (letters, frame and nearby print give the corners).
  - `update(gray) -> TrackResult` — `calcOpticalFlowPyrLK` previous→current (window 21, 3 levels) with a forward-backward check (> 1 px rejected); `findHomography(key_pts, cur_pts, RANSAC, 3.0)`; corners = key corners through that homography; `reproj_err` = median inlier residual. `ok` is false when inliers < `TRACK_MIN_INLIERS` (start 40), inlier ratio < 0.5, `reproj_err` > 2.0 px, the quad is non-convex, or a corner leaves the frame. Outliers are dropped; when live points fall below 150 they are replenished from the current frame and mapped back to key-frame coordinates with the current homography.
  - Works on the 640-wide gray; corners are returned in full-frame px.
- `class CornerSmoother(alpha: float = 0.5, snap_px: float = 8.0)` — `update(corners) -> corners` exponential smoothing; if the mean corner jump exceeds `snap_px` the filter snaps to the measurement (no lag on fast motion); `reset()`.

- [ ] **Tests:** a 40-frame synthetic sequence from `place_in_scene` with rotation 0→20°, tilt 0→15° and a small translation: every `update` is `ok` and corner error stays < 3 px; a jump to a different scene → `ok == False`; a black rectangle covering 25 % of the grid cells for 20 frames → still `ok`, error < 4 px; a corner moving out of the frame → `ok == False`; `CornerSmoother` on static corners with ±1 px noise cuts corner standard deviation by more than half, and follows a 50 px jump within one update.
- [ ] **Implement**, run → PASS, log, commit.

### T4.3 Temporal stability

**Files:** Create `ar_wordsearch/stability.py`, `tests/test_stability.py`.

**Produces:**
- `class SteadyGate(move_px: float = 2.0, frames: int = 5, min_sharpness: float = config.SHARP_MIN)` — `update(corners, sharpness) -> bool`: true after `frames` consecutive frames with mean corner motion below `move_px` and sharpness above the threshold. `min_sharpness` is relative: 60 % of the running maximum sharpness seen for this sheet, floor `SHARP_MIN` (start 40).
- `class LetterVoter(rows, cols, needed: int = 5)` — `add(reads)` accumulates per-cell candidate scores; `ready: bool` after `needed` reads; `result() -> list[list[CellRead]]` (letter = highest summed score; confidence and candidates from the mean scores).
- `sheet_changed(voted: list[str], fresh: list[list[CellRead]], occluded: np.ndarray, min_conf: float = 0.9, ratio: float = 0.3) -> bool` — among non-occluded cells freshly read with high confidence, true when more than `ratio` disagree with the voted letters.

- [ ] **Tests:** gate stays false during motion, turns true on the 5th still, sharp frame and false again on a blurred frame; voter: a cell read as `O,Q,Q,O,Q` with close scores resolves to `Q`; `ready` only after 5 adds; `sheet_changed` is false with 3 % disagreement, false when all disagreeing cells are occluded, true for a different letter matrix.
- [ ] **Implement**, run → PASS, log, commit.

### T4.4 Occlusion mask and lighting robustness

**Files:** Create `ar_wordsearch/occlusion.py`, `tests/test_occlusion.py`; modify `ar_wordsearch/reader.py` (apply `normalize_background` to the warp before reading).

**Produces:** `class OcclusionMask(rows, cols, diff_thresh: float = 25.0, frames: int = 2)` — `set_reference(warp_small)` (16 px/cell, background-normalized gray, taken when READ completes); `update(warp_small) -> np.ndarray` bool `(rows, cols)`: a cell is occluded when its mean absolute difference from the reference exceeds `diff_thresh` for `frames` consecutive updates; `fraction: float`.

- [ ] **Tests:** identical warp → all false; a skin-colored blob over 25 % of cells → exactly those cells (±1-cell border) true after 2 updates; a global brightness change of −40 gray levels and a soft shadow gradient → < 5 % of cells flagged (thanks to normalization); reader accuracy on synthetic scenes with illumination gradient 0.6 is ≥ 98 %.
- [ ] **Review Focus 3 test (pipeline level, lives in `tests/test_pipeline_live.py` created in T5.4):** sheet slides partly out of the frame → state becomes LOST then SEARCH, no overlay is drawn.
- [ ] **Implement**, run → PASS, log, commit.

### T4.5 Experiments: limits and detection ratio

**Files:** Create `experiments/exp_limits.py`, `experiments/exp_tracking.py`.

- [ ] **`exp_limits.py`** → `results/limits.csv`: synthetic sweep of scale (cell size 40 → 8 px in the frame) and tilt (0 → 75° in 5° steps), 3 seeds each; records letter accuracy and words found; reports the smallest cell size and largest tilt with 100 % correct words. Accepts `--snapshots DIR` to run the same measurement on live captures.
- [ ] **`exp_tracking.py`** → `results/tracking.json`: runs the full pipeline (after T5.4) on a synthetic static-scene video and a moving one; reports median FPS, per-stage median ms, and `full_detections / frames` (must be ≤ 0.20 on the static scene).
- [ ] **Human:** repeat the cell-size and tilt measurement with the printed sheet and note the values for the report.
- [ ] Log, commit.

---

## T5: AR Projection and Final Integration

### T5.1 Overlay layer

**Files:** Create `ar_wordsearch/overlay.py`, `tests/test_overlay.py`.

**Produces:**
- `PALETTE: tuple[tuple[int, int, int], ...]` — 10 distinct BGR colors; `color_for(index) -> tuple`; `MISSING_COLOR` gray.
- `render_canvas(rows, cols, results: list[WordResult], cell_px: int = 32) -> np.ndarray` — BGRA `(rows*cell_px, cols*cell_px, 4)`, transparent background; for each occurrence of each non-missing word one `cv2.line` from the first to the last cell center, thickness `0.62*cell_px`, `LINE_AA` (OpenCV thick lines have round ends); alpha 255 where drawn. Word `i` uses `color_for(i)` (index in the words file, so colors are stable).
- `class CanvasCache` — `get(rows, cols, results) -> np.ndarray`: re-renders only when `results` differ from the last call.

- [ ] **Tests:** canvas for `CAMERA` on sheet 1 has alpha > 0 at the centers of cells (4,0)…(4,5) and alpha 0 at (4,7) and (2,2); the two ends are round (pixel at the corner of the end cell's bounding square is transparent); two crossing words both keep their own color away from the crossing; missing words draw nothing; `CanvasCache` returns the identical array object for equal results and a new one when a status changes.
- [ ] **Implement**, run → PASS, log, commit.

### T5.2 Projection onto the frame

**Files:** Modify `ar_wordsearch/overlay.py`, `tests/test_overlay.py`.

**Produces:**
- `mask_occluded(canvas, occluded: np.ndarray, cell_px: int) -> np.ndarray` — copy with alpha 0 over occluded cells.
- `project_overlay(frame, canvas, H_inv_canvas, alpha: float = 0.45) -> np.ndarray` — `warpPerspective` of the canvas into frame coordinates, limited to the bounding rectangle of the projected quad, alpha-blended in place.
- `reprojection_error(H, src_pts, dst_pts) -> float` — mean distance in px.

- [ ] **Tests:** on a synthetic scene at rot 40°, tilt 30° with the true layout, the blended color change is centered on the true frame position of each word cell (pixel at each projected cell center changed, pixel two cells away unchanged); with a cell occluded, the frame pixel at its center is untouched; pixels outside the projected quad are bit-identical to the input; `reprojection_error` of the detected layout's corners against the true corners is < 2 px; projecting a 16×16 canvas on a 1280×720 frame takes < 8 ms.
- [ ] **Implement**, run → PASS, log, commit.

### T5.3 Status bar

**Files:** Modify `ar_wordsearch/overlay.py`, `tests/test_overlay.py`.

**Produces:** `draw_status_bar(frame, results, state: State, fps: float) -> None` — a semi-opaque dark strip along the bottom of the frame itself: `FOUND n/m`, one chip per found word in its line color, uncertain words in their color with a trailing `?`, missing words as gray outlined chips, the state name and FPS at the right. Chips wrap to a second row when needed.

- [ ] **Tests:** frame shape unchanged; pixels above the bar are untouched; a chip-colored pixel exists for each found word and none for a missing word's palette color; 10 long words do not raise and stay inside the frame width.
- [ ] **Implement**, run → PASS, log, commit.

### T5.4 Live pipeline

**Files:** Modify `ar_wordsearch/pipeline.py`; create `tests/test_pipeline_live.py`.

**Consumes:** everything above.

**Produces:** `class Pipeline(words: list[str], templates: TemplateSet, debug: bool = False)` with `process(frame_bgr) -> np.ndarray` (annotated frame), `reset()`, `state: State`, `results: list[WordResult]`, `stats: dict` (`frames`, `full_detections`, stage timings). Per state:

| State | Work per frame |
|---|---|
| SEARCH | `detect_grid` on the downscaled frame; on success start `PoseTracker`. Counts as a full detection. |
| LOCK | track; feed `SteadyGate`; when steady, `build_layout`. |
| READ | track; on sharp frames `choose_orientation` once, then `read_grid` into `LetterVoter` for the remaining votes; when ready, `solve` (only if the letter matrix differs from the last solved one), set the occlusion reference. |
| TRACK | track → `CornerSmoother` → `make_layout`; 16 px warp → `OcclusionMask`; cached canvas → `mask_occluded` → `project_overlay`; every `VERIFY_EVERY` (start 30) frames one full detection to correct drift and one `sheet_changed` check on a sharp frame. |
| LOST | keep trying `PoseTracker.update` and `detect_grid`; no overlay; after `LOST_MAX_FRAMES` back to SEARCH and clear results. |

The status bar is drawn in every state. Debug mode adds candidate quads, tracked points, the small warp with read letters and confidences, and stage times.

- [ ] **Tests** (synthetic videos built frame by frame with `place_in_scene`):
  - Static 60-frame scene from `EXAMPLE_1_ROWS`: state sequence visits SEARCH, LOCK, READ, TRACK in order; final results are 8 found + `ROBOT` missing; `stats["full_detections"] / stats["frames"] <= 0.20`.
  - Moving scene (rotation + tilt sweep): stays in TRACK after the first read, results unchanged, solve called once.
  - Occluding rectangle over 25 % of cells during TRACK: state stays TRACK; overlay pixels at occluded cell centers equal the input frame.
  - Review Focus 3: sheet slides out of the frame → LOST then SEARCH, results cleared, no overlay drawn.
  - Sheet swapped for a different letter matrix at the same pose → back to SEARCH within 2 × `VERIFY_EVERY` frames, then new results.
  - Motion-blurred frames (`motion_blur(length=25)`) during LOCK → READ does not start until sharp frames return.
  - Words file with a word absent from the grid never yields `found` or `uncertain` for it across 100 noisy frames.
- [ ] **Implement**, run → PASS, log, commit.

### T5.5 Application integration

**Files:** Modify `ar_wordsearch/app.py`, `ar_wordsearch/__main__.py`, `README.md`; create `tests/test_app.py`.

**Produces:** final `run(args)`: loads words (error and exit code 2 if the file is missing or empty), flips the frame first when `--mirror`, runs `Pipeline.process`, shows the single annotated window; keys `q`/`Esc`, `Space`, `s`, `d` (debug), `r` (`Pipeline.reset`); `--report` JSON gains `full_detection_ratio`, `stage_ms`, `median_fps`.

- [ ] **Tests:** `run` on a synthetic video file with `--no-display --report` returns 0, and the report has `median_fps >= 15` and `full_detection_ratio <= 0.2`; Review Focus 2: missing words file → exit code 2 with a one-line message; video that ends → exit code 0; `--mirror` on a horizontally flipped synthetic video gives the same found words as the unflipped video without the flag.
- [ ] **Manual:** `uv run python -m ar_wordsearch --source 0 --words data/examples/words.txt` with the printed sheet: lines stick to the letters while rotating, tilting and moving; a hand over the sheet cuts the lines; `r` restarts; `d` shows debug views; FPS ≥ 15.
- [ ] **Experiment:** `experiments/exp_projection.py` → `results/projection.csv`: reprojection error at the 4 grid corners over rot × tilt on synthetic scenes (true homography known).
- [ ] **Implement**, run full suite `uv run pytest -q` → PASS, log, commit.

---

## Deliverables

**Files:** `README.md`, `requirements.txt`, `report/report.md`, `AI_LOG.md`, `results/*`, `data/snapshots/*`.

- [ ] `README.md`: install (`pip install -r requirements.txt`), run command, keys, flags, module map, how to run tests and experiments, how templates were generated.
- [ ] `report/report.md` (3–5 pages when exported): method per task, experiment tables from `results/`, the five analysed reading errors, measured limits (minimum cell px, maximum tilt, FPS, detection ratio, reprojection error), honest system limits. Section "member contributions" left for the team.
- [ ] `AI_LOG.md` complete for every task: request, accepted, rejected.
- [ ] **Human:** export the report to PDF, record the 2–4 minute continuous screen recording on a live camera, add snapshots.

---

## T6 (Optional): Core Vision Algorithms from Scratch

Separate from the app; NumPy only inside each module, no call to the matching OpenCV function. Each is compared with OpenCV on project images. Files under `ar_wordsearch/scratch/`, tests in `tests/test_scratch_*.py`, comparison script `experiments/exp_scratch.py` → `results/scratch.csv`, written answers in `report/t6_answers.md`.

| Sub-task | Interface | Acceptance test against OpenCV |
|---|---|---|
| T6.1 Homography | `dlt_homography(src, dst) -> H` with Hartley coordinate normalization, SVD; `ransac_homography(src, dst, thresh=3.0, iters=1000, seed=0) -> tuple[H, inlier_mask]` | 4 and 50 exact correspondences: corner reprojection differs from `cv2.findHomography` by < 1e-3 px; 30 % outliers: inlier mask agrees ≥ 95 %, reprojection on inliers < 1 px |
| T6.2 Inverse warping | `warp_perspective(img, H, size) -> img`, vectorized bilinear interpolation, no pixel loops | mean absolute difference from `cv2.warpPerspective(INTER_LINEAR)` < 1.0 gray level away from a 1 px border; a 640×640 warp runs < 100 ms |
| T6.3 Template matching | `ncc(image, template) -> response` (zero-mean normalized, via integral images / sliding windows) | max abs difference from `cv2.matchTemplate(TM_CCOEFF_NORMED)` < 1e-3; same argmax on 20 cell/template pairs |
| T6.4 Morphology and components | `erode`, `dilate`, `opening`, `closing(binary, kernel)`; `label_components(binary, connectivity=8) -> tuple[int, labels]` (two-pass with union-find) | morphology bit-identical to OpenCV for 3×3 and 5×5 rectangular kernels; same component count and same partition as `cv2.connectedComponents` on 10 binarized cells and one full warp |

- [ ] One commit per sub-task following the usual cycle; then the comparison script and the short written answers (for example why NCC tolerates illumination change better than SSD).

---

## B1 (Bonus): Arabic Letters Support

Counted only if the core app works end to end. Adds `--lang ar`.

- [ ] **B1.1 Templates and words.** Extend `tools/make_templates.py` (via `tools/ttf.py`) to render the 28 isolated Arabic letters in ≥ 4 fonts, storing body-only glyphs (dots removed) grouped by body shape. `load_words` already reads UTF-8; add a test that Arabic words load unchanged and that search finds a word laid right-to-left (it is simply direction `(0,-1)` in the 8-direction search). Test: a synthetic Arabic sheet's listed words are all found.
- [ ] **B1.2 Body/dot separation.** `ar_wordsearch/arabic.py`: `split_body_dots(cell_gray) -> tuple[mask, bbox, dots_above: int, dots_below: int]` — connected components; the largest is the body, small compact components are dots, classified above/below by centroid relative to the body's vertical center; a merged dot pair/triple is counted from its area and aspect relative to a single dot. Tests: rendered ب ت ث ن ي ج ح خ ف ق give `(0,1) (2,0) (3,0) (1,0) (0,2) (0,1) (0,0) (1,0) (1,0) (2,0)`.
- [ ] **B1.3 Two-step classification.** `read_cell_arabic(cell_gray, templates) -> CellRead`: NCC on the body gives the shape group; `(dots_above, dots_below)` selects the letter inside the group; candidates include same-body letters with a dot-count penalty so tolerant search can recover a lost dot. Tests: all 28 letters across fonts read correctly on clean synthetic cells.
- [ ] **B1.4 Comparison.** `experiments/exp_arabic.py` → `results/confusion_ar.csv`: confusion matrix next to the English one, smallest cell size at which dots survive, and an explicit count of errors caused by lost dots under blur and low resolution.

## B2 (Bonus): Free-Path Words (Wasla Style)

Adds `--free-path`.

- [ ] **B2.1 Path search.** `ar_wordsearch/path_search.py`: `class Trie` (`insert`, `children`, `is_word`); `find_paths(grid: list[str], words: list[str], max_paths_per_word: int = 50) -> dict[str, list[tuple[tuple[int, int], ...]]]` — depth-first backtracking from every cell along the 8 neighbors without reusing a cell, pruned by the trie. Tests: `CAMERA` laid out with turns is found with the exact cell order; a word needing a reused cell is not found; a word with two layouts returns both; straight words are still found; 16×16 grid with 10 words runs in under one frame time (< 66 ms), measured and written to `results/path_search.json`.
- [ ] **B2.2 Multiple paths.** Pipeline keeps all paths per word and an index per word; key `n` advances to the next alternative and invalidates the canvas cache. Test: pressing `n` changes the drawn cells for a two-path word and wraps around.
- [ ] **B2.3 Drawing.** `render_canvas_paths(rows, cols, paths, cell_px=32)`: one `cv2.polylines` through the cell centers in order, round joins, a filled circle with `1` at the start and an arrowhead at the end; projected with the same `project_overlay`. Test: alpha > 0 at every path cell center in order; start marker and arrowhead present at the right cells.
- [ ] **B2.4 Test sheet.** `tests/synth.py` gains a sheet with bent words; pipeline test in free-path mode finds them; print one for the live demo.

---

## Suggested Schedule (2 weeks)

| Days | Work |
|---|---|
| 1 | Task 0, T1.1–T1.3 |
| 2–4 | T2 |
| 5–7 | T3 (still-image solver working on both examples by day 7) |
| 8–10 | T4 |
| 11–12 | T5, live tuning with the printed sheet |
| 13–14 | Experiments re-run, report, AI log, demo video; optional tasks only if time remains |
