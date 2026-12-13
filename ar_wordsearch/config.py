"""Tunable constants. Starting values; experiments record the final ones."""

FRAME_MAX_SIDE = 1280      # frames larger than this are downscaled
DETECT_WIDTH = 640         # grid detection runs on a copy this wide
CELL_PX = 64               # warp resolution per cell for letter reading
GLYPH_SIZE = 32            # normalized glyph image side
GLYPH_INNER = 28           # longer side of the glyph inside the image
GRID_MIN, GRID_MAX = 8, 16 # allowed rows / cols

# ---- grid detection (T2) ----
QUAD_MIN_AREA = 0.01       # candidate area as a fraction of the image
QUAD_MAX_SIDE_RATIO = 3.0  # opposite sides may differ at most this much
GRID_MIN_SCORE = 0.7       # periodicity score below this means "no grid" (sheet outline alone scores ~0.6)
COUNT_MIN_CONTRAST = 0.5   # row/column count is trusted above this comb contrast
CORNER_MAX_SHIFT = 6.0     # px a sub-pixel refinement may move a corner

# ---- letter reading and search (T3) ----
GLYPH_MIN_AREA = 0.015     # components smaller than this fraction of the cell are noise
GLYPH_INK_LEVEL = 0.5      # a pixel is ink when it is this fraction of the way from paper to ink
GLYPH_MIN_CONTRAST = 60    # gray range a cell needs before it can hold a letter
LOW_CONF = 0.90            # a read below this confidence may be substituted in tolerant search
LOW_MARGIN = 0.05          # ... or a read whose best two candidates are this close
GLYPH_JOIN_RATIO = 0.15    # other components of a cell at least this large (vs the largest) join the letter
RERANK_MARGIN = 0.06       # top-two score gap under which the shape features may swap them
