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
STRETCH_MIN_SPAN = 6.0     # gray levels between ink and paper below which a frame is not stretched (noise only)
EDGE_MIN_RISE = 0.08       # frame-to-paper step an edge sample needs, as a fraction of the contrast around the grid
EDGE_MIN_RISE_ABS = 3.0    # ... and never fewer gray levels than this

# ---- letter reading and search (T3) ----
GLYPH_MIN_AREA = 0.015     # components smaller than this fraction of the cell are noise
GLYPH_INK_LEVEL = 0.5      # a pixel is ink when it is this fraction of the way from paper to ink ...
GLYPH_PEAK_RADIUS = 0.03   # ... or, near a lighter stroke, half as dark as the darkest pixel this far around (fraction of the cell)
GLYPH_FAINT_LEVEL = 0.15   # ... but never lighter than this fraction of the way from paper to ink
GLYPH_SEED_LEVEL = 0.2     # a piece of ink counts only if it is this dark somewhere (sensor noise is not)
GLYPH_FAINT_WIDTH = 0.12   # ink that holds a disk of this radius (fraction of the cell) is a thick stroke or a mark on the paper,
GLYPH_MARK_LIGHT_SHARE = 0.2  # ... a mark (a highlighter band, a shadow) when this share of it is light ink: only its dark core is ink
GLYPH_EVEN_RADIUS = 0.12   # Latin letters: each ink pixel is matched relative to the darkest letter pixel this far around
GLYPH_MIN_CONTRAST = 60    # gray range a cell needs before it can hold a letter
LOW_CONF = 0.90            # a read below this confidence may be substituted in tolerant search
LOW_MARGIN = 0.05          # ... or a read whose best two candidates are this close
GLYPH_JOIN_GAP = 0.12      # Latin letters: other components of a cell within this distance of the largest (fraction of the cell) join it ...
GLYPH_JOIN_MIN_AREA = 0.003  # ... when at least this fraction of the cell; components farther away never do
RERANK_MARGIN = 0.06       # top-two score gap under which the shape features may swap them

# ---- tracking and stability (T4) ----
LOST_MAX_FRAMES = 10       # frames in LOST before giving up and searching again
TRACK_MAX_POINTS = 300     # feature points followed by optical flow
TRACK_MIN_POINTS = 150     # replenish below this
TRACK_MIN_INLIERS = 40     # RANSAC inliers needed for a valid pose
TRACK_MIN_INLIER_RATIO = 0.5
TRACK_MAX_REPROJ = 2.0     # px (detection scale), median inlier residual
SHARP_MIN = 40.0           # absolute floor for the sharpness of a readable frame
SHARP_RELATIVE = 0.6       # ... and at least this fraction of the best sharpness seen for the sheet
STEADY_MOVE_PX = 2.0       # mean corner motion per frame that still counts as "holding still"
STEADY_FRAMES = 5
VOTE_READS = 5             # reads combined by voting before the letters are trusted
OCCLUSION_MIN_CORR = 0.4   # a cell correlating less than this with its reference is covered
AVERAGE_FRAMES = 4         # frames of a still scene averaged against sensor noise (noise falls by sqrt(n))
AVERAGE_MOVE_LEVEL = 0.06  # a pixel has moved when it changed by this fraction of the contrast (or 4 sigma of noise)
AVERAGE_MOVE_AREA = 0.004  # more moved pixels than this fraction of the frame: the scene moved, start again

# ---- live pipeline (T5) ----
VERIFY_EVERY = 30          # in TRACK: one full detection + one fresh read every this many frames
VERIFY_MAX_SHIFT = 15.0    # px; a detection farther than this from the tracked corners is ignored
VERIFY_REKEY_SHIFT = 1.5   # px; drift above this restarts the tracker from the detected corners
SHEET_GONE_FRACTION = 0.85 # more "covered" cells than this means the sheet is not there any more
VERIFY_TRAVEL_PX = 60.0    # in TRACK: also correct drift once the corners have travelled this far ...
VERIFY_MIN_GAP = 6         # ... but never more often than every this many frames (detector load <= 1/6)

# ---- Arabic letters (B1) ----
ARABIC_MARK_MIN_AREA = 0.0015  # a dot must cover at least this fraction of the cell (6 px in a 64 px cell)
ARABIC_DOT_CORE_MIN_AREA = 0.0007  # a dark core in a blob of merged dots counts as a dot from this fraction of the cell (3 px of a 64 px cell); smaller is a speck
ARABIC_ABOVE_SPLIT = 0.40      # a mark is "above" when its center lies in the top 40 % of the body's box or higher
ARABIC_RATIO_WEIGHT = 0.25     # score lost when the dot ink (relative to the body) does not fit the template at all
ARABIC_COUNT_WEIGHT = 0.15     # score lost when the dot counts differ above and below
ARABIC_OVERHANG = 0.12         # a wide letter may reach this far over its cell border (fraction of the cell)
