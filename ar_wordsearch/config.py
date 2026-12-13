"""Tunable constants. Starting values; experiments record the final ones."""

FRAME_MAX_SIDE = 1280      # frames larger than this are downscaled
DETECT_WIDTH = 640         # grid detection runs on a copy this wide
CELL_PX = 64               # warp resolution per cell for letter reading
GLYPH_SIZE = 32            # normalized glyph image side
GLYPH_INNER = 28           # longer side of the glyph inside the image
GRID_MIN, GRID_MAX = 8, 16 # allowed rows / cols
