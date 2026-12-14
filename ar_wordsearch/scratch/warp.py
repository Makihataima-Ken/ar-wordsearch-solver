"""Perspective warp by inverse mapping with bilinear interpolation (NumPy only, no pixel loops)."""

import numpy as np


def warp_perspective(img: np.ndarray, H: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Image of `size` = (width, height) where output pixel p shows the input at inv(H) @ p.

    Forward mapping (push every input pixel through H) leaves holes and overlaps. Inverse
    mapping asks, for every output pixel, where it comes from; that position falls between
    four input pixels, which are mixed by their distance (bilinear). Positions outside the
    input count as 0, as in cv2.warpPerspective with its default border."""
    width, height = size
    h, w = img.shape[:2]
    H_inv = np.linalg.inv(np.asarray(H, np.float64))
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    denom = H_inv[2, 0] * xs + H_inv[2, 1] * ys + H_inv[2, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        sx = (H_inv[0, 0] * xs + H_inv[0, 1] * ys + H_inv[0, 2]) / denom
        sy = (H_inv[1, 0] * xs + H_inv[1, 1] * ys + H_inv[1, 2]) / denom
    bad = ~(np.isfinite(sx) & np.isfinite(sy))
    # one ring of zeros around the input: positions outside read 0 without any masking
    sx = np.clip(np.where(bad, -1.0, sx), -1.0, w)
    sy = np.clip(np.where(bad, -1.0, sy), -1.0, h)
    x0, y0 = np.floor(sx), np.floor(sy)
    fx, fy = (sx - x0).astype(np.float32), (sy - y0).astype(np.float32)
    padded = np.zeros((h + 2, w + 2) + img.shape[2:], np.float32)
    padded[1:-1, 1:-1] = img
    flat = padded.reshape((h + 2) * (w + 2), -1)
    index = (y0.astype(np.intp) + 1) * (w + 2) + x0.astype(np.intp) + 1   # top-left neighbor
    fx, fy = fx[..., None], fy[..., None]
    top = flat[index] * (1 - fx) + flat[index + 1] * fx
    bottom = flat[index + w + 2] * (1 - fx) + flat[index + w + 3] * fx
    out = (top * (1 - fy) + bottom * fy).reshape((height, width) + img.shape[2:])
    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(img.dtype)
