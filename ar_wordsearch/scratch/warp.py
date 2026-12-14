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
    sx = np.clip(np.where(bad, -10.0, sx), -10.0, w + 10.0)
    sy = np.clip(np.where(bad, -10.0, sy), -10.0, h + 10.0)
    x0, y0 = np.floor(sx).astype(np.intp), np.floor(sy).astype(np.intp)
    fx, fy = (sx - x0).astype(np.float32), (sy - y0).astype(np.float32)
    if img.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]

    def sample(yi: np.ndarray, xi: np.ndarray) -> np.ndarray:
        inside = (yi >= 0) & (yi < h) & (xi >= 0) & (xi < w)
        values = img[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)].astype(np.float32)
        return values * (inside[..., None] if img.ndim == 3 else inside)

    top = sample(y0, x0) * (1 - fx) + sample(y0, x0 + 1) * fx
    bottom = sample(y0 + 1, x0) * (1 - fx) + sample(y0 + 1, x0 + 1) * fx
    out = top * (1 - fy) + bottom * fy
    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(img.dtype)
