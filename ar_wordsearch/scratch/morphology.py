"""Binary / gray morphology with a flat structuring element (NumPy only)."""

import numpy as np


def _extreme(img: np.ndarray, kernel: np.ndarray, take, pad_value: int) -> np.ndarray:
    """Minimum or maximum of the pixels under the kernel's non-zero entries (anchor = center).
    The image is padded with the neutral value, so the border never changes the result."""
    kernel = np.asarray(kernel)
    kh, kw = kernel.shape
    ay, ax = kh // 2, kw // 2
    h, w = img.shape
    padded = np.pad(img, ((ay, kh - 1 - ay), (ax, kw - 1 - ax)), constant_values=pad_value)
    out = None
    for dy, dx in zip(*np.nonzero(kernel)):
        shifted = padded[dy:dy + h, dx:dx + w]
        out = shifted.copy() if out is None else take(out, shifted, out=out)
    return img.copy() if out is None else out


def erode(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """A pixel stays bright only when every pixel under the kernel is bright."""
    return _extreme(img, kernel, np.minimum, np.iinfo(img.dtype).max)


def dilate(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """A pixel becomes bright when any pixel under the kernel is bright."""
    return _extreme(img, kernel, np.maximum, np.iinfo(img.dtype).min)


def opening(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Erode, then dilate: removes bright details smaller than the kernel."""
    return dilate(erode(img, kernel), kernel)


def closing(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Dilate, then erode: fills dark gaps smaller than the kernel."""
    return erode(dilate(img, kernel), kernel)
