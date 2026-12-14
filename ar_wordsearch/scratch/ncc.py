"""Template matching by zero-mean normalized cross-correlation (NumPy only)."""

import numpy as np


def _window_sums(a: np.ndarray, h: int, w: int) -> np.ndarray:
    """Sum of every h x w window, from an integral image: four lookups per window."""
    integral = np.zeros((a.shape[0] + 1, a.shape[1] + 1), np.float64)
    integral[1:, 1:] = a.cumsum(axis=0).cumsum(axis=1)
    return integral[h:, w:] - integral[:-h, w:] - integral[h:, :-w] + integral[:-h, :-w]


def ncc(image: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Response map of shape (H - h + 1, W - w + 1), values in [-1, 1].

        response(y, x) = sum((I - mean_I) * (T - mean_T)) / sqrt(sum((I - mean_I)^2) * sum((T - mean_T)^2))

    over the window of the image at (y, x). Because the template is made zero-mean first,
    the numerator is simply sum(I * T0): the window mean drops out. The window's own
    sum of squares comes from two integral images. Flat windows (no variance) give 0."""
    image = np.asarray(image, np.float64)
    template = np.asarray(template, np.float64)
    if image.ndim != 2 or template.ndim != 2:
        raise ValueError("ncc works on single-channel images")
    h, w = template.shape
    if h > image.shape[0] or w > image.shape[1]:
        raise ValueError("template is larger than the image")
    t0 = template - template.mean()
    t_energy = (t0 ** 2).sum()
    windows = np.lib.stride_tricks.sliding_window_view(image, (h, w))
    numerator = np.tensordot(windows, t0, axes=([2, 3], [0, 1]))
    sums = _window_sums(image, h, w)
    energy = _window_sums(image ** 2, h, w) - sums ** 2 / (h * w)
    denominator = np.sqrt(np.maximum(energy, 0.0) * t_energy)
    flat = denominator < 1e-6 * max(1.0, float(np.abs(image).max())) * h * w
    response = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=~flat)
    return np.clip(response, -1.0, 1.0)
