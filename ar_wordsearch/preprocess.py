"""Image preprocessing: scaling, denoising, binarization, light normalization,
quality measures, and synthetic degradations used by the experiments."""

import math

import cv2
import numpy as np

from . import config


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def downscale(img: np.ndarray, width: int = config.DETECT_WIDTH) -> tuple[np.ndarray, float]:
    """Shrink to `width` px wide. Returns (image, full/small scale factor). Never enlarges."""
    h, w = img.shape[:2]
    if w <= width:
        return img, 1.0
    scale = w / width
    return cv2.resize(img, (width, round(h / scale)), interpolation=cv2.INTER_AREA), scale


def denoise(gray: np.ndarray, method: str = "gaussian", k: int = 5) -> np.ndarray:
    if method == "none":
        return gray
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (k, k), 0)
    if method == "median":
        return cv2.medianBlur(gray, k)
    if method == "bilateral":
        return cv2.bilateralFilter(gray, k, 50, 50)
    raise ValueError(f"unknown denoise method: {method}")


def binarize(gray: np.ndarray, method: str = "adaptive", block: int = 31, C: int = 10) -> np.ndarray:
    """Binary image with ink = 255 and paper = 0."""
    if method == "otsu":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    if method == "adaptive":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, block, C)
    raise ValueError(f"unknown binarize method: {method}")


def normalize_background(gray: np.ndarray, ksize: int = 51) -> np.ndarray:
    """Remove uneven lighting: estimate the paper brightness with a large morphological
    closing (which erases the dark ink) and divide the image by it."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    paper = cv2.blur(paper, (ksize, ksize))
    return cv2.divide(gray, paper, scale=255)


def clahe(gray: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(gray)


def contrast_span(gray: np.ndarray, low: float = 0.01, high: float = 0.99) -> tuple[float, float]:
    """Gray levels below which `low` and `high` of the pixels lie: the darkest ink and the
    brightest paper, ignoring a few outliers. Their distance is the contrast of the image."""
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    total = np.cumsum(hist)
    lo = float(np.searchsorted(total, low * total[-1]))
    hi = float(np.searchsorted(total, high * total[-1]))
    return lo, max(hi, lo)


def stretch_contrast(gray: np.ndarray, min_span: float = config.STRETCH_MIN_SPAN) -> np.ndarray:
    """Spread the gray levels over 0..255, so that thresholds given in gray levels mean the
    same in a dim room as in daylight. An almost flat image (span below `min_span`) holds
    nothing but noise and is returned as it is."""
    lo, hi = contrast_span(gray)
    if hi - lo < min_span:
        return gray
    table = np.clip((np.arange(256, dtype=np.float32) - lo) * (255.0 / (hi - lo)), 0, 255)
    return cv2.LUT(gray, np.round(table).astype(np.uint8))


def sharpness(gray: np.ndarray, noise_sigma: float = 0.0, normalize: bool = False) -> float:
    """Variance of the Laplacian: drops sharply under defocus or motion blur.

    Two things besides focus change that number, and both can be taken out:
    - sensor noise of standard deviation `noise_sigma` adds 20 * sigma^2 (the Laplacian kernel
      has the weights 1, 1, -4, 1, 1), which makes a noisy blurred frame look sharp;
    - with `normalize` the result is scaled to full contrast, because the variance falls with
      the square of the contrast and every dim frame would look blurred."""
    value = float(cv2.Laplacian(gray, cv2.CV_64F).var()) - 20.0 * noise_sigma ** 2
    if normalize:
        lo, hi = contrast_span(gray)
        value *= (255.0 / max(hi - lo, config.STRETCH_MIN_SPAN)) ** 2
    return max(value, 0.0)


def psnr(ref: np.ndarray, img: np.ndarray) -> float:
    mse = np.mean((ref.astype(np.float64) - img.astype(np.float64)) ** 2)
    return math.inf if mse == 0 else 10 * math.log10(255 ** 2 / mse)


# ---- synthetic degradations (experiments and tests) -------------------------

def add_gaussian_noise(img: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0, sigma, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def add_salt_pepper(img: np.ndarray, amount: float, seed: int = 0) -> np.ndarray:
    """Set a fraction `amount` of the pixels to pure black or white."""
    r = np.random.default_rng(seed).random(img.shape[:2])
    out = img.copy()
    out[r < amount / 2] = 0
    out[r > 1 - amount / 2] = 255
    return out


def motion_blur(img: np.ndarray, length: int, angle_deg: float = 0.0) -> np.ndarray:
    """Linear motion blur: average along a line of `length` px at `angle_deg`."""
    if length <= 1:
        return img.copy()
    size = length if length % 2 else length + 1
    kernel = np.zeros((size, size), np.float32)
    c = size // 2
    dx, dy = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    p0 = (round(c - dx * c), round(c - dy * c))
    p1 = (round(c + dx * c), round(c + dy * c))
    cv2.line(kernel, p0, p1, 1.0, 1)
    return cv2.filter2D(img, -1, kernel / kernel.sum())


def add_illumination_gradient(img: np.ndarray, strength: float, angle_deg: float = 0.0) -> np.ndarray:
    """Multiply by a linear ramp from (1 - strength) to 1 along `angle_deg` (0 = dark left, bright right)."""
    h, w = img.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = xs * math.cos(math.radians(angle_deg)) + ys * math.sin(math.radians(angle_deg))
    t = (proj - proj.min()) / max(float(proj.max() - proj.min()), 1e-6)
    ramp = (1 - strength) + strength * t
    if img.ndim == 3:
        ramp = ramp[:, :, None]
    return np.clip(img * ramp, 0, 255).round().astype(np.uint8)
