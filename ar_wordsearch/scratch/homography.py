"""Homography estimation: normalized DLT and RANSAC (NumPy only)."""

import numpy as np


def _normalizer(pts: np.ndarray) -> np.ndarray:
    """Hartley normalization: move the centroid to the origin and scale so that the mean
    distance from it is sqrt(2). Returned as a 3x3 similarity matrix."""
    center = pts.mean(axis=0)
    mean_dist = np.linalg.norm(pts - center, axis=1).mean()
    s = np.sqrt(2.0) / mean_dist if mean_dist > 0 else 1.0
    return np.array([[s, 0, -s * center[0]], [0, s, -s * center[1]], [0, 0, 1.0]])


def _apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return p[:, :2] / p[:, 2:]


def dlt_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """H (3x3, H[2,2] = 1) with dst ~ H @ src, from 4 or more point pairs.

    Each pair (x, y) -> (u, v) gives two linear equations in the nine entries of H:
        [-x -y -1  0  0  0  ux uy u] h = 0
        [ 0  0  0 -x -y -1  vx vy v] h = 0
    The solution is the right singular vector of the smallest singular value. The points
    are normalized first: with raw pixel coordinates the columns of the system differ by
    factors of 1e5 and the result is dominated by rounding error."""
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("need at least 4 point pairs")
    T_src, T_dst = _normalizer(src), _normalizer(dst)
    (x, y), (u, v) = _apply(T_src, src).T, _apply(T_dst, dst).T
    zero, one = np.zeros_like(x), np.ones_like(x)
    A = np.concatenate([
        np.stack([-x, -y, -one, zero, zero, zero, u * x, u * y, u], axis=1),
        np.stack([zero, zero, zero, -x, -y, -one, v * x, v * y, v], axis=1),
    ])
    Hn = np.linalg.svd(A)[2][-1].reshape(3, 3)
    H = np.linalg.inv(T_dst) @ Hn @ T_src
    return H / H[2, 2]


def ransac_homography(src: np.ndarray, dst: np.ndarray, thresh: float = 3.0, iters: int = 1000,
                      seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Homography that most point pairs agree with, and the boolean mask of those pairs.

    Repeat: fit H to 4 random pairs, count the pairs whose reprojection error is under
    `thresh` pixels. Keep the largest set, then refit H to all of its members. The number
    of rounds shrinks as soon as a large consensus makes further sampling pointless."""
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    n = len(src)
    if n < 4:
        raise ValueError("need at least 4 point pairs")
    rng = np.random.default_rng(seed)
    best = np.zeros(n, bool)
    rounds, i = iters, 0
    while i < rounds:
        i += 1
        pick = rng.choice(n, 4, replace=False)
        try:
            H = dlt_homography(src[pick], dst[pick])
        except np.linalg.LinAlgError:
            continue
        if not np.isfinite(H).all():
            continue
        inliers = np.linalg.norm(_apply(H, src) - dst, axis=1) < thresh
        if inliers.sum() > best.sum():
            best = inliers
            ratio = best.mean()
            if ratio >= 1.0:
                break
            # rounds needed to draw one all-inlier sample with probability 0.995
            rounds = min(iters, int(np.ceil(np.log(1 - 0.995) / np.log(1 - ratio ** 4))) + i)
    if best.sum() < 4:
        raise ValueError("no consistent set of point pairs found")
    H = dlt_homography(src[best], dst[best])
    final = np.linalg.norm(_apply(H, src) - dst, axis=1) < thresh
    if final.sum() >= best.sum():
        best = final
    return H, best
