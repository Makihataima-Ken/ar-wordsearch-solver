import cv2
import numpy as np
import pytest

from ar_wordsearch.scratch.homography import dlt_homography, ransac_homography

TRUE_H = np.array([[0.9, -0.25, 140.0], [0.2, 1.1, 60.0], [2e-4, -1e-4, 1.0]])
CORNERS = np.float64([[0, 0], [640, 0], [640, 640], [0, 640]])


def project(H, pts):
    p = np.c_[pts, np.ones(len(pts))] @ np.asarray(H, np.float64).T
    return p[:, :2] / p[:, 2:]


def points(n, seed=0):
    return np.random.default_rng(seed).uniform(0, 640, (n, 2))


@pytest.mark.parametrize("n", [4, 50])
def test_dlt_matches_opencv_on_exact_correspondences(n):
    src = CORNERS if n == 4 else points(n)
    dst = project(TRUE_H, src)
    H = dlt_homography(src, dst)
    H_cv, _ = cv2.findHomography(src, dst, 0)
    assert np.abs(project(H, CORNERS) - project(H_cv, CORNERS)).max() < 1e-3
    assert np.abs(project(H, CORNERS) - project(TRUE_H, CORNERS)).max() < 1e-3
    assert H[2, 2] == pytest.approx(1.0)


def test_dlt_is_stable_for_large_coordinates():
    # without Hartley normalization the system is badly conditioned for coordinates in the thousands
    src = points(30, seed=3) * 5 + 4000
    dst = project(TRUE_H, src)
    assert np.abs(project(dlt_homography(src, dst), src) - dst).max() < 1e-4


def test_dlt_needs_four_points():
    with pytest.raises(ValueError):
        dlt_homography(CORNERS[:3], CORNERS[:3])


def test_ransac_agrees_with_opencv_under_30_percent_outliers():
    rng = np.random.default_rng(1)
    src = points(200, seed=1)
    dst = project(TRUE_H, src) + rng.normal(0, 0.3, (200, 2))
    bad = rng.choice(200, 60, replace=False)
    dst[bad] = rng.uniform(0, 900, (60, 2))
    H, mask = ransac_homography(src, dst, thresh=3.0, iters=1000, seed=0)
    _, mask_cv = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    assert mask.dtype == bool and mask.shape == (200,)
    assert (mask == mask_cv.ravel().astype(bool)).mean() >= 0.95
    assert np.linalg.norm(project(H, src[mask]) - dst[mask], axis=1).max() < 3.0
    assert np.linalg.norm(project(H, src[mask]) - project(TRUE_H, src[mask]), axis=1).mean() < 1.0


def test_ransac_is_repeatable_for_a_seed():
    src = points(60, seed=5)
    dst = project(TRUE_H, src)
    dst[:15] += 80
    a = ransac_homography(src, dst, seed=7)
    b = ransac_homography(src, dst, seed=7)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert a[1][15:].all() and not a[1][:15].any()
