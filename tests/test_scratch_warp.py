import time

import cv2
import numpy as np

from ar_wordsearch.scratch.warp import warp_perspective
from tests.scratch_data import example


def test_warp_matches_opencv_on_the_example_sheet():
    gray, layout, _ = example()
    size = (layout.cols * layout.cell_px, layout.rows * layout.cell_px)
    ours = warp_perspective(gray, layout.H, size)
    theirs = cv2.warpPerspective(gray, layout.H, size, flags=cv2.INTER_LINEAR)
    assert ours.shape == theirs.shape and ours.dtype == np.uint8
    diff = np.abs(ours.astype(np.int16) - theirs)[1:-1, 1:-1]
    assert diff.mean() < 1.0
    assert np.percentile(diff, 99) <= 4


def test_warp_identity_returns_the_image():
    img = np.random.default_rng(0).integers(0, 256, (50, 70), np.uint8)
    assert np.array_equal(warp_perspective(img, np.eye(3), (70, 50)), img)


def test_warp_fills_outside_with_zero_and_keeps_color_channels():
    img = np.full((40, 40, 3), 200, np.uint8)
    shift = np.float64([[1, 0, 20], [0, 1, 0], [0, 0, 1]])
    out = warp_perspective(img, shift, (60, 40))
    theirs = cv2.warpPerspective(img, shift, (60, 40))
    assert out.shape == (40, 60, 3)
    assert (out[:, :19] == 0).all() and (out[:, 21:59] == 200).all()
    assert np.abs(out.astype(int) - theirs).max() <= 1


def test_warp_640_runs_under_100_ms():
    gray, layout, _ = example()
    S = np.diag([640 / (layout.cols * layout.cell_px), 640 / (layout.rows * layout.cell_px), 1.0])
    H = S @ layout.H
    warp_perspective(gray, H, (640, 640))
    times = []
    for _ in range(5):
        t = time.perf_counter()
        warp_perspective(gray, H, (640, 640))
        times.append(time.perf_counter() - t)
    assert min(times) < 0.1
