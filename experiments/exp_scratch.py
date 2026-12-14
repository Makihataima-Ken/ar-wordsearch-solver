"""T6 experiment: the from-scratch algorithms against OpenCV on project images.

Run:  uv run python -m experiments.exp_scratch   ->  results/scratch.csv
Columns: algorithm, case, agreement measure, value, time of ours and of OpenCV (ms, median).
"""

import csv

import cv2
import numpy as np

from ar_wordsearch.scratch.components import label_components
from ar_wordsearch.scratch.homography import dlt_homography, ransac_homography
from ar_wordsearch.scratch.morphology import closing, dilate, erode, opening
from ar_wordsearch.scratch.ncc import ncc
from ar_wordsearch.scratch.warp import warp_perspective
from ar_wordsearch.templates import load_templates
from experiments.common import RESULTS, median_ms
from tests.scratch_data import binary_cells, cells, example


def project(H, pts):
    p = np.c_[pts, np.ones(len(pts))] @ np.asarray(H, np.float64).T
    return p[:, :2] / p[:, 2:]


def homography_rows(gray, layout):
    size = layout.cell_px * np.float64([layout.cols, layout.rows])
    warp_corners = np.float64([[0, 0], [size[0], 0], size, [0, size[1]]])
    frame_corners = layout.corners.astype(np.float64)
    H = dlt_homography(frame_corners, warp_corners)
    H_cv = cv2.getPerspectiveTransform(layout.corners.astype(np.float32), warp_corners.astype(np.float32))
    yield ("homography_dlt", "example_2, 4 frame corners", "max corner difference px",
           np.abs(project(H, frame_corners) - project(H_cv, frame_corners)).max(),
           median_ms(lambda: dlt_homography(frame_corners, warp_corners)),
           median_ms(lambda: cv2.getPerspectiveTransform(layout.corners.astype(np.float32),
                                                         warp_corners.astype(np.float32))))
    rng = np.random.default_rng(0)
    src = rng.uniform(0, [gray.shape[1], gray.shape[0]], (200, 2))
    dst = project(layout.H, src) + rng.normal(0, 0.5, (200, 2))
    for share in (0.0, 0.3, 0.5):
        noisy = dst.copy()
        bad = rng.choice(200, int(200 * share), replace=False)
        noisy[bad] = rng.uniform(0, size.max(), (len(bad), 2))
        H, mask = ransac_homography(src, noisy, 3.0, 1000, 0)
        H_cv, mask_cv = cv2.findHomography(src, noisy, cv2.RANSAC, 3.0)
        t_ours = median_ms(lambda: ransac_homography(src, noisy, 3.0, 1000, 0), 5)
        t_cv = median_ms(lambda: cv2.findHomography(src, noisy, cv2.RANSAC, 3.0), 5)
        case = f"200 points, noise 0.5 px, {int(share * 100)} % outliers"
        yield ("homography_ransac", case, "inlier mask agreement",
               (mask == mask_cv.ravel().astype(bool)).mean(), t_ours, t_cv)
        good = np.ones(200, bool)
        good[bad] = False
        yield ("homography_ransac", case, "mean error vs true H on true inliers px (ours)",
               np.linalg.norm(project(H, src[good]) - project(layout.H, src[good]), axis=1).mean(), t_ours, t_cv)
        yield ("homography_ransac", case, "mean error vs true H on true inliers px (OpenCV)",
               np.linalg.norm(project(H_cv, src[good]) - project(layout.H, src[good]), axis=1).mean(), t_ours, t_cv)


def warp_rows(gray, layout):
    size = (layout.cols * layout.cell_px, layout.rows * layout.cell_px)
    ours = warp_perspective(gray, layout.H, size)
    theirs = cv2.warpPerspective(gray, layout.H, size, flags=cv2.INTER_LINEAR)
    diff = np.abs(ours.astype(np.int16) - theirs)[1:-1, 1:-1]
    t_ours = median_ms(lambda: warp_perspective(gray, layout.H, size), 5)
    t_cv = median_ms(lambda: cv2.warpPerspective(gray, layout.H, size, flags=cv2.INTER_LINEAR), 5)
    case = f"example_2 grid to {size[0]}x{size[1]}"
    yield ("warp", case, "mean abs difference gray levels", diff.mean(), t_ours, t_cv)
    yield ("warp", case, "max abs difference gray levels", diff.max(), t_ours, t_cv)
    yield ("warp", case, "share of pixels differing by more than 1", (diff > 1).mean(), t_ours, t_cv)


def ncc_rows():
    glyphs = load_templates().glyphs
    worst, same_peak, t_ours, t_cv = 0.0, 0, [], []
    pairs = [(255.0 - c.astype(np.float32), glyphs[(i * 13) % len(glyphs)].astype(np.float32))
             for i, c in enumerate(cells(20))]
    for image, template in pairs:
        ours, theirs = ncc(image, template), cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
        worst = max(worst, float(np.abs(ours - theirs).max()))
        same_peak += int(ours.argmax() == theirs.argmax())
        t_ours.append(median_ms(lambda: ncc(image, template), 5))
        t_cv.append(median_ms(lambda: cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED), 5))
    case = "20 cells 64x64 against 32x32 templates"
    yield ("ncc", case, "max abs response difference", worst, np.median(t_ours), np.median(t_cv))
    yield ("ncc", case, "same peak position (of 20)", same_peak, np.median(t_ours), np.median(t_cv))


def same_partition(a, b) -> bool:
    pairs = np.unique(np.stack([a.ravel(), b.ravel()]), axis=1)
    return len(np.unique(pairs[0])) == pairs.shape[1] == len(np.unique(pairs[1]))


def morphology_rows(warp):
    full = cv2.threshold(warp, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    images = binary_cells(10) + [full]
    ops = [("erode", erode, lambda i, k: cv2.erode(i, k)), ("dilate", dilate, lambda i, k: cv2.dilate(i, k)),
           ("opening", opening, lambda i, k: cv2.morphologyEx(i, cv2.MORPH_OPEN, k)),
           ("closing", closing, lambda i, k: cv2.morphologyEx(i, cv2.MORPH_CLOSE, k))]
    for k in (3, 5):
        kernel = np.ones((k, k), np.uint8)
        for name, ours, theirs in ops:
            differing = sum(int((ours(i, kernel) != theirs(i, kernel)).sum()) for i in images)
            yield (f"morphology_{name}", f"{k}x{k} kernel, 10 cells + full warp {full.shape[1]}x{full.shape[0]}",
                   "differing pixels", differing,
                   median_ms(lambda: ours(full, kernel), 5), median_ms(lambda: theirs(full, kernel), 5))
    for connectivity in (4, 8):
        agree = 0
        for i in images:
            count, labels = label_components(i, connectivity)
            count_cv, labels_cv = cv2.connectedComponents(i, connectivity=connectivity)
            agree += int(count == count_cv and same_partition(labels, labels_cv))
        count = label_components(full, connectivity)[0] - 1
        yield ("components", f"{connectivity}-connectivity, 10 cells + full warp ({count} components)",
               f"images with identical partition (of {len(images)})", agree,
               median_ms(lambda: label_components(full, connectivity), 5),
               median_ms(lambda: cv2.connectedComponents(full, connectivity=connectivity), 5))


def main() -> None:
    gray, layout, warp = example()
    rows = [*homography_rows(gray, layout), *warp_rows(gray, layout), *ncc_rows(), *morphology_rows(warp)]
    with open(RESULTS / "scratch.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["algorithm", "case", "measure", "value", "ours_ms", "opencv_ms"])
        for algorithm, case, measure, value, t_ours, t_cv in rows:
            writer.writerow([algorithm, case, measure, f"{float(value):.6g}", f"{t_ours:.3f}", f"{t_cv:.3f}"])
            print(f"{algorithm:20s} {case:55s} {measure:50s} {float(value):10.5g}  {t_ours:8.3f} ms  {t_cv:7.3f} ms")


if __name__ == "__main__":
    main()
