"""T1 experiment: Otsu vs adaptive threshold (and background normalization) under uneven lighting.

Ink masks are compared inside the grid with the mask of the evenly lit scene (IoU).
Letter accuracy is filled in once the reader exists.
Run:  uv run python -m experiments.exp_threshold    ->  results/threshold.csv
"""

import cv2
import numpy as np

from ar_wordsearch import preprocess as pp
from experiments.common import fmt, letter_accuracy, make_scenes, median_ms, quad_mask, write_csv

METHODS = {
    "otsu": lambda g: pp.binarize(g, "otsu"),
    "adaptive": lambda g: pp.binarize(g, "adaptive"),
    "clahe+otsu": lambda g: pp.binarize(pp.clahe(g), "otsu"),
    "normalize+otsu": lambda g: pp.binarize(pp.normalize_background(g), "otsu"),
}
STRENGTHS = [0.0, 0.3, 0.6, 0.9]


def main() -> None:
    scenes = list(make_scenes(5))
    rows = []
    for strength in STRENGTHS:
        accs = []
        shaded_scenes = []
        for frame, truth, corners in scenes:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faded = (90 + gray * 0.6).astype(np.uint8)          # weaker print contrast
            shaded = pp.add_illumination_gradient(faded, strength, 30)
            shaded_scenes.append((faded, shaded, quad_mask(gray.shape, corners) > 0))
            accs.append(letter_accuracy(cv2.cvtColor(shaded, cv2.COLOR_GRAY2BGR), truth))
        for name, method in METHODS.items():
            ious = []
            for faded, shaded, inside in shaded_scenes:
                truth_ink = (pp.binarize(faded, "otsu") > 0) & inside
                ink = (method(shaded) > 0) & inside
                ious.append((truth_ink & ink).sum() / max((truth_ink | ink).sum(), 1))
            ms = median_ms(lambda: method(shaded_scenes[0][1]))
            rows.append([f"{strength:.1f}", name, f"{np.mean(ious):.3f}", f"{ms:.2f}"])
            print(*rows[-1], sep="\t")
        acc = None if accs[0] is None else float(np.mean(accs))
        rows.append([f"{strength:.1f}", "pipeline_letter_accuracy", fmt(acc), ""])
    print("wrote", write_csv("threshold.csv", ["gradient_strength", "method", "ink_iou", "ms_per_frame"], rows))


if __name__ == "__main__":
    main()
