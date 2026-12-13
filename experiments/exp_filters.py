"""T1 experiment: Gaussian vs median vs bilateral filtering under noise and motion blur.

For every degradation x filter: PSNR against the clean frame, time per 1280x720 frame,
and letter-reading accuracy (filled in once the reader exists).
Run:  uv run python -m experiments.exp_filters      ->  results/filters.csv
"""

import cv2
import numpy as np

from ar_wordsearch import preprocess as pp
from experiments.common import fmt, letter_accuracy, make_scenes, median_ms, write_csv

DEGRADATIONS = {
    "gaussian_sigma10": lambda g: pp.add_gaussian_noise(g, 10, seed=1),
    "gaussian_sigma20": lambda g: pp.add_gaussian_noise(g, 20, seed=1),
    "salt_pepper_2pct": lambda g: pp.add_salt_pepper(g, 0.02, seed=1),
    "salt_pepper_5pct": lambda g: pp.add_salt_pepper(g, 0.05, seed=1),
    "motion_blur_7": lambda g: pp.motion_blur(g, 7, 20),
    "motion_blur_15": lambda g: pp.motion_blur(g, 15, 20),
}
FILTERS = ["none", "gaussian", "median", "bilateral"]


def main() -> None:
    scenes = list(make_scenes(5))
    rows = []
    for deg_name, degrade in DEGRADATIONS.items():
        for filt in FILTERS:
            psnrs, accs = [], []
            for frame, truth, _ in scenes:
                clean = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                restored = pp.denoise(degrade(clean), filt)
                psnrs.append(pp.psnr(clean, restored))
                accs.append(letter_accuracy(cv2.cvtColor(restored, cv2.COLOR_GRAY2BGR), truth))
            sample = degrade(cv2.cvtColor(scenes[0][0], cv2.COLOR_BGR2GRAY))
            ms = median_ms(lambda: pp.denoise(sample, filt))
            acc = None if accs[0] is None else float(np.mean(accs))
            rows.append([deg_name, filt, f"{np.mean(psnrs):.2f}", f"{ms:.2f}", fmt(acc)])
            print(*rows[-1], sep="\t")
    print("wrote", write_csv("filters.csv", ["degradation", "filter", "psnr_db", "ms_per_frame", "letter_accuracy"], rows))


if __name__ == "__main__":
    main()
