"""Reprojection error of the pose at the four grid corners, where the true homography is known.

    python -m experiments.exp_projection    -> results/projection.csv
Three numbers per pose: the error of a fresh detection; the error of the bare tracker after
it followed the sheet from the frontal pose to this pose in 30 frames (drift); and the error
of the full pipeline over the same motion (tracker + drift correction + smoothing), which is
the error of the drawn overlay."""

import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from experiments.common import write_csv
from ar_wordsearch.grid_detect import detect_grid
from ar_wordsearch.pipeline import Pipeline
from ar_wordsearch.state_machine import State
from ar_wordsearch.templates import load_templates
from ar_wordsearch.tracker import PoseTracker
from tests.synth import EXAMPLE_1_ROWS, EXAMPLE_WORDS, place_in_scene, render_sheet

ROTATIONS = [0, 30, 60, 90, 135, 180, 270]
TILTS = [0, 15, 30, 45, 60]
STEPS = 30


def corner_error(found: np.ndarray, truth: np.ndarray) -> float:
    """Mean corner distance, for the best naming of the first corner."""
    return min(float(np.linalg.norm(np.roll(found, k, axis=0) - truth, axis=1).mean()) for k in range(4))


def measure_rotation(rot: int) -> list[list]:
    """One row of numbers per tilt for this rotation."""
    cv2.setNumThreads(1)                                   # the rotations run side by side, one per process
    sheet, corners = render_sheet(EXAMPLE_1_ROWS)
    templates = load_templates()
    rows = []
    for tilt in TILTS:
        frame, truth, _ = place_in_scene(sheet, corners, scale=0.8, rot_deg=rot, tilt_deg=tilt)
        detection = detect_grid(frame)
        detect_err = corner_error(detection.corners, truth) if detection is not None else float("nan")

        start, truth0, _ = place_in_scene(sheet, corners, scale=0.8)
        tracker = PoseTracker()
        tracker.start(cv2.cvtColor(start, cv2.COLOR_BGR2GRAY), truth0.astype(np.float32))
        track_err, ok = float("nan"), True
        for i in range(1, STEPS + 1):
            f, t, _ = place_in_scene(sheet, corners, scale=0.8, rot_deg=rot * i / STEPS, tilt_deg=tilt * i / STEPS)
            result = tracker.update(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
            if not result.ok:
                ok = False
                break
            track_err = float(np.linalg.norm(result.corners - t, axis=1).mean())
        pipeline = Pipeline(EXAMPLE_WORDS, templates)
        for _ in range(40):
            pipeline.process(start)
            if pipeline.state is State.TRACK:
                break
        errors = []
        for i in range(1, STEPS + 1):
            f, t, _ = place_in_scene(sheet, corners, scale=0.8, rot_deg=rot * i / STEPS, tilt_deg=tilt * i / STEPS)
            pipeline.process(f)
            if pipeline.state is not State.TRACK:
                break
            errors.append(float(np.linalg.norm(pipeline.corners - t, axis=1).mean()))
        pipe = f"{errors[-1]:.2f}" if len(errors) == STEPS else "lost"
        worst = f"{max(errors):.2f}" if errors else ""
        rows.append([rot, tilt, f"{detect_err:.2f}", f"{track_err:.2f}" if ok else "lost", pipe, worst])
        print(f"rot {rot:3d} tilt {tilt:2d}  detection {detect_err:5.2f} px   tracker {'%5.2f px' % track_err if ok else 'lost'}"
              f"   pipeline end {pipe} worst {worst}")
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=min(len(ROTATIONS), max(1, (os.cpu_count() or 2) // 2))) as pool:
        rows = [row for part in pool.map(measure_rotation, ROTATIONS) for row in part]
    print("wrote", write_csv("projection.csv", ["rot_deg", "tilt_deg", "detection_error_px", "tracker_error_px",
                                                "pipeline_error_end_px", "pipeline_error_worst_px"], rows))
