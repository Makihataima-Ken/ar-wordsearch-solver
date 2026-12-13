"""Live pipeline on synthetic videos: speed, time per stage and how often the full detector runs.

    python -m experiments.exp_tracking      -> results/tracking.json
The time is the processing time of the pipeline per frame (no camera, no window)."""

import json
import time
from collections import Counter

import numpy as np

from experiments.common import RESULTS
from ar_wordsearch import preprocess as pp
from ar_wordsearch.pipeline import Pipeline
from ar_wordsearch.templates import load_templates
from tests.synth import EXAMPLE_1_ROWS, EXAMPLE_2_ROWS, EXAMPLE_WORDS, place_in_scene, render_sheet

FRAMES = 240


def static_pose(i):
    return dict(rot_deg=8, tilt_deg=12)


def moving_pose(i):
    m = max(0, i - 40)                                       # hold still to be read, then move
    return dict(rot_deg=8 + 25 * np.sin(m / 40), tilt_deg=12 + 15 * np.sin(m / 55), offset=(120 * np.sin(m / 30), 40 * np.sin(m / 23)))


def run(name, rows, pose, templates):
    sheet, corners = render_sheet(rows)
    pipeline = Pipeline(EXAMPLE_WORDS, templates)
    times, states = [], Counter()
    for i in range(FRAMES):
        frame, _, _ = place_in_scene(sheet, corners, scale=0.8, **pose(i))
        frame = pp.add_gaussian_noise(frame, 3, seed=i)       # camera noise, different every frame
        start = time.perf_counter()
        pipeline.process(frame, 0.0)
        times.append((time.perf_counter() - start) * 1000)
        states[pipeline.state.name] += 1
    stats = pipeline.stats
    result = {
        "frames": FRAMES, "grid": f"{len(rows)}x{len(rows[0])}",
        "median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)), "max_ms": float(max(times)),
        "median_fps": float(1000 / np.median(times)),
        "full_detections": stats["full_detections"], "full_detection_ratio": stats["full_detections"] / FRAMES,
        "solves": stats["solves"], "frames_per_state": dict(states),
        "stage_median_ms": {k: round(v, 2) for k, v in stats["stage_ms"].items()},
        "words": {r.word: r.status for r in pipeline.results},
    }
    print(name, json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in result.items()}))
    return result


if __name__ == "__main__":
    templates = load_templates()
    out = {"static_10x10": run("static_10x10", EXAMPLE_1_ROWS, static_pose, templates),
           "moving_10x10": run("moving_10x10", EXAMPLE_1_ROWS, moving_pose, templates),
           "moving_12x12": run("moving_12x12", EXAMPLE_2_ROWS, moving_pose, templates)}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "tracking.json").write_text(json.dumps(out, indent=2))
    print("wrote", RESULTS / "tracking.json")
