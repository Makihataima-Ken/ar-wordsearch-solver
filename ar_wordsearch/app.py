"""Live application loop: capture, process, draw on the same frame, handle keys."""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .video import FpsMeter, SourceError, StageTimer, VideoSource

WINDOW = "AR Word Search"
SNAPSHOT_DIR = Path("data") / "snapshots"
KEY_ESC, KEY_SPACE = 27, 32


def save_snapshot(frame: np.ndarray, directory: Path = SNAPSHOT_DIR) -> Path:
    """Save the raw frame as snap_<timestamp>.png without overwriting earlier ones."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path, n = directory / f"snap_{stamp}.png", 1
    while path.exists():
        path = directory / f"snap_{stamp}_{n}.png"
        n += 1
    cv2.imwrite(str(path), frame)
    return path


def draw_hud(frame: np.ndarray, fps: float, stage_ms: dict[str, float], debug: bool) -> None:
    """FPS counter (always) and per-stage times (debug) drawn on the frame itself."""
    lines = [f"FPS {fps:4.1f}"]
    if debug:
        lines += [f"{name}: {ms:5.1f} ms" for name, ms in stage_ms.items()]
    for i, text in enumerate(lines):
        org = (10, 28 + 24 * i)
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)


def run(args) -> int:
    try:
        source = VideoSource(args.source)
    except SourceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    fps, timer = FpsMeter(), StageTimer()
    frames, paused, debug = 0, False, args.debug
    raw = shown = None
    delay = 700 if source.kind == "images" else 1          # let still images stay visible
    with source:
        while True:
            if not paused or shown is None:
                with timer.stage("capture"):
                    ok, raw = source.read()
                if not ok:
                    break
                frames += 1
                fps.tick()
                with timer.stage("process"):
                    shown = raw.copy()                     # pipeline output goes here (T5)
                with timer.stage("draw"):
                    draw_hud(shown, fps.fps, timer.last_ms, debug)
            if not args.no_display:
                cv2.imshow(WINDOW, shown)
                key = cv2.waitKey(delay) & 0xFF
                if key in (ord("q"), KEY_ESC):
                    break
                if key == KEY_SPACE:
                    paused = not paused
                elif key == ord("s"):
                    print(f"snapshot saved: {save_snapshot(raw)}")
                elif key == ord("d"):
                    debug = not debug
            if args.max_frames and frames >= args.max_frames:
                break
    if not args.no_display:
        cv2.destroyAllWindows()
    if args.report:
        report = {"frames": frames, "median_fps": fps.median_fps, "stage_ms": timer.summary()}
        Path(args.report).write_text(json.dumps(report, indent=2))
    return 0
