"""Live application loop: capture, process, draw on the same frame, handle keys."""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .pipeline import Pipeline
from .search import load_words
from .templates import load_templates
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


def run(args) -> int:
    try:
        words = load_words(args.words)
    except OSError as exc:
        print(f"error: cannot read words file {args.words}: {exc.strerror or exc}", file=sys.stderr)
        return 2
    except UnicodeDecodeError:
        print(f"error: words file {args.words} is not UTF-8 text (save it as UTF-8)", file=sys.stderr)
        return 2
    if not words:
        print(f"error: words file {args.words} contains no words", file=sys.stderr)
        return 2
    camera = {name: value for name in ("exposure", "gain")
              if (value := getattr(args, name, None)) is not None}
    try:
        source = VideoSource(args.source, **camera)
    except SourceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if camera and getattr(source, "kind", "") != "camera":
        print("warning: --exposure and --gain apply to a camera only", file=sys.stderr)
    for name in getattr(source, "rejected", ()):
        print(f"warning: the camera did not accept --{name} {camera[name]:g}", file=sys.stderr)

    if getattr(args, "lang", "en") == "ar":
        from .arabic import load_arabic_templates
        templates = load_arabic_templates()
    else:
        templates = load_templates()
    pipeline = Pipeline(words, templates, debug=args.debug, free_path=getattr(args, "free_path", False))
    stills = source.kind == "images"                       # unrelated images: solve each one completely
    fps, timer = FpsMeter(), StageTimer()
    frames, paused, exit_code = 0, False, 0
    raw = shown = None
    delay = 1500 if stills else 1                          # let still images stay visible
    with source:
        while True:
            if not paused or shown is None:
                with timer.stage("capture"):
                    ok, raw = source.read()
                    if ok and args.mirror:
                        raw = cv2.flip(raw, 1)             # the camera delivers a mirror image: undo it first
                if not ok:
                    if source.is_live:                     # a file that ends is normal, a camera that stops is not
                        print("error: the camera stopped delivering frames", file=sys.stderr)
                        exit_code = 3
                    break
                frames += 1
                fps.tick()
                with timer.stage("process"):
                    shown = pipeline.process_still(raw, fps.fps) if stills else pipeline.process(raw, fps.fps)
            if not args.no_display:
                with timer.stage("draw"):
                    cv2.imshow(WINDOW, shown)
                key = cv2.waitKey(delay) & 0xFF
                if key in (ord("q"), KEY_ESC):
                    break
                try:
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    # Some HighGUI backends raise when the window no longer exists.
                    break
                if key == KEY_SPACE:
                    paused = not paused
                elif key == ord("s"):
                    print(f"snapshot saved: {save_snapshot(raw)}")
                elif key == ord("d"):
                    pipeline.debug = not pipeline.debug
                elif key == ord("r"):
                    pipeline.reset()
                elif key == ord("n"):                      # free-path mode: next way to trace each word
                    pipeline.next_alternative()
                    if stills:
                        shown = pipeline.process_still(raw, fps.fps)
            if args.max_frames and frames >= args.max_frames:
                break
    if not args.no_display:
        cv2.destroyAllWindows()
    if args.report:
        stats = pipeline.stats
        report = {"frames": frames, "median_fps": fps.median_fps,
                  "full_detection_ratio": stats["full_detections"] / max(frames, 1),
                  "final_state": pipeline.state.name,
                  "words": {r.word: r.status for r in pipeline.results},
                  "paths_per_word": pipeline.alternatives if pipeline.free_path else None,
                  "stage_ms": timer.summary(), "pipeline_stage_ms": stats["stage_ms"]}
        Path(args.report).write_text(json.dumps(report, indent=2))
    return exit_code
