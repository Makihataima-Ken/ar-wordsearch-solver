"""Live application loop: capture, process, draw on the same frame, handle keys."""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .overlay import draw_notice
from .pipeline import Pipeline
from .templates import load_templates
from .video import FpsMeter, SourceError, StageTimer, VideoSource
from .wordlists import WordListError, WordLists, discover, script_of

WINDOW = "AR Word Search"
SNAPSHOT_DIR = Path("data") / "snapshots"
KEY_ESC, KEY_SPACE = 27, 32
RELOAD_INTERVAL = 0.5      # s between two looks at whether the words file was saved again
NOTICE_SECONDS = 2.0       # how long a message stays on screen after a key


def save_snapshot(frame: np.ndarray, directory: Path = SNAPSHOT_DIR, solved: np.ndarray | None = None) -> Path:
    """Save the raw frame as snap_<timestamp>.png without overwriting earlier ones. `solved`, the
    same frame with the drawn words, goes to the folder solved/ under the same name: the
    experiments read every image in `directory`, and they need the raw frames only."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path, n = directory / f"snap_{stamp}.png", 1
    while path.exists():
        path = directory / f"snap_{stamp}_{n}.png"
        n += 1
    cv2.imwrite(str(path), frame)
    if solved is not None:
        (directory / "solved").mkdir(exist_ok=True)
        cv2.imwrite(str(directory / "solved" / path.name), solved)
    return path


def ask_words_file(start: Path) -> str | None:
    """File dialog to pick a words file; None when cancelled or when tkinter is missing.
    The video stands still while the dialog is open."""
    try:
        import tkinter
        from tkinter import filedialog
    except ImportError:
        print("warning: tkinter is missing, so there is no file dialog: give --words a folder "
              "and use the [ ] keys", file=sys.stderr)
        return None
    root = tkinter.Tk()
    root.withdraw()
    root.attributes("-topmost", True)                      # in front of the video window
    try:
        path = filedialog.askopenfilename(parent=root, title="Words file", initialdir=str(start),
                                          filetypes=[("Word lists", "*.txt"), ("All files", "*.*")])
    finally:
        root.destroy()
    return path or None


def load_reader(lang: str):
    """Letter templates for the alphabet on the sheet (both loaders keep what they loaded)."""
    if lang == "ar":
        from .arabic import load_arabic_templates
        return load_arabic_templates()
    return load_templates()


def _ascii(text: str) -> str:
    """OpenCV's built-in font draws ASCII only."""
    return text.encode("ascii", "replace").decode("ascii")


def _print(text: str, error: bool = False) -> None:
    """print() that survives a console without the letters of a file name (a Windows code page
    and an Arabic folder name): such letters become '?'."""
    stream = sys.stderr if error else sys.stdout
    try:
        print(text, file=stream)
    except UnicodeEncodeError:
        encoding = getattr(stream, "encoding", None) or "ascii"
        print(text.encode(encoding, "replace").decode(encoding), file=stream)


class Controls:
    """What the keys change while the program runs: the word list (`]` `[` `o`, or saving the
    file), the alphabet of the sheet (`l`) and the search mode (`f`). Every change makes the
    pipeline search and read the sheet again. A new list also sets the alphabet from its letters."""

    def __init__(self, lists: WordLists, lang: str, debug: bool = False, free_path: bool = False,
                 clock=time.monotonic):
        self.lists, self.lang, self._clock = lists, lang, clock
        self.pipeline = Pipeline(lists.words, load_reader(lang), debug=debug, free_path=free_path)
        self._notice, self._notice_until = "", float("-inf")
        self._update_label()

    def handle_key(self, key: int) -> bool:
        """Act on a key. True when the pipeline changed, so the frame on screen is out of date."""
        if key == ord("]"):
            return self.step(1)
        if key == ord("["):
            return self.step(-1)
        if key == ord("o"):
            return self.open_file()
        if key == ord("l"):
            return self.set_lang("en" if self.lang == "ar" else "ar")
        if key == ord("f"):
            return self.set_free_path(not self.pipeline.free_path)
        return False

    def step(self, delta: int) -> bool:
        if len(self.lists.files) < 2:
            self._say("only one word list: give --words a folder, or press o")
            return False
        try:
            skipped = self.lists.step(delta)
        except WordListError as exc:
            self._warn(f"{exc}; no other word list can be used")
            return False
        for message in skipped:
            self._warn(message)
        return self._use_list()

    def open_file(self) -> bool:
        path = ask_words_file(self.lists.path.parent)
        if path is None:
            return False
        try:
            self.lists.load(path)
        except WordListError as exc:
            self._warn(str(exc))
            return False
        return self._use_list()

    def poll(self) -> bool:
        """Read the words file again when it was saved with other words. True when it was."""
        try:
            if not self.lists.reload_if_changed():
                return False
        except WordListError as exc:
            self._warn(f"{exc}; the previous words stay")
            return False
        return self._use_list(reloaded=True)

    def set_lang(self, lang: str) -> bool:
        self.lang = lang
        self.pipeline.set_templates(load_reader(lang))
        self._update_label()
        self._say(f"sheet language: {lang.upper()}")
        return True

    def set_free_path(self, free_path: bool) -> bool:
        self.pipeline.set_free_path(free_path)
        self._update_label()
        self._say("free path: words may bend at every letter" if free_path else "straight words only")
        return True

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """The frame to show: a copy with the latest message on it while that lasts."""
        if self._clock() >= self._notice_until:
            return frame
        frame = frame.copy()
        draw_notice(frame, self._notice)
        return frame

    def _use_list(self, reloaded: bool = False) -> bool:
        lang = script_of(self.lists.words)
        if lang != self.lang:
            self.lang = lang
            self.pipeline.set_templates(load_reader(lang))
        self.pipeline.set_words(self.lists.words)
        self._update_label()
        n = len(self.lists.words)
        self._say(f"{'words reloaded' if reloaded else 'words'}: {self.lists.label} ({n}) | {lang.upper()}",
                  console=f"words: {self.lists.path} ({n} words, {lang})")
        return True

    def _update_label(self) -> None:
        parts = [self.lists.label, self.lang.upper()] + (["PATH"] if self.pipeline.free_path else [])
        self.pipeline.label = _ascii(" | ".join(parts))

    def _say(self, notice: str, console: str | None = None) -> None:
        _print(console or notice)
        self._show(notice)

    def _warn(self, message: str) -> None:
        _print(f"warning: {message}", error=True)
        self._show(f"warning: {message}")

    def _show(self, notice: str) -> None:
        self._notice, self._notice_until = _ascii(notice), self._clock() + NOTICE_SECONDS


def report_problem(path: Path) -> str | None:
    """Why a report cannot be written to `path`, or None when it can."""
    if path.is_dir():
        return f"--report needs a file name, and {path} is a folder (try {path / 'report.json'})"
    if not path.parent.is_dir():
        return f"--report: there is no folder {path.parent}"
    return None


def run(args) -> int:
    problem = report_problem(Path(args.report)) if args.report else None
    if problem:                                            # the report is written at exit: say it now, not then
        _print(f"error: {problem}", error=True)
        return 2
    paths = [args.words] if isinstance(args.words, (str, Path)) else list(args.words)
    lists = WordLists(discover(paths), interval=RELOAD_INTERVAL)
    if not lists.files:
        _print(f"error: no words files in {', '.join(map(str, paths))}", error=True)
        return 2
    try:
        skipped = lists.start()
    except WordListError as exc:
        _print(f"error: {exc}", error=True)
        return 2
    for message in skipped:
        _print(f"warning: {message}", error=True)
    camera = {name: value for name in ("exposure", "gain")
              if (value := getattr(args, name, None)) is not None}
    if getattr(args, "camera_size", None):
        camera["size"] = args.camera_size
    try:
        source = VideoSource(args.source, **camera)
    except SourceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if camera and getattr(source, "kind", "") != "camera":
        print("warning: --exposure, --gain and --camera-size apply to a camera only", file=sys.stderr)
    got = getattr(source, "size", None)
    if "size" in camera and got and tuple(got) != tuple(camera["size"]):
        print(f"warning: the camera gives {got[0]}x{got[1]}, not {camera['size'][0]}x{camera['size'][1]}",
              file=sys.stderr)
    for name in getattr(source, "rejected", ()):
        print(f"warning: the camera did not accept --{name} {camera[name]:g}", file=sys.stderr)

    lang = getattr(args, "lang", "auto")
    if lang not in ("en", "ar"):
        lang = script_of(lists.words)
    controls = Controls(lists, lang, debug=args.debug, free_path=getattr(args, "free_path", False))
    pipeline = controls.pipeline
    stills = source.kind == "images"                       # unrelated images: solve each one completely
    fps, timer = FpsMeter(), StageTimer()
    frames, paused, exit_code = 0, False, 0
    raw = shown = None
    again = False                                          # show the current frame once more, solved anew
    delay = 1500 if stills else 1                          # let still images stay visible

    def solve_again() -> np.ndarray:
        """After a change, solve the frame on screen when no new frame comes (still image or
        paused camera). A paused camera then goes on from a fresh search."""
        out = pipeline.process_still(raw, fps.fps)
        if not stills:
            pipeline.reset()
        return out

    with source:
        while True:
            if (not paused and not again) or shown is None:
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
            again = False
            changed = controls.poll()                      # the words file was saved with other words
            if not args.no_display:
                with timer.stage("draw"):
                    cv2.imshow(WINDOW, controls.draw(shown))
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
                    path = save_snapshot(raw, solved=shown)
                    placed = sum(r.status != "missing" for r in pipeline.results)
                    print(f"snapshot saved: {path}, solved view in {path.parent / 'solved'} "
                          f"({pipeline.state.name}, {placed}/{len(pipeline.words)} words)")
                elif key == ord("d"):
                    pipeline.debug = not pipeline.debug
                elif key == ord("r"):
                    pipeline.reset()
                elif key == ord("n"):                      # free-path mode: next way to trace each word
                    pipeline.next_alternative()
                    if stills:
                        shown, again = pipeline.process_still(raw, fps.fps), True
                elif controls.handle_key(key):             # ] [ o l f: other words, alphabet or mode
                    changed = True
            if changed and (stills or paused):
                shown, again = solve_again(), True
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
                  "words_file": str(lists.path), "lang": controls.lang, "free_path": pipeline.free_path,
                  "stage_ms": timer.summary(), "pipeline_stage_ms": stats["stage_ms"]}
        Path(args.report).write_text(json.dumps(report, indent=2))
    return exit_code
