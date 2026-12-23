"""Pipeline orchestration: solving one still frame, and the live frame-by-frame pipeline."""

import cv2
import numpy as np

from . import config
from . import preprocess as pp
from .grid_detect import detect_grid
from .grid_layout import build_cell_map, build_layout, make_layout, scaled_H_inv, warp_grid
from .occlusion import OcclusionMask
from .orientation import choose_orientation
from .path_search import solve_paths
from .overlay import CANVAS_CELL, STATE_COLORS, CanvasCache, draw_status_bar, mask_occluded, project_overlay
from .reader import letters_of, read_grid
from .search import solve
from .stability import FrameAverager, LetterVoter, SteadyGate, sheet_changed
from .state_machine import Signals, State, next_state
from .templates import TemplateSet
from .tracker import CornerSmoother, PoseTracker, TrackResult
from .types import CellRead, GridLayout, WordResult
from .video import StageTimer

OCCLUSION_CELL = 16        # px per cell of the small view used for the occlusion mask


def solve_still(frame_bgr: np.ndarray, words: list[str], templates: TemplateSet, solver=solve
                ) -> tuple[GridLayout, list[list[CellRead]], list[WordResult]] | None:
    """Detect the grid, warp it, read the letters upright and search the words.
    None when the frame shows no grid. `solver` is the word search (straight lines by default,
    path_search.solve_paths for free-path puzzles)."""
    detection = detect_grid(frame_bgr)
    if detection is None:
        return None
    gray = pp.to_gray(frame_bgr)
    layout = build_layout(gray, detection.corners)
    if layout is None:
        return None
    return choose_orientation(gray, layout, templates, words, solver)


# ---- live pipeline ----------------------------------------------------------------------

def _align(corners: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, float]:
    """Cyclic shift of `corners` closest to `reference` and their mean distance. A fresh
    detection names the corners by image position; the tracked grid has its own first corner."""
    best, best_d = corners, float("inf")
    for k in range(4):
        rolled = np.roll(corners, k, axis=0)
        d = float(np.linalg.norm(rolled - reference, axis=1).mean())
        if d < best_d:
            best, best_d = rolled, d
    return best.astype(np.float32), best_d


class Pipeline:
    """Processes one frame at a time and returns the same frame with everything drawn on it.

    SEARCH  detect the grid in the whole frame.
    LOCK    follow it with the tracker until it is steady and sharp.
    READ    read the letters on several frames, vote, search the words.
    TRACK   follow the sheet and project the highlights. Every VERIFY_EVERY frames one detection
            corrects drift and one read checks the sheet; on a steady frame that read also votes,
            so letters read wrong at first are corrected over time.
    LOST    tracking failed: try to get the sheet back for a few frames, else SEARCH.

    Every handler gets two gray images. `gray` is the frame as it came and is what the tracker
    follows. `clean` is the mean of the last still frames (see stability.FrameAverager), with
    less sensor noise: the detector, the reader and the occlusion mask look at that one. While
    anything moves, the two are the same image."""

    def __init__(self, words: list[str], templates: TemplateSet, debug: bool = False, free_path: bool = False):
        self.words, self.templates, self.debug = list(words), templates, debug
        self.free_path = free_path                 # words may bend at every letter (path_search)
        self.label = ""                            # shown in the status bar (word list, language)
        self._solver = solve_paths if free_path else solve
        self._choice: dict[str, int] = {}          # free-path: which of a word's paths is shown
        self.timer = StageTimer()
        self._frames = self._detections = self._solves = self._updates = 0
        self._solved_letters = None
        self._averager = FrameAverager()
        self.reset()

    # -- public ---------------------------------------------------------------------------

    def reset(self) -> None:
        """Forget the sheet and start searching (key `r`, or a replaced sheet)."""
        self.state = State.SEARCH
        self.results = [WordResult(w, "missing", ()) for w in self.words]
        self._choice = {}
        self.letters: list[str] = []
        self._tracker, self._smoother, self._gate = PoseTracker(), CornerSmoother(), SteadyGate()
        self._canvas = CanvasCache()
        self._voter = self._occlusion = self._reads = None
        self._rows = self._cols = 0
        self._corners = None
        self._lost = self._since_verify = self._since_fix = 0
        self._travel = 0.0
        self._last_tracked = None
        self._solved_letters = None

    def set_words(self, words: list[str]) -> None:
        """Use another word list. The sheet is found and read again, since the side of the
        sheet that is up is chosen with the help of the words."""
        self.words = list(words)
        self.reset()

    def set_templates(self, templates: TemplateSet) -> None:
        """Read with other letter templates (English or Arabic) from the next sheet on."""
        self.templates = templates
        self.reset()

    def set_free_path(self, free_path: bool) -> None:
        """Switch between straight words and words that may bend at every letter."""
        self.free_path = free_path
        self._solver = solve_paths if free_path else solve
        self.reset()

    @property
    def corners(self) -> np.ndarray | None:
        """Grid corners used for the last frame (full-frame px), None before a grid was seen."""
        return self._corners

    @property
    def alternatives(self) -> dict[str, int]:
        """Free-path mode: number of different paths of every found word."""
        return {r.word: len(r.occurrences) for r in self.results if r.occurrences}

    def next_alternative(self) -> None:
        """Free-path mode (key `n`): show the next path of every word that has several."""
        for result in self.results:
            if len(result.occurrences) > 1:
                self._choice[result.word] = (self._choice.get(result.word, 0) + 1) % len(result.occurrences)

    def _highlights(self) -> np.ndarray:
        """Canvas of what is to be drawn for the current results."""
        if not self.free_path:
            return self._canvas.get(self._rows, self._cols, self.results)
        paths = tuple(r.occurrences[self._choice.get(r.word, 0)].cells if r.occurrences else None
                      for r in self.results)
        return self._canvas.get_paths(self._rows, self._cols, paths)

    @property
    def stats(self) -> dict:
        return {"frames": self._frames, "full_detections": self._detections, "solves": self._solves,
                "updates": self._updates, "stage_ms": self.timer.summary()}

    def process(self, frame_bgr: np.ndarray, fps: float = 0.0) -> np.ndarray:
        if self.state is State.TRACK and self._voter is None:
            self.reset()                       # solved from a still image: nothing to track or vote with
        self._frames += 1
        out = frame_bgr.copy()
        gray = pp.to_gray(frame_bgr)
        with self.timer.stage("average"):
            clean = self._averager.update(gray)
        handler = {State.SEARCH: self._search, State.LOCK: self._lock, State.READ: self._read,
                   State.TRACK: self._track, State.LOST: self._lost_step}[self.state]
        signals = handler(clean, gray, out)
        previous, self.state = self.state, next_state(self.state, signals)
        if self.state is State.SEARCH and previous is not State.SEARCH:
            self.reset()
        elif self.state is State.LOST and previous is not State.LOST:
            self._lost = 0
        elif self.state is State.TRACK and previous is State.READ:
            self._smoother.reset()
            self._since_verify = self._since_fix = 0
            self._travel, self._last_tracked = 0.0, self._tracker.corners
        if self.debug:
            self._draw_debug(out)
        with self.timer.stage("status"):
            draw_status_bar(out, self.results, self.state, fps, getattr(self.templates, "display", None),
                            self.label)
        return out

    def process_still(self, frame_bgr: np.ndarray, fps: float = 0.0) -> np.ndarray:
        """Solve one unrelated image completely (image-folder source): no tracking, no voting."""
        self._frames += 1
        previous, choice = self.results, self._choice
        self.reset()
        out = frame_bgr.copy()
        self._detections += 1
        with self.timer.stage("solve_still"):
            solved = solve_still(frame_bgr, self.words, self.templates, self._solver)
        if solved is not None:
            layout, self._reads, self.results = solved
            if self.results == previous:
                self._choice = choice              # same image again: keep the chosen paths
            self.letters = letters_of(self._reads)
            self._rows, self._cols, self._corners = layout.rows, layout.cols, layout.corners
            self._solves += 1
            self.state = State.TRACK
            project_overlay(out, self._highlights(), scaled_H_inv(layout, CANVAS_CELL))
        if self.debug:
            self._draw_debug(out)
        draw_status_bar(out, self.results, self.state, fps, getattr(self.templates, "display", None),
                        self.label)
        return out

    # -- helpers --------------------------------------------------------------------------

    def _detect(self, clean: np.ndarray):
        self._detections += 1
        with self.timer.stage("detect"):
            return detect_grid(clean)

    def _update_tracker(self, gray: np.ndarray):
        with self.timer.stage("track"):
            return self._tracker.update(gray)

    def _sharpness(self, clean: np.ndarray, corners: np.ndarray) -> float:
        """Sharpness of the grid area only (the background must not decide), at full contrast
        and without the part that is sensor noise: a dim frame is not blurred, and a noisy
        blurred frame is not sharp."""
        x0, y0 = np.maximum(np.floor(corners.min(axis=0)).astype(int), 0)
        x1, y1 = np.ceil(corners.max(axis=0)).astype(int)
        crop = clean[y0:y1, x0:x1]
        if not crop.size:
            return 0.0
        return pp.sharpness(crop, self._averager.residual_noise, normalize=True)

    def _outline(self, out: np.ndarray, corners: np.ndarray) -> None:
        cv2.polylines(out, [np.round(corners).astype(np.int32)], True, STATE_COLORS[self.state], 2, cv2.LINE_AA)

    # -- states ---------------------------------------------------------------------------

    def _search(self, clean, gray, out) -> Signals:
        detection = self._detect(clean)
        if detection is None:
            return Signals()
        self._tracker.start(gray, detection.corners)
        self._corners = detection.corners
        self._gate.reset()
        self._outline(out, detection.corners)
        return Signals(grid_detected=True)

    def _lock(self, clean, gray, out) -> Signals:
        track = self._update_tracker(gray)
        if not track.ok:
            return Signals(track_ok=False)
        self._corners = track.corners
        self._outline(out, track.corners)
        if not self._gate.update(track.corners, self._sharpness(clean, track.corners)):
            return Signals()
        # steady and sharp: take exact corners from a fresh detection of this frame
        detection = self._detect(clean)
        if detection is None:
            return Signals(track_ok=False)
        corners, shift = _align(detection.corners, track.corners)
        if shift > config.VERIFY_MAX_SHIFT:
            return Signals(track_ok=False)
        layout = build_layout(clean, corners)
        if layout is None:
            return Signals(track_ok=False)
        self._rows, self._cols, self._corners = layout.rows, layout.cols, corners
        self._tracker.start(gray, corners)
        self._voter = None
        return Signals(steady=True)

    def _read(self, clean, gray, out) -> Signals:
        track = self._update_tracker(gray)
        if not track.ok:
            return Signals(track_ok=False)
        self._corners = track.corners
        self._outline(out, track.corners)
        if not self._gate.update(track.corners, self._sharpness(clean, track.corners)):
            return Signals()                                    # moving or blurred: this frame is not read
        with self.timer.stage("read"):
            if self._voter is None:
                # first read decides which side of the sheet is up
                layout, reads, _ = choose_orientation(clean, make_layout(track.corners, self._rows, self._cols),
                                                      self.templates, self.words, self._solver,
                                                      self._averager.residual_noise)
                self._rows, self._cols, self._corners = layout.rows, layout.cols, layout.corners
                self._tracker.start(gray, layout.corners)
                self._voter = LetterVoter(layout.rows, layout.cols)
            else:
                layout = make_layout(track.corners, self._rows, self._cols)
                reads = read_grid(warp_grid(clean, layout), layout, self.templates,
                                  noise=self._averager.residual_noise)
            self._voter.add(reads)
        if not self._voter.ready:
            return Signals()
        self._reads = self._voter.result()
        self.letters = letters_of(self._reads)
        if self.letters != self._solved_letters:
            with self.timer.stage("solve"):
                self.results = self._solver(self._reads, self.words)
                self._choice = {}
            self._solved_letters = self.letters
            self._solves += 1
        self._occlusion = OcclusionMask(self._rows, self._cols)
        self._occlusion.set_reference(warp_grid(clean, layout, OCCLUSION_CELL))
        return Signals(read_done=True)

    def _track(self, clean, gray, out) -> Signals:
        track = self._update_tracker(gray)
        if not track.ok:
            return Signals(track_ok=False)
        self._since_verify += 1
        self._since_fix += 1
        step = float(np.linalg.norm(track.corners - self._last_tracked, axis=1).mean())
        self._travel += step
        self._last_tracked = track.corners
        if self._since_verify >= config.VERIFY_EVERY:
            self._since_verify = 0
            verdict = self._verify(clean, gray, track.corners, check_letters=True,
                                   vote=step <= config.STEADY_MOVE_PX)
            if verdict is not None:
                return verdict
            track = self._after_fix(track)
        elif self._travel >= config.VERIFY_TRAVEL_PX and self._since_fix >= config.VERIFY_MIN_GAP:
            self._verify(clean, gray, track.corners, check_letters=False)   # motion adds drift: correct it
            track = self._after_fix(track)
        self._corners = self._smoother.update(track.corners)
        layout = make_layout(self._corners, self._rows, self._cols)
        with self.timer.stage("overlay"):
            occluded = self._occlusion.update(warp_grid(clean, layout, OCCLUSION_CELL))
            if self._occlusion.fraction > config.SHEET_GONE_FRACTION:
                return Signals(track_ok=False)                  # nothing of the sheet is visible there
            canvas = mask_occluded(self._highlights(), occluded, CANVAS_CELL)
            project_overlay(out, canvas, scaled_H_inv(layout, CANVAS_CELL))
        return Signals()

    def _after_fix(self, track):
        """After a drift correction: restart the travel count and use the corrected corners."""
        self._travel, self._since_fix = 0.0, 0
        self._last_tracked = self._tracker.corners
        return TrackResult(True, self._tracker.corners, track.inliers, track.inlier_ratio, track.reproj_err)

    def _verify(self, clean, gray, tracked: np.ndarray, check_letters: bool, vote: bool = False) -> Signals | None:
        """Check while tracking: correct drift with one detection and, when asked, make sure the
        sheet still carries the letters that were read; with `vote` (a steady frame) that read is
        added to the letter votes. None = all fine."""
        detection = self._detect(clean)
        corners = tracked
        if detection is not None:
            aligned, shift = _align(detection.corners, tracked)
            if shift <= config.VERIFY_MAX_SHIFT:
                corners = aligned
                if shift > config.VERIFY_REKEY_SHIFT:
                    self._tracker.start(gray, aligned)
        if check_letters:
            fresh = self._fresh_read(clean, corners)
            if self._different_sheet(fresh):
                return Signals(sheet_changed=True)         # also when the stored read has become stale
            if vote and fresh is not None:
                self._add_votes(fresh)
        return None

    def _fresh_read(self, clean: np.ndarray, corners: np.ndarray) -> list[list[CellRead]] | None:
        """A read of the grid at `corners`, or None when the frame is not sharp enough."""
        if not self._gate.is_sharp(self._sharpness(clean, corners)):
            return None
        layout = make_layout(corners, self._rows, self._cols)
        with self.timer.stage("read"):
            return read_grid(warp_grid(clean, layout), layout, self.templates, noise=self._averager.residual_noise)

    def _add_votes(self, fresh: list[list[CellRead]]) -> None:
        """Vote with a read made while tracking (covered cells left out); search the words again
        when a letter changes."""
        self._voter.add(fresh, skip=self._occlusion.mask if self._occlusion is not None else None)
        self._reads = self._voter.result()
        letters = letters_of(self._reads)
        if letters != self.letters:
            with self.timer.stage("solve"):
                results = self._solver(self._reads, self.words)
            if results != self.results:
                self.results, self._choice = results, {}
            self.letters = self._solved_letters = letters
            self._updates += 1

    def _different_sheet(self, fresh: list[list[CellRead]] | None) -> bool:
        """True when the sheet must be read again: a fresh read shows other letters than the
        stored ones, or cells counted as covered are in fact clearly readable now."""
        if fresh is None:
            return False
        occluded = self._occlusion.mask if self._occlusion is not None else np.zeros((self._rows, self._cols), bool)
        if sheet_changed(self.letters, fresh, occluded):
            return True
        # A hand that was on the sheet while it was read is part of the occlusion reference:
        # once it leaves, those cells differ from the reference for ever and would stay "covered"
        # with their wrong letters. Covered cells cannot be read; if most of them can, read again.
        covered = [fresh[r][c] for r, c in zip(*np.nonzero(occluded))]
        clear = sum(cell.confidence >= config.LOW_CONF for cell in covered)
        return len(covered) >= 2 and clear > 0.5 * len(covered)

    def _lost_step(self, clean, gray, out) -> Signals:
        self._lost += 1
        if self._update_tracker(gray).ok:
            return Signals(track_ok=True)
        detection = self._detect(clean)
        if detection is not None:
            aligned, _ = _align(detection.corners, self._corners)
            layout = build_layout(clean, aligned)
            if layout is None or (layout.rows, layout.cols) != (self._rows, self._cols) \
                    or self._different_sheet(self._fresh_read(clean, aligned)):
                return Signals(reset=True)                      # a grid is there, but not the one we know
            self._tracker.start(gray, aligned)
            self._smoother.reset()
            self._travel, self._last_tracked = 0.0, aligned
            return Signals(track_ok=True)
        return Signals(track_ok=False, lost_frames=self._lost)

    # -- debug view -----------------------------------------------------------------------

    def _draw_debug(self, out: np.ndarray) -> None:
        """Tracked points, grid outline, the letters as read with their confidence, stage times."""
        if self.state is not State.SEARCH and self._corners is not None:
            for x, y in self._tracker.points:
                cv2.circle(out, (int(x), int(y)), 2, (0, 255, 255), -1)
            self._outline(out, self._corners)
        if self._reads is not None and self.state is State.TRACK:
            layout = make_layout(self._corners, self._rows, self._cols)
            for cell in build_cell_map(layout).values():
                read = self._reads[cell.row][cell.col]
                color = (0, 160, 0) if read.confidence >= config.LOW_CONF else (0, 0, 255)
                x, y = int(cell.center_frame[0]), int(cell.center_frame[1])
                cv2.putText(out, read.letter, (x - 14, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
                cv2.putText(out, f"{int(read.confidence * 100)}", (x - 14, y + 14), cv2.FONT_HERSHEY_SIMPLEX,
                            0.3, color, 1, cv2.LINE_AA)
        lines = [f"detections {self._detections}/{self._frames}"] + \
                [f"{name}: {ms:5.1f} ms" for name, ms in self.timer.last_ms.items()]
        x0, height = out.shape[1] - 220, 12 + 20 * len(lines)
        out[:height, x0:] = out[:height, x0:] // 4                 # dark panel behind the text
        for i, text in enumerate(lines):
            cv2.putText(out, text, (x0 + 10, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
