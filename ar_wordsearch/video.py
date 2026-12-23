"""Frame sources (camera, video file, image folder) behind one interface, plus timing helpers."""

import os
import statistics
import time
from collections import deque
from contextlib import contextmanager

import cv2
import numpy as np

from . import config

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


class SourceError(Exception):
    """The requested video source cannot be opened."""


class VideoSource:
    """Reads frames from a camera index, a video file or a folder of images.

    `exposure` and `gain` fix those camera settings (camera sources only; None leaves the
    camera's automatic control on). In a dim room the automatic control picks a long exposure,
    which blurs every movement; a short fixed exposure with more gain gives sharp but noisy
    frames, and noise is what the pipeline can remove. The values are passed to the driver
    as they are and their meaning differs between drivers (on Windows the exposure is usually
    a power of two in seconds: -6 is 1/64 s). Settings the camera did not take are listed in
    `rejected`.

    `size` (width, height) asks a camera for another frame size than 1280x720; frames that
    size are then kept whole. More pixels per grid cell read better (a sheet held at the same
    distance); the camera may give a smaller size, and `size` is then what it gives."""

    def __init__(self, source: str | int, max_side: int = config.FRAME_MAX_SIDE,
                 exposure: float | None = None, gain: float | None = None,
                 size: tuple[int, int] | None = None):
        self.max_side = max(max_side, *size) if size else max_side
        self.rejected: list[str] = []
        self.size: tuple[int, int] | None = None
        self._cap = None
        self._files: list[str] = []
        self._next = 0
        text = str(source)
        if isinstance(source, int) or text.isdigit():
            self.kind, self.is_live = "camera", True
            self._cap = cv2.VideoCapture(int(text))
            width, height = size or (1280, 720)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if not self._cap.isOpened():
                raise SourceError(f"cannot open camera {text}")
            self.size = (int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            self._configure(exposure, gain)
        elif os.path.isdir(text):
            self.kind, self.is_live = "images", False
            self._files = sorted(os.path.join(text, f) for f in os.listdir(text)
                                 if f.lower().endswith(IMAGE_EXTENSIONS))
            if not self._files:
                raise SourceError(f"no images in folder {text}")
        else:
            self.kind, self.is_live = "video", False
            if not os.path.isfile(text):
                raise SourceError(f"cannot open video file {text}")
            self._cap = cv2.VideoCapture(text)
            if not self._cap.isOpened():
                raise SourceError(f"cannot open video file {text}")

    def _configure(self, exposure: float | None, gain: float | None) -> None:
        """Apply manual exposure and gain, and note what the camera refused."""
        if exposure is not None:
            # "manual" is 0.25 for some drivers and 1 for others; a driver ignores the value it
            # does not know. The exposure itself is checked below.
            for manual in (0.25, 1):
                self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual)
            self._set("exposure", cv2.CAP_PROP_EXPOSURE, exposure)
        if gain is not None:
            self._set("gain", cv2.CAP_PROP_GAIN, gain)

    def _set(self, name: str, prop: int, value: float) -> None:
        accepted = self._cap.set(prop, float(value))
        if not accepted or abs(self._cap.get(prop) - value) > 0.5:
            self.rejected.append(name)

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Next frame as (True, BGR image), or (False, None) when the source has ended."""
        frame = None
        if self._cap is not None:
            ok, frame = self._cap.read()
            if not ok:
                return False, None
        else:
            while frame is None:                       # skip files that fail to decode
                if self._next >= len(self._files):
                    return False, None
                frame = cv2.imread(self._files[self._next])
                self._next += 1
        return True, self._fit(frame)

    def _fit(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        longest = max(h, w)
        if longest <= self.max_side:
            return frame
        s = self.max_side / longest
        return cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


class FpsMeter:
    """Rolling FPS over the last `window` frame intervals and median FPS over the whole run."""

    def __init__(self, window: int = 30, clock=time.perf_counter):
        self._clock = clock
        self._last = None
        self._recent = deque(maxlen=window)
        self._all: list[float] = []

    def tick(self) -> None:
        now = self._clock()
        if self._last is not None:
            dt = now - self._last
            self._recent.append(dt)
            self._all.append(dt)
        self._last = now

    @property
    def fps(self) -> float:
        total = sum(self._recent)
        return len(self._recent) / total if total > 0 else 0.0

    @property
    def median_fps(self) -> float:
        if not self._all:
            return 0.0
        med = statistics.median(self._all)
        return 1.0 / med if med > 0 else 0.0


class StageTimer:
    """Measures named pipeline stages: `with timer.stage("detect"): ...`."""

    def __init__(self):
        self.last_ms: dict[str, float] = {}
        self._history: dict[str, list[float]] = {}

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            ms = (time.perf_counter() - start) * 1000
            self.last_ms[name] = ms
            self._history.setdefault(name, []).append(ms)

    def summary(self) -> dict[str, float]:
        """Median milliseconds per stage."""
        return {name: statistics.median(values) for name, values in self._history.items()}
