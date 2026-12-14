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
    """Reads frames from a camera index, a video file or a folder of images."""

    def __init__(self, source: str | int, max_side: int = config.FRAME_MAX_SIDE):
        self.max_side = max_side
        self._cap = None
        self._files: list[str] = []
        self._next = 0
        text = str(source)
        if isinstance(source, int) or text.isdigit():
            self.kind, self.is_live = "camera", True
            self._cap = cv2.VideoCapture(int(text))
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            if not self._cap.isOpened():
                raise SourceError(f"cannot open camera {text}")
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
