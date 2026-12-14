"""The five explicit states of the live system and the rule for moving between them."""

from dataclasses import dataclass
from enum import Enum

from . import config


class State(Enum):
    SEARCH = "SEARCH"   # looking for a grid
    LOCK = "LOCK"       # grid found, waiting until it is steady and sharp
    READ = "READ"       # reading letters over several frames
    TRACK = "TRACK"     # letters known, following the sheet and drawing
    LOST = "LOST"       # tracking failed, trying to get the sheet back


@dataclass
class Signals:
    """What happened in the current frame."""
    grid_detected: bool = False
    steady: bool = False
    read_done: bool = False
    track_ok: bool = True
    lost_frames: int = 0
    sheet_changed: bool = False
    reset: bool = False


def next_state(state: State, s: Signals) -> State:
    if s.reset:
        return State.SEARCH
    if state is State.SEARCH:
        return State.LOCK if s.grid_detected else State.SEARCH
    if state is State.LOCK:
        if not s.track_ok:
            return State.SEARCH
        return State.READ if s.steady else State.LOCK
    if state is State.READ:
        if not s.track_ok:
            return State.SEARCH        # nothing has been read yet, so there is nothing to recover: start over
        return State.TRACK if s.read_done else State.READ
    if state is State.TRACK:
        if s.sheet_changed:
            return State.SEARCH
        return State.TRACK if s.track_ok else State.LOST
    if state is State.LOST:
        if s.track_ok:
            return State.TRACK
        return State.SEARCH if s.lost_frames >= config.LOST_MAX_FRAMES else State.LOST
    return state
