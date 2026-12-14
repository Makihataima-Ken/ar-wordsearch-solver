import pytest

from ar_wordsearch import config
from ar_wordsearch.state_machine import Signals, State, next_state

S = State


@pytest.mark.parametrize("state", list(State))
def test_reset_goes_to_search_from_anywhere(state):
    assert next_state(state, Signals(reset=True, grid_detected=True, steady=True, read_done=True)) is S.SEARCH


@pytest.mark.parametrize("state,signals,expected", [
    (S.SEARCH, Signals(grid_detected=True), S.LOCK),
    (S.SEARCH, Signals(), S.SEARCH),
    (S.LOCK, Signals(track_ok=False, steady=True), S.SEARCH),
    (S.LOCK, Signals(steady=True), S.READ),
    (S.LOCK, Signals(), S.LOCK),
    (S.READ, Signals(track_ok=False, read_done=True), S.SEARCH),
    (S.READ, Signals(read_done=True), S.TRACK),
    (S.READ, Signals(), S.READ),
    (S.TRACK, Signals(sheet_changed=True), S.SEARCH),
    (S.TRACK, Signals(track_ok=False), S.LOST),
    (S.TRACK, Signals(), S.TRACK),
    (S.LOST, Signals(track_ok=True), S.TRACK),
    (S.LOST, Signals(track_ok=False, lost_frames=config.LOST_MAX_FRAMES), S.SEARCH),
    (S.LOST, Signals(track_ok=False, lost_frames=config.LOST_MAX_FRAMES - 1), S.LOST),
])
def test_transition_table(state, signals, expected):
    assert next_state(state, signals) is expected


def test_happy_path_and_loss():
    state = S.SEARCH
    seen = [state]
    for signals in (Signals(grid_detected=True), Signals(steady=True), Signals(read_done=True),
                    Signals(track_ok=False), Signals(track_ok=False, lost_frames=config.LOST_MAX_FRAMES)):
        state = next_state(state, signals)
        seen.append(state)
    assert seen == [S.SEARCH, S.LOCK, S.READ, S.TRACK, S.LOST, S.SEARCH]


def test_there_are_exactly_five_states():
    assert [s.name for s in State] == ["SEARCH", "LOCK", "READ", "TRACK", "LOST"]
