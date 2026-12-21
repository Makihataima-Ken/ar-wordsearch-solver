import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.__main__ import main
from ar_wordsearch.app import save_snapshot

EXAMPLES = Path(__file__).parent.parent / "data" / "examples"
WORDS = str(EXAMPLES / "words.txt")


@pytest.mark.parametrize("keys,closed_property,expected_frames", [
    ([-1], 0, 1),
    ([-1], -1, 1),
    ([-1], None, 1),
    ([32, -1], 0, 1),
    ([ord("q")], 1, 1),
    ([27], 1, 1),
])
def test_window_quit_releases_camera_and_writes_report(
        monkeypatch, tmp_path, keys, closed_property, expected_frames):
    import ar_wordsearch.app as app

    class Camera:
        kind, is_live = "camera", True

        def __init__(self, source):
            self.released = False

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.released = True

        def read(self):
            return True, np.full((480, 640, 3), 200, np.uint8)

    camera = Camera("0")
    remaining_keys = iter(keys)
    displayed = []
    destroyed = []

    def window_property(window, prop):
        assert window == app.WINDOW and prop == cv2.WND_PROP_VISIBLE
        if len(displayed) < len(keys):
            return 1
        if closed_property is None:
            raise cv2.error("Window no longer exists")
        return closed_property

    monkeypatch.setattr(app, "VideoSource", lambda source: camera)
    monkeypatch.setattr(cv2, "imshow", lambda window, frame: displayed.append(window))
    monkeypatch.setattr(cv2, "waitKey", lambda delay: next(remaining_keys))
    monkeypatch.setattr(cv2, "getWindowProperty", window_property)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: destroyed.append(True))

    report = tmp_path / "report.json"
    code = main(["--source", "0", "--words", WORDS, "--report", str(report)])
    assert code == 0 and camera.released and destroyed == [True]
    assert displayed == [app.WINDOW] * len(keys)
    assert json.loads(report.read_text())["frames"] == expected_frames


def test_run_on_image_folder_writes_report(tmp_path):
    report = tmp_path / "report.json"
    code = main(["--source", str(EXAMPLES), "--words", WORDS, "--no-display", "--report", str(report)])
    assert code == 0
    data = json.loads(report.read_text())
    n_images = len([p for p in EXAMPLES.iterdir() if p.suffix.lower() in (".png", ".jpg")])
    assert n_images == 4 and data["frames"] == 4
    assert data["median_fps"] > 0
    assert {"capture", "process"} <= set(data["stage_ms"])


def test_max_frames_stops_early(tmp_path):
    report = tmp_path / "report.json"
    code = main(["--source", str(EXAMPLES), "--words", WORDS, "--no-display",
                 "--max-frames", "2", "--report", str(report)])
    assert code == 0 and json.loads(report.read_text())["frames"] == 2


def test_missing_source_returns_2_with_one_line_message(tmp_path, capsys):
    code = main(["--source", str(tmp_path / "nope.mp4"), "--words", WORDS, "--no-display"])
    captured = capsys.readouterr()
    assert code == 2
    assert captured.err.strip().count("\n") == 0 and "nope.mp4" in captured.err
    assert "Traceback" not in captured.err + captured.out


def test_save_snapshot_writes_raw_frame(tmp_path):
    frame = np.random.default_rng(0).integers(0, 255, (48, 64, 3), dtype=np.uint8)
    path = save_snapshot(frame, tmp_path / "snaps")
    assert path.parent == tmp_path / "snaps" and path.name.startswith("snap_") and path.suffix == ".png"
    assert np.array_equal(cv2.imread(str(path)), frame)
    assert save_snapshot(frame, tmp_path / "snaps") != path      # never overwrites


# ---- camera exposure and gain ------------------------------------------------------------------

def _fake_source(seen, rejected=()):
    class Source:
        kind, is_live = "camera", True

        def __init__(self, source, **settings):
            seen.append(settings)
            self.rejected = [name for name in rejected if name in settings]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def read(self):
            return True, np.full((240, 320, 3), 200, np.uint8)
    return Source


def test_exposure_and_gain_options_reach_the_camera(monkeypatch, capsys):
    import ar_wordsearch.app as app
    seen = []
    monkeypatch.setattr(app, "VideoSource", _fake_source(seen, rejected=["gain"]))
    args = ["--words", WORDS, "--no-display", "--max-frames", "1"]
    assert main(args + ["--exposure", "-6", "--gain", "40"]) == 0
    assert seen == [{"exposure": -6.0, "gain": 40.0}]
    assert "did not accept --gain 40" in capsys.readouterr().err
    assert main(args) == 0
    assert seen[1] == {}                                   # nothing asked: the camera stays automatic
