import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.__main__ import main
from ar_wordsearch.app import KEY_SPACE, save_snapshot
from ar_wordsearch.video import VideoSource
from tests.helpers import example_image_folder
from tests.synth import EXAMPLE_1_IMAGE, EXAMPLE_WORDS_FILE

WORDS = str(EXAMPLE_WORDS_FILE)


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
    images = example_image_folder(tmp_path / "images")
    code = main(["--source", str(images), "--words", WORDS, "--no-display", "--report", str(report)])
    assert code == 0
    data = json.loads(report.read_text())
    n_images = len([p for p in images.iterdir() if p.suffix.lower() in (".png", ".jpg")])
    assert n_images == 4 and data["frames"] == 4
    assert data["median_fps"] > 0
    assert {"capture", "process"} <= set(data["stage_ms"])


def test_max_frames_stops_early(tmp_path):
    report = tmp_path / "report.json"
    images = example_image_folder(tmp_path / "images")
    code = main(["--source", str(images), "--words", WORDS, "--no-display",
                 "--max-frames", "2", "--report", str(report)])
    assert code == 0 and json.loads(report.read_text())["frames"] == 2


def test_missing_source_returns_2_with_one_line_message(tmp_path, capsys):
    code = main(["--source", str(tmp_path / "nope.mp4"), "--words", WORDS, "--no-display"])
    captured = capsys.readouterr()
    assert code == 2
    assert captured.err.strip().count("\n") == 0 and "nope.mp4" in captured.err
    assert "Traceback" not in captured.err + captured.out


@pytest.mark.parametrize("target", [".", "no_such_folder/report.json"])
def test_unusable_report_path_is_refused_before_the_source_is_opened(tmp_path, capsys, monkeypatch, target):
    """The report is written at exit: a bad path must not cost the whole run."""
    monkeypatch.setattr("ar_wordsearch.app.VideoSource", lambda *a, **k: pytest.fail("the source was opened"))
    code = main(["--source", "0", "--words", WORDS, "--no-display", "--report", str(tmp_path / target)])
    err = capsys.readouterr().err
    assert code == 2
    assert err.strip().count("\n") == 0 and "--report" in err


def test_save_snapshot_writes_raw_frame(tmp_path):
    frame = np.random.default_rng(0).integers(0, 255, (48, 64, 3), dtype=np.uint8)
    path = save_snapshot(frame, tmp_path / "snaps")
    assert path.parent == tmp_path / "snaps" and path.name.startswith("snap_") and path.suffix == ".png"
    assert np.array_equal(cv2.imread(str(path)), frame)
    assert save_snapshot(frame, tmp_path / "snaps") != path      # never overwrites


def test_save_snapshot_puts_the_solved_view_in_its_own_folder_under_the_same_name(tmp_path):
    raw, solved = np.zeros((48, 64, 3), np.uint8), np.full((48, 64, 3), 90, np.uint8)
    path = save_snapshot(raw, tmp_path, solved)
    assert np.array_equal(cv2.imread(str(path)), raw)
    assert np.array_equal(cv2.imread(str(tmp_path / "solved" / path.name)), solved)
    assert list(tmp_path.glob("*.png")) == [path]                # the experiments read this folder: raw frames only


def test_key_s_saves_the_raw_frame_and_the_picture_on_screen(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    images = example_image_folder(tmp_path / "images")
    keys, displayed = iter([ord("s"), ord("q")]), []
    monkeypatch.setattr(cv2, "imshow", lambda window, frame: displayed.append(frame.copy()))
    monkeypatch.setattr(cv2, "waitKey", lambda delay: next(keys))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda window, prop: 1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    assert main(["--source", str(images), "--words", WORDS]) == 0
    raw_path, = (tmp_path / "data" / "snapshots").glob("*.png")
    raw = cv2.imread(str(raw_path))
    solved = cv2.imread(str(raw_path.parent / "solved" / raw_path.name))
    with VideoSource(str(images)) as source:
        assert np.array_equal(raw, source.read()[1])
    assert np.array_equal(solved, displayed[0]) and not np.array_equal(solved, raw)
    assert "solved view" in capsys.readouterr().out


# ---- camera exposure and gain ------------------------------------------------------------------

def _fake_source(seen, rejected=()):
    class Source:
        kind, is_live = "camera", True

        def __init__(self, source, **settings):
            seen.append(settings)
            self.rejected = [name for name in rejected if name in settings]
            self.size = (1280, 720)                          # what this camera gives, whatever is asked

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


def test_camera_size_option_reaches_the_camera_and_a_smaller_size_is_reported(monkeypatch, capsys):
    import ar_wordsearch.app as app
    seen = []
    monkeypatch.setattr(app, "VideoSource", _fake_source(seen))
    args = ["--words", WORDS, "--no-display", "--max-frames", "1"]
    assert main(args + ["--camera-size", "1920x1080"]) == 0
    assert seen == [{"size": (1920, 1080)}]
    assert "the camera gives 1280x720, not 1920x1080" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(args + ["--camera-size", "big"])


# ---- switching word lists, language and search mode while running ------------------------------

def run_with_keys(monkeypatch, argv, keys, frame=None, on_key=None, source=None):
    """Run the app with a window whose keys are `keys` (one per shown frame); the last key must
    end the run. Returns the report and the frames shown."""
    import ar_wordsearch.app as app
    frame = np.full((480, 640, 3), 200, np.uint8) if frame is None else frame

    class Camera:
        kind, is_live = "camera", True

        def __init__(self, source, **settings):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def read(self):
            return True, frame.copy()

    remaining, shown = iter(keys), []

    def wait_key(delay):
        if on_key is not None:
            on_key(len(shown))
        return next(remaining)

    if source is None:
        monkeypatch.setattr(app, "VideoSource", Camera)
    monkeypatch.setattr(cv2, "imshow", lambda window, image: shown.append(image.copy()))
    monkeypatch.setattr(cv2, "waitKey", wait_key)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda window, prop: 1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    report = Path(argv[argv.index("--report") + 1])
    assert main(argv) == 0
    return json.loads(report.read_text(encoding="utf-8")), shown


def write_list(path: Path, words) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(words), encoding="utf-8")
    return path


def two_lists(tmp_path):
    first = write_list(tmp_path / "lists" / "a_first.txt", ["CAT", "DOG"])
    second = write_list(tmp_path / "lists" / "b_second.txt", ["SUN", "MOON", "STAR"])
    return first, second


def test_bracket_keys_step_through_the_lists_of_a_folder(monkeypatch, tmp_path):
    first, second = two_lists(tmp_path)
    argv = ["--words", str(tmp_path / "lists"), "--report", str(tmp_path / "r.json")]
    report, _ = run_with_keys(monkeypatch, argv, [ord("]"), -1, ord("q")])
    assert report["words_file"] == str(second) and set(report["words"]) == {"SUN", "MOON", "STAR"}
    report, _ = run_with_keys(monkeypatch, argv, [ord("]"), ord("["), ord("q")])
    assert report["words_file"] == str(first) and set(report["words"]) == {"CAT", "DOG"}
    report, _ = run_with_keys(monkeypatch, argv, [ord("["), ord("q")])      # wraps around
    assert report["words_file"] == str(second)


def test_switching_shows_a_notice_and_the_list_in_the_status_bar(monkeypatch, tmp_path):
    two_lists(tmp_path)
    argv = ["--words", str(tmp_path / "lists"), "--report", str(tmp_path / "r.json")]
    _, shown = run_with_keys(monkeypatch, argv, [-1, ord("]"), -1, ord("q")])
    top = slice(0, 100)
    assert np.array_equal(shown[0][top], shown[1][top])                  # nothing up there before
    assert not np.array_equal(shown[1][top], shown[2][top])              # the notice after the key
    assert not np.array_equal(shown[1][-60:], shown[2][-60:])            # other chips and label


def test_words_given_twice_and_a_bad_list_is_skipped_with_a_warning(monkeypatch, tmp_path, capsys):
    first, second = two_lists(tmp_path)
    bad = write_list(tmp_path / "bad.txt", [" "])
    argv = ["--words", str(first), "--words", str(bad), "--words", str(second),
            "--report", str(tmp_path / "r.json")]
    report, _ = run_with_keys(monkeypatch, argv, [ord("]"), ord("q")])
    assert report["words_file"] == str(second)
    assert "contains no words" in capsys.readouterr().err


def test_folder_without_lists_exits_2(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    code = main(["--words", str(tmp_path / "empty"), "--no-display"])
    err = capsys.readouterr().err
    assert code == 2 and "no words files" in err and err.strip().count("\n") == 0


def test_o_key_opens_any_words_file(monkeypatch, tmp_path):
    import ar_wordsearch.app as app
    first, _ = two_lists(tmp_path)
    other = write_list(tmp_path / "elsewhere" / "words.txt", ["APPLE"])
    asked = []

    def dialog(start):
        asked.append(start)
        return str(other)

    monkeypatch.setattr(app, "ask_words_file", dialog)
    argv = ["--words", str(first), "--report", str(tmp_path / "r.json")]
    report, _ = run_with_keys(monkeypatch, argv, [ord("o"), ord("q")])
    assert asked == [first.parent] and report["words_file"] == str(other) and list(report["words"]) == ["APPLE"]


def test_o_key_cancelled_keeps_the_list(monkeypatch, tmp_path):
    import ar_wordsearch.app as app
    first, _ = two_lists(tmp_path)
    monkeypatch.setattr(app, "ask_words_file", lambda start: None)
    argv = ["--words", str(first), "--report", str(tmp_path / "r.json")]
    report, _ = run_with_keys(monkeypatch, argv, [ord("o"), ord("q")])
    assert report["words_file"] == str(first)


def test_language_follows_the_list_unless_forced_and_l_switches_it(monkeypatch, tmp_path):
    latin = write_list(tmp_path / "lists" / "a.txt", ["CAT"])
    arabic = write_list(tmp_path / "lists" / "b.txt", ["كتاب", "قلم"])
    report_path = str(tmp_path / "r.json")
    report, _ = run_with_keys(monkeypatch, ["--words", str(arabic), "--report", report_path], [ord("q")])
    assert report["lang"] == "ar"
    report, _ = run_with_keys(monkeypatch, ["--words", str(arabic), "--lang", "en", "--report", report_path],
                              [ord("q")])
    assert report["lang"] == "en"
    report, _ = run_with_keys(monkeypatch, ["--words", str(latin), "--report", report_path], [ord("l"), ord("q")])
    assert report["lang"] == "ar"
    report, _ = run_with_keys(monkeypatch, ["--words", str(tmp_path / "lists"), "--report", report_path],
                              [ord("l"), ord("]"), ord("q")])                 # a new list decides again
    assert report["lang"] == "ar" and report["words_file"] == str(arabic)
    report, _ = run_with_keys(monkeypatch, ["--words", str(tmp_path / "lists"), "--report", report_path],
                              [ord("]"), ord("]"), ord("q")])
    assert report["lang"] == "en"


def test_f_key_switches_free_path_mode(monkeypatch, tmp_path):
    first, _ = two_lists(tmp_path)
    argv = ["--words", str(first), "--report", str(tmp_path / "r.json")]
    report, _ = run_with_keys(monkeypatch, argv, [ord("f"), ord("q")])
    assert report["free_path"] is True
    report, _ = run_with_keys(monkeypatch, argv + ["--free-path"], [ord("f"), ord("q")])
    assert report["free_path"] is False


def test_edited_list_is_read_again_while_running(monkeypatch, tmp_path):
    import ar_wordsearch.app as app
    first, _ = two_lists(tmp_path)
    monkeypatch.setattr(app, "RELOAD_INTERVAL", 0.0)

    def edit(n_shown):
        if n_shown == 1:
            write_list(first, ["CAT", "DOG", "EMU"])
            stamp = first.stat().st_mtime + 5
            os.utime(first, (stamp, stamp))

    argv = ["--words", str(first), "--report", str(tmp_path / "r.json")]
    report, _ = run_with_keys(monkeypatch, argv, [-1, -1, ord("q")], on_key=edit)
    assert list(report["words"]) == ["CAT", "DOG", "EMU"]


def test_switching_on_an_image_folder_solves_the_shown_image_again(monkeypatch, tmp_path):
    lists = tmp_path / "lists"
    write_list(lists / "a.txt", ["ROBOT"])
    write_list(lists / "b.txt", ["CAMERA", "ZEBRA"])
    images = tmp_path / "images"                           # one image: nothing else would be solved
    images.mkdir()
    (images / "sheet.png").write_bytes(EXAMPLE_1_IMAGE.read_bytes())
    argv = ["--source", str(images), "--words", str(lists), "--report", str(tmp_path / "r.json")]
    report, shown = run_with_keys(monkeypatch, argv, [ord("]"), ord("q")], source=images)
    assert report["words"] == {"CAMERA": "found", "ZEBRA": "missing"} and len(shown) == 2


def test_switching_while_paused_solves_the_paused_frame_and_the_video_goes_on(monkeypatch, tmp_path):
    lists = tmp_path / "lists"
    write_list(lists / "a.txt", ["ZEBRA"])
    write_list(lists / "b.txt", ["CAMERA", "PIXEL"])
    frame = cv2.imread(str(EXAMPLE_1_IMAGE))
    argv = ["--words", str(lists), "--report", str(tmp_path / "r.json")]
    keys = [KEY_SPACE, ord("]"), -1, KEY_SPACE, -1, ord("q")]
    report, shown = run_with_keys(monkeypatch, argv, keys, frame=frame)
    h = frame.shape[0]
    middle = slice(h // 4, 3 * h // 4)
    assert not np.array_equal(shown[1][middle], shown[2][middle])     # highlights on the paused frame
    assert report["frames"] == 3 and set(report["words"]) == {"CAMERA", "PIXEL"}


def test_switching_to_a_list_with_arabic_path_on_a_latin_console_does_not_crash(monkeypatch, tmp_path):
    import io
    import sys
    lists = tmp_path / "lists"
    write_list(lists / "a.txt", ["CAT"])
    write_list(lists / "طعام" / "words.txt", ["خبز"])
    bad = write_list(lists / "قائمة.txt", [" "])
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")              # a Windows console
    err = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    argv = ["--words", str(lists), "--report", str(tmp_path / "r.json")]
    report, _ = run_with_keys(monkeypatch, argv, [ord("]"), ord("q")])
    assert report["words_file"] == str(lists / "طعام" / "words.txt") and report["lang"] == "ar"
    assert bad.exists()                                                  # skipped with a warning on the way
