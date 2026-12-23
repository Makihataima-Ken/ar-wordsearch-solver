import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.__main__ import main
from tests.helpers import example_image_folder
from tests.synth import (EXAMPLE_1_IMAGE, EXAMPLE_1_ROWS, EXAMPLE_WORDS, EXAMPLE_WORDS_FILE, place_in_scene,
                         render_sheet)

WORDS = str(EXAMPLE_WORDS_FILE)
EXPECTED = {w: ("missing" if w == "ROBOT" else "found") for w in EXAMPLE_WORDS}


def write_video(path: Path, frames) -> str:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()
    return str(path)


def scene_frames(n=70, flip=False):
    sheet, corners = render_sheet(EXAMPLE_1_ROWS)
    for i in range(n):
        move = max(0, i - 30)                                   # still at first, then moving
        frame, _, _ = place_in_scene(sheet, corners, scale=0.8, rot_deg=5 + 0.5 * move, tilt_deg=10,
                                     offset=(1.5 * move, 0))
        yield cv2.flip(frame, 1) if flip else frame


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    return write_video(tmp_path_factory.mktemp("video") / "scene.avi", scene_frames())


@pytest.fixture(scope="module")
def flipped_video(tmp_path_factory):
    return write_video(tmp_path_factory.mktemp("video") / "flipped.avi", scene_frames(flip=True))


def run(tmp_path, *args):
    report = tmp_path / "report.json"
    code = main([*args, "--no-display", "--report", str(report)])
    return code, (json.loads(report.read_text()) if report.exists() else None)


def test_video_runs_to_the_end_and_reports(tmp_path, video):
    code, report = run(tmp_path, "--source", video, "--words", WORDS)
    assert code == 0                                             # a video that ends is a normal exit
    assert report["frames"] == 70
    assert report["median_fps"] >= 15
    assert report["full_detection_ratio"] <= 0.2
    assert report["words"] == EXPECTED
    assert report["final_state"] == "TRACK"
    assert {"capture", "process"} <= set(report["stage_ms"]) and "track" in report["pipeline_stage_ms"]


def test_mirror_flag_undoes_a_mirrored_camera(tmp_path, flipped_video):
    code, mirrored = run(tmp_path, "--source", flipped_video, "--words", WORDS, "--mirror")
    assert code == 0 and mirrored["words"] == EXPECTED
    code, plain = run(tmp_path, "--source", flipped_video, "--words", WORDS)
    assert code == 0 and sum(s == "found" for s in plain["words"].values()) < 8   # mirrored letters do not read


def test_missing_words_file_exits_2_with_one_line(tmp_path, capsys, video):
    code = main(["--source", video, "--words", str(tmp_path / "none.txt"), "--no-display"])
    err = capsys.readouterr().err
    assert code == 2 and err.strip().count("\n") == 0 and "none.txt" in err and "Traceback" not in err


def test_empty_words_file_exits_2_with_one_line(tmp_path, capsys, video):
    empty = tmp_path / "empty.txt"
    empty.write_text("\n   \n")
    code = main(["--source", video, "--words", str(empty), "--no-display"])
    err = capsys.readouterr().err
    assert code == 2 and err.strip().count("\n") == 0 and "empty.txt" in err


def test_image_folder_is_solved_image_by_image(tmp_path):
    images = example_image_folder(tmp_path / "images")
    code, report = run(tmp_path, "--source", str(images), "--words", WORDS)
    assert code == 0 and report["frames"] == 4
    assert report["words"] == EXPECTED


def test_still_images_get_their_overlay(tmp_path):
    from ar_wordsearch.pipeline import Pipeline
    from ar_wordsearch.state_machine import State
    from ar_wordsearch.templates import load_templates
    frame = cv2.imread(str(EXAMPLE_1_IMAGE))
    pipeline = Pipeline(EXAMPLE_WORDS, load_templates())
    out = pipeline.process_still(frame)
    assert pipeline.state is State.TRACK and {r.word: r.status for r in pipeline.results} == EXPECTED
    assert out.shape == frame.shape and not np.array_equal(out[:frame.shape[0] // 2], frame[:frame.shape[0] // 2])
    blank = np.full((480, 640, 3), 200, np.uint8)
    pipeline.process_still(blank)
    assert pipeline.state is State.SEARCH and {r.status for r in pipeline.results} == {"missing"}


# ---- final review findings -------------------------------------------------------------------

@pytest.mark.parametrize("encoding", ["utf-16", "cp1256"])
def test_words_file_in_another_encoding_exits_2_with_one_line(tmp_path, capsys, video, encoding):
    path = tmp_path / "words.txt"
    path.write_bytes("كتاب\nقلم\n".encode(encoding))
    code = main(["--source", video, "--words", str(path), "--no-display"])
    err = capsys.readouterr().err
    assert code == 2 and err.strip().count("\n") == 0 and "UTF-8" in err and "Traceback" not in err


def test_camera_that_stops_delivering_frames_ends_with_a_message_and_a_code(monkeypatch, capsys):
    import ar_wordsearch.app as app

    class DyingCamera:
        kind, is_live = "camera", True

        def __init__(self, source):
            self.left = 3

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            self.left -= 1
            return (True, np.zeros((720, 1280, 3), np.uint8)) if self.left >= 0 else (False, None)

    monkeypatch.setattr(app, "VideoSource", DyingCamera)
    code = main(["--source", "0", "--words", WORDS, "--no-display"])
    err = capsys.readouterr().err
    assert code == 3 and "camera" in err.lower() and "Traceback" not in err and err.strip().count("\n") == 0
