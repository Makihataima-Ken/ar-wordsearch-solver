import json
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.__main__ import main
from ar_wordsearch.app import save_snapshot

EXAMPLES = Path(__file__).parent.parent / "data" / "examples"
WORDS = str(EXAMPLES / "words.txt")


def test_run_on_image_folder_writes_report(tmp_path):
    report = tmp_path / "report.json"
    code = main(["--source", str(EXAMPLES), "--words", WORDS, "--no-display", "--report", str(report)])
    assert code == 0
    data = json.loads(report.read_text())
    n_images = len([p for p in EXAMPLES.iterdir() if p.suffix.lower() in (".png", ".jpg")])
    assert n_images == 4 and data["frames"] == 4
    assert data["median_fps"] > 0
    assert {"capture", "process", "draw"} <= set(data["stage_ms"])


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
