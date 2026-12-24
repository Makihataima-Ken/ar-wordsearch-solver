"""The experiment scripts that measure live snapshots, on a small made-up snapshot folder."""

import io
import json
import sys

import cv2
import pytest

from experiments import common, exp_limits, exp_snapshots
from tests.synth import EXAMPLE_1_ROWS, EXAMPLE_WORDS, more_example, place_in_scene, render_sheet


def snapshot(folder, name, rows, words, **sheet):
    image, corners = render_sheet(rows, **sheet)
    frame, _, _ = place_in_scene(image, corners, rot_deg=5)
    cv2.imwrite(str(folder / f"{name}.png"), frame)
    (folder / f"{name}.json").write_text(json.dumps({"rows": rows, "words": words}), encoding="utf-8")


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """data/snapshots with an English sheet (words listed) and an Arabic one (words file named)."""
    monkeypatch.setattr(common, "RESULTS", tmp_path)
    monkeypatch.setattr(exp_snapshots, "RESULTS", tmp_path)
    monkeypatch.setattr(exp_snapshots, "SNAPSHOTS", tmp_path / "snapshots")
    (tmp_path / "snapshots").mkdir()
    snapshot(tmp_path / "snapshots", "a_en", EXAMPLE_1_ROWS, EXAMPLE_WORDS)
    rows, words_file = more_example("ar_animals")
    snapshot(tmp_path / "snapshots", "b_ar", rows, words_file.relative_to(common.ROOT).as_posix(),
             font="arialbd.ttf", decorations=False, center=True)
    return tmp_path


def test_limits_on_snapshots_accept_a_words_file_and_pick_the_reader(folder):
    exp_limits.snapshots(folder / "snapshots")
    lines = (folder / "limits_snapshots.csv").read_text().splitlines()[1:]
    english, arabic = (line.split(",") for line in lines)
    assert english[1:] == ["1", "1.000", "9", "9"]
    assert float(arabic[2]) > 0.95 and arabic[3:] == ["11", "11"]


def test_snapshot_accuracy_is_saved_on_a_console_without_arabic(folder, monkeypatch):
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)
    monkeypatch.setattr(sys, "argv", ["exp_snapshots"])
    exp_snapshots.main()
    saved = json.loads((folder / "snapshots.json").read_text(encoding="utf-8"))
    assert [image["grid_found"] for image in saved["images"]] == [True, True]
    assert saved["overall_accuracy"] > 0.95
