import cv2
import numpy as np
import pytest

from ar_wordsearch.video import FpsMeter, SourceError, StageTimer, VideoSource


def _img(value, size=(64, 48)):
    return np.full((size[1], size[0], 3), value, np.uint8)


def test_folder_source_yields_sorted_images_then_stops(tmp_path):
    for name, value in (("b.png", 20), ("a.jpg", 10), ("c.bmp", 30)):
        cv2.imwrite(str(tmp_path / name), _img(value))
    (tmp_path / "notes.txt").write_text("not an image")
    with VideoSource(str(tmp_path)) as src:
        assert src.kind == "images" and not src.is_live
        values = []
        while True:
            ok, frame = src.read()
            if not ok:
                assert frame is None
                break
            values.append(round(int(frame[0, 0, 0]), -1))
        assert values == [10, 20, 30]
        assert src.read() == (False, None)


def test_video_file_source_yields_all_frames(tmp_path):
    path = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for i in range(5):
        writer.write(_img(40 * i))
    writer.release()
    with VideoSource(path) as src:
        assert src.kind == "video" and not src.is_live
        count = 0
        while src.read()[0]:
            count += 1
    assert count == 5


def test_large_frames_are_downscaled_small_ones_untouched(tmp_path):
    cv2.imwrite(str(tmp_path / "big.png"), _img(100, (2560, 1440)))
    cv2.imwrite(str(tmp_path / "small.png"), _img(100, (320, 240)))
    cv2.imwrite(str(tmp_path / "tall.png"), _img(100, (1000, 2000)))
    with VideoSource(str(tmp_path)) as src:
        shapes = [src.read()[1].shape[:2] for _ in range(3)]
    assert shapes == [(720, 1280), (240, 320), (1280, 640)]


def test_missing_source_raises_source_error(tmp_path):
    with pytest.raises(SourceError):
        VideoSource(str(tmp_path / "missing.mp4"))
    with pytest.raises(SourceError):
        VideoSource(str(tmp_path))          # folder without images


def test_stage_timer_records_named_stages():
    timer = StageTimer()
    for _ in range(3):
        with timer.stage("detect"):
            sum(range(2000))
        with timer.stage("read"):
            sum(range(2000))
    assert set(timer.last_ms) == {"detect", "read"}
    assert all(v > 0 for v in timer.last_ms.values())
    summary = timer.summary()
    assert set(summary) == {"detect", "read"} and all(v > 0 for v in summary.values())


def test_fps_meter_median_and_rolling():
    now = [0.0]
    meter = FpsMeter(window=3, clock=lambda: now[0])
    assert meter.fps == 0.0 and meter.median_fps == 0.0
    for _ in range(10):
        meter.tick()
        now[0] += 0.05
    assert meter.median_fps == pytest.approx(20)
    assert meter.fps == pytest.approx(20)
    for _ in range(4):                      # speed up (last 3 intervals are 10 ms): rolling follows, median does not
        now[0] += 0.05
        meter.tick()
        now[0] -= 0.04
    assert meter.fps > 50
    assert meter.median_fps == pytest.approx(20)


# ---- camera exposure and gain ------------------------------------------------------------------

class FakeCamera:
    """Stands in for cv2.VideoCapture: remembers what was set; `refuses` lists ignored properties."""

    refuses: tuple = ()

    def __init__(self, index):
        self.values = {}

    def isOpened(self):
        return True

    def set(self, prop, value):
        if prop in self.refuses:
            return False
        self.values[prop] = value
        return True

    def get(self, prop):
        return self.values.get(prop, 0.0)

    def read(self):
        w, h = int(self.values[cv2.CAP_PROP_FRAME_WIDTH]), int(self.values[cv2.CAP_PROP_FRAME_HEIGHT])
        return True, np.zeros((h, w, 3), np.uint8)

    def release(self):
        pass


def test_camera_keeps_automatic_exposure_unless_asked(monkeypatch):
    monkeypatch.setattr(cv2, "VideoCapture", FakeCamera)
    with VideoSource(0) as src:
        assert src.kind == "camera" and src.rejected == []
        assert set(src._cap.values) == {cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT}


def test_camera_exposure_and_gain_are_passed_to_the_driver(monkeypatch):
    monkeypatch.setattr(cv2, "VideoCapture", FakeCamera)
    with VideoSource("0", exposure=-6, gain=40) as src:
        assert src._cap.values[cv2.CAP_PROP_EXPOSURE] == -6
        assert src._cap.values[cv2.CAP_PROP_GAIN] == 40
        assert cv2.CAP_PROP_AUTO_EXPOSURE in src._cap.values        # automatic control switched off
        assert src.rejected == []


def test_camera_that_refuses_a_setting_is_reported(monkeypatch):
    class Stubborn(FakeCamera):
        refuses = (cv2.CAP_PROP_EXPOSURE,)
    monkeypatch.setattr(cv2, "VideoCapture", Stubborn)
    with VideoSource(0, exposure=-6, gain=40) as src:
        assert src.rejected == ["exposure"]


def test_camera_size_is_asked_for_and_its_frames_are_kept_whole(monkeypatch):
    """More pixels per cell read better; the frames must not be shrunk back to 1280 px."""
    monkeypatch.setattr(cv2, "VideoCapture", FakeCamera)
    with VideoSource(0, size=(1920, 1080)) as src:
        assert src._cap.values[cv2.CAP_PROP_FRAME_WIDTH] == 1920
        assert src._cap.values[cv2.CAP_PROP_FRAME_HEIGHT] == 1080
        assert src.size == (1920, 1080)
        ok, frame = src.read()
        assert ok and frame.shape == (1080, 1920, 3)


def test_camera_that_keeps_its_own_size_reports_it(monkeypatch):
    class Small(FakeCamera):
        def get(self, prop):
            return {cv2.CAP_PROP_FRAME_WIDTH: 1280.0, cv2.CAP_PROP_FRAME_HEIGHT: 720.0}.get(prop, 0.0)
    monkeypatch.setattr(cv2, "VideoCapture", Small)
    with VideoSource(0, size=(1920, 1080)) as src:
        assert src.size == (1280, 720)
