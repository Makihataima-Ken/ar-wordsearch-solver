import cv2
import numpy as np

from ar_wordsearch.tracker import CornerSmoother, PoseTracker, TrackResult
from tests.synth import EXAMPLE_1_ROWS, EXAMPLE_2_ROWS, place_in_scene, render_sheet


def gray_scene(sheet, corners, **kw):
    frame, truth, _ = place_in_scene(sheet, corners, **kw)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), truth.astype(np.float32)


def err(a, b):
    return float(np.linalg.norm(a - b, axis=1).max())


def test_tracks_rotation_tilt_and_translation():
    sheet, corners = render_sheet(EXAMPLE_1_ROWS)
    gray, truth = gray_scene(sheet, corners, scale=0.8)
    tracker = PoseTracker()
    tracker.start(gray, truth)
    worst = 0.0
    for i in range(1, 41):
        gray, truth = gray_scene(sheet, corners, scale=0.8, rot_deg=0.5 * i, tilt_deg=0.375 * i,
                                 offset=(1.5 * i, -0.5 * i))
        result = tracker.update(gray)
        assert isinstance(result, TrackResult) and result.ok, i
        assert result.corners.shape == (4, 2)
        assert result.inliers >= 40 and result.inlier_ratio >= 0.5 and result.reproj_err <= 2.0
        worst = max(worst, err(result.corners, truth))
    assert worst < 3.0


def test_static_scene_does_not_drift():
    sheet, corners = render_sheet(EXAMPLE_1_ROWS)
    tracker = PoseTracker()
    gray, truth = gray_scene(sheet, corners, rot_deg=10, tilt_deg=20, scale=0.8)
    tracker.start(gray, truth)
    for i in range(30):
        noisy = np.clip(gray + np.random.default_rng(i).normal(0, 3, gray.shape), 0, 255).astype(np.uint8)
        result = tracker.update(noisy)
    assert result.ok and err(result.corners, truth) < 1.0


def test_jump_to_another_scene_fails():
    sheet, corners = render_sheet(EXAMPLE_1_ROWS)
    gray, truth = gray_scene(sheet, corners, scale=0.8)
    tracker = PoseTracker()
    tracker.start(gray, truth)
    other, other_corners = render_sheet(EXAMPLE_2_ROWS, font="timesbd.ttf")
    gray2, _ = gray_scene(other, other_corners, scale=0.6, rot_deg=140, offset=(250, 60), seed=5)
    assert not tracker.update(gray2).ok


def test_survives_occlusion_of_a_quarter_of_the_grid():
    sheet, corners = render_sheet(EXAMPLE_1_ROWS)
    gray, truth = gray_scene(sheet, corners, scale=0.8)
    tracker = PoseTracker()
    tracker.start(gray, truth)
    for i in range(1, 31):
        gray, truth = gray_scene(sheet, corners, scale=0.8, rot_deg=0.4 * i, offset=(1.0 * i, 0))
        if 5 <= i < 25:                                         # a dark object over 25 % of the cells
            quad = np.array([truth[0], (truth[0] + truth[1]) / 2, truth.mean(axis=0), (truth[0] + truth[3]) / 2])
            cv2.fillConvexPoly(gray, np.round(quad + [3 * np.sin(i), 2 * np.cos(i)]).astype(np.int32), 60)
        result = tracker.update(gray)
        assert result.ok, i
        assert err(result.corners, truth) < 4.0, i


def test_corner_leaving_the_frame_fails():
    sheet, corners = render_sheet(EXAMPLE_1_ROWS)
    gray, truth = gray_scene(sheet, corners, scale=0.8)
    tracker = PoseTracker()
    tracker.start(gray, truth)
    ok_until = None
    for i in range(1, 60):
        gray, truth = gray_scene(sheet, corners, scale=0.8, offset=(12 * i, 0))
        result = tracker.update(gray)
        if (truth[:, 0] > 1280).any():
            assert not result.ok
            ok_until = i
            break
        assert result.ok, i
    assert ok_until is not None


def test_fast_motion_does_not_slip_by_one_grid_cell():
    """A regular grid looks like itself one cell further; the tracker must not lock onto that."""
    sheet, corners = render_sheet(EXAMPLE_1_ROWS)
    gray, truth = gray_scene(sheet, corners, scale=0.8)
    tracker = PoseTracker()
    tracker.start(gray, truth)
    for i in range(1, 25):
        gray, truth = gray_scene(sheet, corners, scale=0.8, offset=(18 * i, 0))
        result = tracker.update(gray)
        assert result.ok and err(result.corners, truth) < 3.0, i


def test_update_before_start_is_not_ok():
    result = PoseTracker().update(np.zeros((720, 1280), np.uint8))
    assert not result.ok


def test_smoother_removes_jitter_but_follows_jumps():
    rng = np.random.default_rng(0)
    base = np.float32([[100, 100], [500, 110], [490, 400], [90, 380]])
    smoother = CornerSmoother()
    raw, smooth = [], []
    for _ in range(300):
        noisy = base + rng.uniform(-1, 1, base.shape).astype(np.float32)
        raw.append(noisy)
        smooth.append(smoother.update(noisy))
    assert np.std(smooth[50:], axis=0).mean() < 0.5 * np.std(raw[50:], axis=0).mean()
    assert np.abs(np.mean(smooth[50:], axis=0) - base).max() < 0.3
    moved = base + 50
    assert np.abs(smoother.update(moved) - moved).max() < 1e-3
    smoother.reset()
    assert np.array_equal(smoother.update(base), base)


def test_smoother_has_small_lag_on_steady_motion():
    base = np.float32([[100, 100], [500, 110], [490, 400], [90, 380]])
    smoother = CornerSmoother()
    for i in range(40):
        out = smoother.update(base + 2.0 * i)                   # 2 px per frame
    assert np.abs(out - (base + 2.0 * 39)).max() < 2.5
