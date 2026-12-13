"""Follow the sheet between detections: Lucas-Kanade optical flow + RANSAC homography."""

from dataclasses import dataclass

import cv2
import numpy as np

from . import config
from . import preprocess as pp

_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
# Two optical-flow settings. A deep pyramid follows fast motion: its coarse levels see the
# whole sheet, so a regular grid cannot be mistaken for itself one cell further. Those coarse
# levels fail when a hand covers part of the sheet; then a shallow pyramid, which looks only
# near each point, is tried. The shallow setting must not go first: on a 9 px jump of a grid
# with a 13 px pitch it locks onto the neighbouring cell and reports a confident wrong pose.
_LK_NEAR = dict(winSize=(21, 21), maxLevel=1, criteria=_CRITERIA)
_LK_FAR = dict(winSize=(21, 21), maxLevel=3, criteria=_CRITERIA)


@dataclass
class TrackResult:
    ok: bool
    corners: np.ndarray     # (4,2) full-frame px (last known corners when not ok)
    inliers: int = 0
    inlier_ratio: float = 0.0
    reproj_err: float = float("inf")


def _grow(quad: np.ndarray, factor: float) -> np.ndarray:
    center = quad.mean(axis=0)
    return center + (quad - center) * factor


class PoseTracker:
    """Keeps feature points of a key frame and their current positions.

    Every frame the points are moved by optical flow, and a homography key frame -> current
    frame is fitted with RANSAC. Points on a hand or a pen do not move with the sheet, become
    outliers and are dropped, so partial occlusion does not disturb the pose."""

    def __init__(self):
        self._key_pts = None        # (N,2) positions in the key frame (detection scale)
        self._cur_pts = None        # (N,2) positions in the previous frame
        self._prev = None           # previous gray frame (detection scale)
        self._key_corners = None
        self._corners = np.zeros((4, 2), np.float32)
        self._scale = 1.0

    @property
    def corners(self) -> np.ndarray:
        """Last good grid corners in full-frame px."""
        return self._corners

    @property
    def points(self) -> np.ndarray:
        """Current positions of the followed points in full-frame px (for the debug view)."""
        if self._cur_pts is None:
            return np.zeros((0, 2), np.float32)
        return self._cur_pts * self._scale

    def start(self, gray: np.ndarray, corners: np.ndarray) -> None:
        """Make this frame the key frame. `corners` are the grid corners in full-frame px."""
        small, self._scale = pp.downscale(gray, config.DETECT_WIDTH)
        self._key_corners = np.asarray(corners, np.float32) / self._scale
        self._corners = np.asarray(corners, np.float32).copy()
        pts = self._features(small, self._key_corners, config.TRACK_MAX_POINTS, None)
        self._key_pts, self._cur_pts, self._prev = pts, pts.copy(), small

    @staticmethod
    def _features(small: np.ndarray, quad: np.ndarray, count: int, existing) -> np.ndarray:
        """Corner features on the sheet: inside the grid quad enlarged by 15 %."""
        mask = np.zeros(small.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.round(_grow(quad, 1.15)).astype(np.int32), 255)
        if existing is not None:
            for x, y in existing:
                cv2.circle(mask, (int(x), int(y)), 7, 0, -1)
        pts = cv2.goodFeaturesToTrack(small, count, 0.01, 7, mask=mask)
        return np.zeros((0, 2), np.float32) if pts is None else pts.reshape(-1, 2).astype(np.float32)

    def update(self, gray: np.ndarray) -> TrackResult:
        """Pose in the new frame. On failure the tracker keeps its last good state, so the next
        frame can still recover."""
        failed = TrackResult(False, self._corners)
        if self._key_pts is None or len(self._key_pts) < 4:
            return failed
        small, _ = pp.downscale(gray, config.DETECT_WIDTH)
        best = None
        for settings in (_LK_FAR, _LK_NEAR):
            fit = self._flow_and_fit(small, settings)
            if fit is not None and (best is None or fit[3].sum() > best[3].sum()):
                best = fit
            if best is not None and best[3].sum() >= config.TRACK_MIN_INLIER_RATIO * len(self._key_pts) \
                    and best[3].sum() >= config.TRACK_MIN_INLIERS:
                break                                   # good enough, skip the second setting
        if best is None:
            return failed
        key, cur, H, inl = best
        n_inliers = int(inl.sum())
        ratio = n_inliers / len(self._key_pts)
        projected = cv2.perspectiveTransform(key[inl].reshape(-1, 1, 2), H).reshape(-1, 2)
        reproj = float(np.median(np.linalg.norm(projected - cur[inl], axis=1))) if n_inliers else float("inf")
        quad = cv2.perspectiveTransform(self._key_corners.reshape(-1, 1, 2), H).reshape(4, 2)
        corners = (quad * self._scale).astype(np.float32)
        h, w = gray.shape[:2]
        inside = (corners[:, 0] >= 0).all() and (corners[:, 0] < w).all() and \
                 (corners[:, 1] >= 0).all() and (corners[:, 1] < h).all()
        ok = (n_inliers >= config.TRACK_MIN_INLIERS and ratio >= config.TRACK_MIN_INLIER_RATIO
              and reproj <= config.TRACK_MAX_REPROJ and inside and cv2.isContourConvex(quad))
        if not ok:
            return TrackResult(False, self._corners, n_inliers, ratio, reproj)
        self._key_pts, self._cur_pts, self._prev, self._corners = key[inl], cur[inl], small, corners
        if n_inliers < config.TRACK_MIN_POINTS:
            self._replenish(small, quad, H)
        return TrackResult(True, corners, n_inliers, ratio, reproj)

    def _flow_and_fit(self, small: np.ndarray, settings: dict):
        """Move the points into the new frame and fit the homography key frame -> new frame.
        Returns (key points, new points, H, inlier flags) for the points that passed the
        forward-backward check, or None."""
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(self._prev, small, self._cur_pts, None, **settings)
        back, st_back, _ = cv2.calcOpticalFlowPyrLK(small, self._prev, nxt, None, **settings)
        good = ((st.ravel() == 1) & (st_back.ravel() == 1)
                & (np.linalg.norm(back - self._cur_pts, axis=1) < 1.0))
        if good.sum() < 4:
            return None
        key, cur = self._key_pts[good], nxt[good]
        H, inlier_mask = cv2.findHomography(key, cur, cv2.RANSAC, 3.0)
        if H is None:
            return None
        return key, cur, H, inlier_mask.ravel() == 1

    def _replenish(self, small: np.ndarray, quad: np.ndarray, H: np.ndarray) -> None:
        """Add new points from the current frame; their key-frame positions come from the inverse pose."""
        new = self._features(small, quad, config.TRACK_MAX_POINTS - len(self._cur_pts), self._cur_pts)
        if len(new) == 0:
            return
        new_key = cv2.perspectiveTransform(new.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
        self._key_pts = np.vstack([self._key_pts, new_key.astype(np.float32)])
        self._cur_pts = np.vstack([self._cur_pts, new])


class CornerSmoother:
    """Exponential smoothing of the four corners over time to remove jitter.

    The smoothing weight adapts: while the measurement stays within `calm_px` of the smoothed
    corners (jitter) the filter is strong; as the distance grows (real motion) it weakens, and
    from `snap_px` on the measurement is taken as is, so the overlay does not lag behind."""

    def __init__(self, alpha: float = 0.3, calm_px: float = 1.5, snap_px: float = 3.5):
        self.alpha, self.calm_px, self.snap_px = alpha, calm_px, snap_px
        self._state = None

    def reset(self) -> None:
        self._state = None

    def update(self, corners: np.ndarray) -> np.ndarray:
        corners = np.asarray(corners, np.float32)
        if self._state is None:
            self._state = corners.copy()
            return self._state.copy()
        distance = float(np.linalg.norm(corners - self._state, axis=1).mean())
        t = np.clip((distance - self.calm_px) / (self.snap_px - self.calm_px), 0.0, 1.0)
        alpha = self.alpha + (1.0 - self.alpha) * t
        self._state = (alpha * corners + (1.0 - alpha) * self._state).astype(np.float32)
        return self._state.copy()
