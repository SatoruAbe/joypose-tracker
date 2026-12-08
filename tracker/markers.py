"""Optical marker poses. Object -> OpenCV camera, metres, radians, xyzw.

Marker origin: black-square centre; X right, Y up, Z out of printed face.
All poses are independent marker origins, not Joy-Con grip/rig origins.
"""
from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


DEFAULT_IDS = tuple(range(11, 16)) + tuple(range(21, 26))


def square_points(side_m):
    if not np.isfinite(side_m) or side_m <= 0:
        raise ValueError('Black square side must be positive and finite')
    h = side_m / 2
    # IPPE_SQUARE order: canonical top-left, top-right, bottom-right, bottom-left.
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)


@dataclass
class Calibration:
    K: np.ndarray
    dist: np.ndarray
    image_size: tuple
    assumed_size: bool = False

    @classmethod
    def load(cls, path, size=None):
        with np.load(Path(path), allow_pickle=False) as data:
            K = np.asarray(data['K'], dtype=np.float64)
            dist = np.asarray(data['dist'], dtype=np.float64).reshape(-1)
            stored_size = tuple(data['image_size'].reshape(-1)) if 'image_size' in data else None
        if stored_size is not None and size is not None and tuple(size) != stored_size:
            raise ValueError('Explicit calibration size conflicts with NPZ image_size')
        # The existing repository calibration has no size metadata. Never hide this assumption.
        assumed = stored_size is None and size is None
        resolution = stored_size or size or (1280, 720)
        if len(resolution) != 2 or any(not np.isfinite(v) or v <= 0 or int(v) != v for v in resolution):
            raise ValueError('Calibration image_size must be two positive integers (width, height)')
        if (K.shape != (3, 3) or not np.all(np.isfinite(K)) or K[0, 0] <= 0 or K[1, 1] <= 0
                or not np.allclose(K[2], [0, 0, 1]) or abs(K[0, 1]) > 1e-9):
            raise ValueError('Invalid camera intrinsic matrix K')
        if len(dist) not in (4, 5, 8, 12, 14) or not np.all(np.isfinite(dist)):
            raise ValueError('Invalid OpenCV distortion coefficients')
        return cls(K, dist, tuple(map(int, resolution)), assumed)

    def for_frame(self, size, allow_resize=False):
        size = tuple(size)
        if size == self.image_size:
            return self.K.copy(), self.dist.copy()
        if not allow_resize:
            raise ValueError(f'Frame size {size} differs from calibration {self.image_size}. '
                             'Use matching capture settings; see --allow-calibration-resize.')
        sx, sy = np.asarray(size) / np.asarray(self.image_size)
        if abs(sx - sy) > 1e-6:
            raise ValueError('Calibration resize requires the same aspect ratio; crops need new calibration')
        K = self.K.copy()
        K[:2] *= sx
        return K, self.dist.copy()


@dataclass
class Candidate:
    rvec: np.ndarray
    tvec: np.ndarray
    error_px: float

    @property
    def quaternion(self):
        return Rotation.from_rotvec(self.rvec).as_quat()


@dataclass
class MarkerObservation:
    marker_id: int
    corners: np.ndarray
    state: str
    min_side_px: float
    pose: Candidate | None = None
    alternate: Candidate | None = None
    branch_gap_px: float | None = None
    branch_angle_deg: float | None = None

    @property
    def valid(self):
        return self.state == 'TRACKED'


def pose_candidates(corners, side_m, K, dist):
    points = square_points(side_m)
    corners = np.asarray(corners, np.float64).reshape(4, 2)
    if not np.all(np.isfinite(corners)):
        return []
    solved, rotations, translations, _ = cv2.solvePnPGeneric(
        points, corners, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    candidates = []

    def add(r, t):
        r, t = r.reshape(3), t.reshape(3)
        if not np.all(np.isfinite(np.r_[r, t])):
            return
        R = cv2.Rodrigues(r)[0]
        # A decoded, non-mirrored printed face must point towards the camera.
        if np.any((points @ R.T + t)[:, 2] <= 0) or np.dot(R[:, 2], t) >= 0:
            return
        projected = cv2.projectPoints(points, r, t, K, dist)[0].reshape(4, 2)
        error = float(np.sqrt(np.mean(np.sum((projected - corners) ** 2, axis=1))))
        candidates.append(Candidate(r.copy(), t.copy(), error))

    if solved:
        for r, t in zip(rotations, translations):
            add(r, t)
    if not candidates:
        # IPPE may be numerically singular at exactly front-on Rx(pi).
        solved, r, t = cv2.solvePnP(points, corners, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if solved:
            add(r, t)
    return sorted(candidates, key=lambda candidate: candidate.error_px)


class MarkerTracker:
    def __init__(self, K, dist, side_m=0.025, allowed_ids=DEFAULT_IDS,
                 min_side_px=20.0, max_error_px=2.0, ambiguity_px=0.25,
                 ambiguity_deg=10.0, history_s=0.25):
        square_points(side_m)
        values = (min_side_px, max_error_px, ambiguity_px, ambiguity_deg, history_s)
        if not all(np.isfinite(v) and v > 0 for v in values):
            raise ValueError('Quality thresholds must be positive and finite')
        self.K, self.dist, self.side_m = K, dist, side_m
        self.allowed_ids = set(map(int, allowed_ids))
        if not self.allowed_ids or not self.allowed_ids <= set(range(50)):
            raise ValueError('DICT_4X4_50 IDs must be between 0 and 49')
        self.min_side_px, self.max_error_px = min_side_px, max_error_px
        self.ambiguity_px, self.ambiguity_deg, self.history_s = ambiguity_px, ambiguity_deg, history_s
        self.previous = {}
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 3
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)

    def estimate(self, marker_id, corners, timestamp_s, duplicate=False):
        corners = np.asarray(corners, np.float64).reshape(4, 2)
        side = float(np.min(np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)))
        observation = MarkerObservation(marker_id, corners, 'NO_POSE', side)
        if marker_id not in self.allowed_ids:
            observation.state = 'UNKNOWN_ID'
        elif duplicate:
            observation.state = 'DUPLICATE_ID'
        elif side < self.min_side_px:
            observation.state = 'TOO_SMALL'
        else:
            candidates = pose_candidates(corners, self.side_m, self.K, self.dist)
            if candidates:
                best = candidates[0]
                observation.pose = best
                if best.error_px > self.max_error_px:
                    observation.state = 'HIGH_ERROR'
                else:
                    observation.state = 'TRACKED'
                    if len(candidates) > 1:
                        other = candidates[1]
                        angle = np.degrees((Rotation.from_rotvec(best.rvec).inv()
                                            * Rotation.from_rotvec(other.rvec)).magnitude())
                        gap = other.error_px - best.error_px
                        observation.alternate = other
                        observation.branch_gap_px, observation.branch_angle_deg = gap, float(angle)
                        if gap < self.ambiguity_px and angle > self.ambiguity_deg:
                            observation.state = 'AMBIGUOUS'
                            previous = self.previous.get(marker_id)
                            if previous is not None and 0 <= timestamp_s - previous[0] <= self.history_s:
                                Rprev = Rotation.from_rotvec(previous[1].rvec)
                                # Continuity chooses a display hypothesis, never upgrades confidence.
                                selected = min(candidates, key=lambda c: (Rprev.inv()
                                               * Rotation.from_rotvec(c.rvec)).magnitude())
                                observation.pose = selected
                                observation.alternate = other if selected is best else best
        if observation.state in ('TRACKED', 'AMBIGUOUS'):
            self.previous[marker_id] = (timestamp_s, observation.pose)
        else:
            self.previous.pop(marker_id, None)
        return observation

    def process(self, image, timestamp_s):
        start = time.perf_counter()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        corners, ids, rejected = self.detector.detectMarkers(gray)
        detected_at = time.perf_counter()
        ids = [] if ids is None else ids.reshape(-1).tolist()
        counts = {marker_id: ids.count(marker_id) for marker_id in ids}
        observations = [self.estimate(marker_id, corner, timestamp_s, counts[marker_id] > 1)
                        for marker_id, corner in zip(ids, corners)]
        self.previous = {i: value for i, value in self.previous.items()
                         if i in ids and 0 <= timestamp_s - value[0] <= self.history_s}
        return observations, {'detect_ms': (detected_at - start) * 1000,
                              'pose_ms': (time.perf_counter() - detected_at) * 1000,
                              'rejected_quads': len(rejected)}
