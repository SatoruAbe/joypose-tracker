"""Silhouette based static pose fit. Camera frame: X right, Y down, Z forward; metres."""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import least_squares


@dataclass
class PoseResult:
    rvec: np.ndarray
    tvec: np.ndarray
    score_px: float
    confidence: float
    projected: np.ndarray


def silhouette(vertices, faces, rvec, tvec, K, dist, shape):
    projected, _ = cv2.projectPoints(vertices.astype(np.float64), rvec, tvec, K, dist)
    points = projected.reshape(-1, 2)
    depth = (cv2.Rodrigues(rvec)[0] @ vertices.T).T[:, 2] + tvec[2]
    canvas = np.zeros(shape[:2], np.uint8)
    order = np.argsort(depth[faces].mean(axis=1))[::-1]
    for face in faces[order]:
        if np.all(depth[face] > 0):
            cv2.fillConvexPoly(canvas, np.round(points[face]).astype(np.int32), 255)
    edge = cv2.morphologyEx(canvas, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return canvas, edge, points


def estimate_pose(mask, vertices, faces, K, dist, initial=None, max_nfev=35):
    """Fit a model silhouette to a binary foreground; initial pose should come from detection/IMU."""
    ys, xs = np.where(mask > 0)
    if len(xs) < 50:
        return None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    observed = np.zeros_like(mask)
    cv2.drawContours(observed, contours, -1, 255, 1)
    distance = cv2.distanceTransform(255-observed, cv2.DIST_L2, 3)
    observed_area = np.count_nonzero(mask)
    if initial is None:
        cx, cy = np.mean(xs), np.mean(ys)
        physical = max(np.ptp(vertices, axis=0)[:2])
        apparent = max(np.ptp(xs), np.ptp(ys), 1)
        z = float(np.clip(K[1, 1] * physical / apparent, 0.1, 5.0))
        initial = np.array([0, 0, 0, (cx-K[0, 2])*z/K[0, 0], (cy-K[1, 2])*z/K[1, 1], z])
    initial = np.asarray(initial, float).reshape(6)
    sample_count = 160
    oy, ox = np.where(observed > 0)
    observed_ids = np.linspace(0, len(ox)-1, sample_count).astype(int)

    def residual(p):
        rendered, edge, _ = silhouette(vertices, faces, p[:3], p[3:], K, dist, mask.shape)
        py, px = np.where(edge > 0)
        if len(px) < 10:
            return np.full(sample_count*2+1, 100.0)
        ids = np.linspace(0, len(px)-1, sample_count).astype(int)
        forward = distance[py[ids], px[ids]].astype(float)
        reverse_distance = cv2.distanceTransform(255-edge, cv2.DIST_L2, 3)
        reverse = reverse_distance[oy[observed_ids], ox[observed_ids]].astype(float)
        area = np.count_nonzero(rendered)
        return np.r_[np.minimum(forward, 20), np.minimum(reverse, 20),
                     10 * np.log(max(area, 1)/observed_area)]

    bounds = ([-np.pi]*3 + [-5, -5, 0.05], [np.pi]*3 + [5, 5, 10])
    seeds = [initial]
    if np.linalg.norm(initial[:3]) < 0.01:
        seeds += [initial + np.array([0, 0, a, 0, 0, 0]) for a in (np.pi/2, np.pi, -np.pi/2)]
    fits = [least_squares(residual, np.clip(seed, np.array(bounds[0])+1e-6, np.array(bounds[1])-1e-6),
                          bounds=bounds, loss='soft_l1', max_nfev=max_nfev, diff_step=1e-3) for seed in seeds]
    best = min(fits, key=lambda fit: np.mean(np.abs(residual(fit.x))))
    _, edge, points = silhouette(vertices, faces, best.x[:3], best.x[3:], K, dist, mask.shape)
    py, px = np.where(edge)
    score = float(np.mean(distance[py, px])) if len(px) else float('inf')
    # Heuristic only: monocular silhouette symmetry and occlusion can hide pose ambiguity.
    confidence = float(np.clip(np.exp(-score/8), 0, 1))
    return PoseResult(best.x[:3], best.x[3:], score, confidence, points)
