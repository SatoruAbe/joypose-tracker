"""Match a precomputed visible-edge template to camera edges."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .edge_template_bank import project_segments, scoring_segments


def directional_distance_maps(frame, region, bins=8):
    x0, y0, width, height = region
    gray = cv2.cvtColor(frame[y0:y0+height, x0:x0+width], cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 35, 95)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    angle = np.mod(np.arctan2(gy, gx) + np.pi/2, np.pi)
    labels = np.floor(angle*bins/np.pi).astype(np.int32).clip(0, bins-1)
    maps = []
    for index in range(bins):
        same = (edges > 0) & (np.minimum((labels-index)%bins,
                                        (index-labels)%bins) <= 1)
        if same.any():
            maps.append(np.minimum(cv2.distanceTransform((~same).astype(np.uint8),
                                                         cv2.DIST_L2, 3), 12.))
        else:
            maps.append(np.full((height, width), 12., np.float32))
    return np.stack(maps)


def sample_projected_edges(lines, max_segments=1600):
    if len(lines) > max_segments:
        indices = np.linspace(0, len(lines)-1, max_segments).astype(np.int32)
        lines = lines[indices]
    delta = lines[:, 1] - lines[:, 0]
    angle = np.mod(np.arctan2(delta[:, 1], delta[:, 0]), np.pi)
    bins = np.floor(angle*8/np.pi).astype(np.int32).clip(0, 7)
    t = np.array([.25, .5, .75], np.float32)
    points = (lines[:, :1] * (1-t)[None, :, None] +
              lines[:, 1:] * t[None, :, None]).reshape(-1, 2)
    return points, np.repeat(bins, len(t))


def chamfer_score(maps, points, bins, dx, dy, region):
    x0, y0, width, height = region
    pixels = np.rint(points + [dx-x0, dy-y0]).astype(np.int32)
    x, y = pixels[:, 0], pixels[:, 1]
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    if inside.mean() < .65:
        return np.inf
    values = np.full(len(points), 12., np.float32)
    values[inside] = maps[bins[inside], y[inside], x[inside]]
    keep = max(1, int(.7*len(values)))
    return float(np.partition(values, keep-1)[:keep].mean() + .2*values.mean())


def fit_visible_edges(contour, bank, imu_rotation, camera, distortion,
                      frame, region, previous=None):
    """Search nearby view templates and image-plane shifts at three depths."""
    if len(bank.segments) == 0:
        return None
    x, y, w, h = cv2.boundingRect(contour)
    center = np.array([x+w/2, y+h/2], float)
    ray = cv2.undistortPoints(center.reshape(1, 1, 2), camera,
                              distortion).reshape(2)
    if previous is None:
        depth = float(np.clip(camera[1, 1]*.102/max(w, h), .3, 1.5))
    else:
        depth = float(np.clip(previous[5], .3, 1.5))
    depths = np.clip(depth + np.array([-.035, 0., .035]), .3, 1.5)
    rvec = Rotation.from_matrix(imu_rotation).as_rotvec()
    projections = []
    bounds = [float(region[0]), float(region[1]),
              float(region[0] + region[2]), float(region[1] + region[3])]
    for template_id, view_error in bank.nearest(imu_rotation, 2):
        segments = scoring_segments(bank.edges(template_id))
        for z in depths:
            tvec = np.array([ray[0]*z, ray[1]*z, z])
            lines = project_segments(segments, rvec, tvec, camera, distortion)
            if len(lines) < 4:
                continue
            points, bins = sample_projected_edges(lines)
            projections.append((template_id, view_error, tvec, points, bins))
            # A hand can leave only a small colored patch visible. The search
            # image must still contain the whole predicted CAD projection and
            # its allowed pixel shifts, not just the colored patch.
            bounds[0] = min(bounds[0], float(points[:, 0].min()) - 20)
            bounds[1] = min(bounds[1], float(points[:, 1].min()) - 20)
            bounds[2] = max(bounds[2], float(points[:, 0].max()) + 20)
            bounds[3] = max(bounds[3], float(points[:, 1].max()) + 20)
    if not projections:
        return None
    height, width = frame.shape[:2]
    x0, y0 = max(0, int(np.floor(bounds[0]))), max(0, int(np.floor(bounds[1])))
    x1, y1 = min(width, int(np.ceil(bounds[2]))), min(height, int(np.ceil(bounds[3])))
    region = (x0, y0, x1-x0, y1-y0)
    maps = directional_distance_maps(frame, region)
    best = None
    for template_id, view_error, tvec, points, bins in projections:
        for dy in range(-16, 17, 8):
            for dx in range(-16, 17, 8):
                score = chamfer_score(maps, points, bins, dx, dy, region)
                score += .0125*np.hypot(dx, dy) + .004*abs(tvec[2]-depth)*1000
                if best is None or score < best[0]:
                    best = (score, template_id, rvec, tvec.copy(), dx, dy,
                            view_error)
    score, template_id, rvec, tvec, dx, dy, view_error = best
    points, bins = sample_projected_edges(project_segments(
        scoring_segments(bank.edges(template_id)), rvec, tvec, camera, distortion))
    for fine_dy in range(max(-16, dy-6), min(16, dy+6)+1, 2):
        for fine_dx in range(max(-16, dx-6), min(16, dx+6)+1, 2):
            candidate_score = chamfer_score(maps, points, bins, fine_dx, fine_dy, region)
            candidate_score += (.0125*np.hypot(fine_dx, fine_dy) +
                                .004*abs(tvec[2]-depth)*1000)
            if candidate_score < score:
                score, dx, dy = candidate_score, fine_dx, fine_dy
    tvec[0] += dx*tvec[2]/camera[0, 0]
    tvec[1] += dy*tvec[2]/camera[1, 1]
    # Small visual orientation correction around the IMU prediction. The
    # visibility template stays fixed within this local 4.5-degree search.
    segments = scoring_segments(bank.edges(template_id))
    base_rotation = Rotation.from_rotvec(rvec)
    current_rotation = base_rotation
    def rotation_score(candidate):
        candidate_rvec = candidate.as_rotvec()
        projected = project_segments(segments, candidate_rvec, tvec,
                                     camera, distortion)
        sample, directions = sample_projected_edges(projected)
        disagreement = np.rad2deg((candidate*base_rotation.inv()).magnitude())
        return chamfer_score(maps, sample, directions, 0, 0, region) + .04*disagreement
    rotation_cost = rotation_score(current_rotation)
    for step_deg in (3., 1.5):
        best_rotation = current_rotation
        for axis in np.eye(3):
            for sign in (-1., 1.):
                trial = Rotation.from_rotvec(axis*np.deg2rad(step_deg*sign)) * current_rotation
                if np.rad2deg((trial*base_rotation.inv()).magnitude()) > 5.:
                    continue
                trial_cost = rotation_score(trial)
                if trial_cost < rotation_cost:
                    rotation_cost, best_rotation = trial_cost, trial
        current_rotation = best_rotation
    rvec = current_rotation.as_rotvec()
    score = float(rotation_cost + .0125*np.hypot(dx, dy) +
                  .004*abs(tvec[2]-depth)*1000)
    pose = np.r_[rvec, tvec]
    return pose, int(template_id), float(score), float(view_error)
