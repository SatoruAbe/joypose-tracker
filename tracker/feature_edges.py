"""Projected physical CAD part edges and robust image-edge distances."""

import cv2
import numpy as np


def load_features(path):
    with np.load(path, allow_pickle=False) as cache:
        names = [str(name) for name in cache["names"]]
        return [(name, cache[f"part_{index}"].astype(np.float64))
                for index, name in enumerate(names)]


def group_weight(name, rotation_matrix):
    # This model's front controls face the camera at the corrected front
    # anchor. Components on unseen surfaces do not create image evidence.
    front = max(0., -float(rotation_matrix[2, 2]))
    side = abs(float(rotation_matrix[0, 2]))
    top = abs(float(rotation_matrix[1, 2]))
    if name.startswith(("FaceButton", "Stick", "GimbalRing")):
        return front
    if name.startswith(("Bumper", "Trigger")):
        return .45 + .55 * top
    if name.startswith(("Rail", "SL", "SR", "Sync", "Release")):
        if front > .7:
            return 0.
        return side
    if name.startswith("Seam"):
        return .3
    return 0.


def edge_distance_map(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 35, 95)
    return cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3), edges


def edge_distance_in_roi(edges, region, outside_penalty=12.):
    """Use image edges inside a color ROI only for CAD component matching."""
    x, y, width, height = region
    if width <= 0 or height <= 0:
        raise ValueError("Edge ROI must have positive size")
    local = edges[y:y+height, x:x+width]
    if local.shape != (height, width):
        raise ValueError("Edge ROI extends beyond the image")
    result = np.full(edges.shape, outside_penalty, dtype=np.float32)
    result[y:y+height, x:x+width] = np.minimum(
        cv2.distanceTransform(255 - local, cv2.DIST_L2, 3), outside_penalty)
    return result


def projected_boundaries(features, pose, camera_matrix, distortion, samples_per_part=16):
    rvec, tvec = pose[:3], pose[3:]
    rotation = cv2.Rodrigues(rvec)[0]
    result = []
    for name, vertices in features:
        weight = group_weight(name, rotation)
        if weight < .05:
            continue
        points = cv2.projectPoints(vertices, rvec, tvec, camera_matrix, distortion)[0].reshape(-1, 2)
        hull = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2)
        if len(hull) < 3 or cv2.contourArea(hull) < 4:
            continue
        closed = np.vstack((hull, hull[0]))
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
        if arc[-1] < 2:
            continue
        distance = np.linspace(0, arc[-1], samples_per_part, endpoint=False)
        ring = np.stack([np.interp(distance, arc, closed[:, dimension])
                         for dimension in range(2)], axis=1)
        result.append((name, ring, weight))
    return result


def sample_distance(distance_map, points, outside_penalty=12.):
    height, width = distance_map.shape
    x = points[:, 0]
    y = points[:, 1]
    inside = (x >= 0) & (x < width-1) & (y >= 0) & (y < height-1)
    values = np.full(len(points), outside_penalty, float)
    if inside.any():
        sampled = cv2.remap(distance_map, x[inside].astype(np.float32).reshape(1, -1),
                            y[inside].astype(np.float32).reshape(1, -1),
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                            borderValue=outside_penalty)
        values[inside] = sampled.ravel()
    return np.minimum(values, outside_penalty)


def feature_residuals(distance_map, features, pose, camera_matrix, distortion,
                      samples_per_part=16):
    # Fixed residual length is required by least_squares. Hidden parts carry
    # zero weight; visible but occluded edges are bounded by the robust loss.
    residuals = []
    boundaries = {name: (ring, weight) for name, ring, weight in
                  projected_boundaries(features, pose, camera_matrix, distortion,
                                       samples_per_part)}
    for name, _ in features:
        if name in boundaries:
            ring, weight = boundaries[name]
            residuals.extend(np.sqrt(weight) * sample_distance(distance_map, ring))
        else:
            residuals.extend(np.zeros(samples_per_part))
    return np.asarray(residuals, float)
