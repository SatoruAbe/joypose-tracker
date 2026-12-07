"""Image-plane position constraint from the purple Joy-Con shell."""

import cv2
import numpy as np


PURPLE_HSV_LOW = (132, 90, 25)
PURPLE_HSV_HIGH = (150, 255, 255)
YELLOW_HSV_LOW = (17, 90, 30)
YELLOW_HSV_HIGH = (33, 255, 255)


def purple_mask(brightened_bgr):
    """Extract saturated purple, including the dim shell seen edge-on."""
    hsv = cv2.cvtColor(cv2.blur(brightened_bgr, (5, 5)), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, PURPLE_HSV_LOW, PURPLE_HSV_HIGH) // 255
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            np.ones((13, 13), np.uint8))


def yellow_mask(brightened_bgr):
    """Keep yellow shell pixels while rejecting similarly hued skin."""
    blurred = cv2.blur(brightened_bgr, (9, 9))
    b, g, r = cv2.split(blurred.astype(np.int16))
    color_delta = ((g - b > 17) & (r - b > 27) & (r - g > 7)).astype(np.uint8)
    hsv = cv2.cvtColor(cv2.blur(brightened_bgr, (5, 5)), cv2.COLOR_BGR2HSV)
    hue_gate = cv2.inRange(hsv, YELLOW_HSV_LOW, YELLOW_HSV_HIGH) // 255
    mask = cv2.bitwise_and(color_delta, hue_gate)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            np.ones((13, 13), np.uint8))


def purple_candidates(brightened_bgr):
    """Return plausible purple components, largest first."""
    mask = purple_mask(brightened_bgr)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        # A tilted controller has a sparse axis-aligned box. Convexity is a
        # better guard against scattered purple noise and partial occlusion.
        solidity = area / max(cv2.contourArea(cv2.convexHull(contour)), 1)
        if area >= 200 and min(w, h) >= 8 and max(w, h) < 320 and solidity >= .60:
            candidates.append((area, contour))
    return [contour for _, contour in sorted(candidates, key=lambda item: item[0],
                                            reverse=True)]


def purple_region(brightened_bgr, expected_center=None, max_distance_px=160):
    """Prefer the purple component near the previous image observation."""
    candidates = [contour for contour in purple_candidates(brightened_bgr)
                  if cv2.contourArea(contour) >= 400]
    if expected_center is not None:
        candidates = [contour for contour in candidates if
                      np.linalg.norm(box_center(contour) - expected_center) <= max_distance_px]
        return min(candidates, key=lambda contour:
                   np.linalg.norm(box_center(contour) - expected_center)) if candidates else None
    return candidates[0] if candidates else None


def color_search_roi(contour, image_shape, padding=20):
    """Bound CAD image-edge evaluation to a color component and margin."""
    x, y, w, h = cv2.boundingRect(contour)
    height, width = image_shape[:2]
    x0, y0 = max(0, x - padding), max(0, y - padding)
    x1, y1 = min(width, x + w + padding), min(height, y + h + padding)
    return x0, y0, x1 - x0, y1 - y0


def box_center(contour):
    x, y, w, h = cv2.boundingRect(contour.astype(np.float32))
    return np.array([x + w / 2, y + h / 2], dtype=float)


def align_pose_xy_to_color(pose, projected, color_contour, camera_matrix, distortion):
    """Move the model only enough to cover the observed color box.

    A partly occluded color patch can lie anywhere inside the full controller.
    Its center must not be treated as the controller center. Z and orientation
    are held fixed, so this is only an image-plane correction.
    """
    pose = np.asarray(pose, dtype=float).copy()
    mx, my, mw, mh = cv2.boundingRect(projected.astype(np.float32))
    cx, cy, cw, ch = cv2.boundingRect(color_contour)
    shift = []
    for model_start, model_size, color_start, color_size in (
            (mx, mw, cx, cw), (my, mh, cy, ch)):
        if model_size < color_size:
            shift.append(0.)
            continue
        low = color_start + color_size - model_start - model_size
        high = color_start - model_start
        shift.append(float(np.clip(0, low, high)))
    shift = np.asarray(shift)
    model_center = box_center(projected)
    target_center = model_center + shift
    pair = np.stack((model_center, target_center)).reshape(2, 1, 2)
    rays = cv2.undistortPoints(pair, camera_matrix, distortion).reshape(2, 2)
    pose[3:5] += (rays[1] - rays[0]) * pose[5]
    return pose, float(np.linalg.norm(shift))


def color_outside_distances(projected, color_points):
    """Distance of color points outside the projected convex CAD silhouette."""
    polygon = np.asarray(projected, dtype=float).reshape(-1, 2)
    points = np.asarray(color_points, dtype=float).reshape(-1, 2)
    if len(polygon) < 3:
        return np.full(len(points), np.inf)
    edges = np.roll(polygon, -1, axis=0) - polygon
    offset = points[:, None, :] - polygon[None, :, :]
    cross = edges[None, :, 0] * offset[:, :, 1] - edges[None, :, 1] * offset[:, :, 0]
    sign = np.sign(cv2.contourArea(polygon.astype(np.float32), oriented=True))
    signed = sign * cross / np.maximum(np.linalg.norm(edges, axis=1), 1e-9)
    return np.maximum(0, -signed.min(axis=1))


def color_support(projected, color_contour, margin_px=12):
    """Fraction of the visible color contour covered by projected CAD."""
    return float(np.mean(color_outside_distances(
        projected, color_contour.reshape(-1, 2)) <= margin_px))


def projection_contains_color(projected, color_contour, margin_px=12,
                              min_fraction=.8):
    """Accept when the model contains nearly all visible colored pixels."""
    return color_support(projected, color_contour, margin_px) >= min_fraction
