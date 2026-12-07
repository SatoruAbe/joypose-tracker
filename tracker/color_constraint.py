"""Image-plane position constraint from the purple Joy-Con shell."""

import cv2
import numpy as np


PURPLE_BGR_DELTA = (40, 24, 3)


def purple_mask(brightened_bgr, thresholds=PURPLE_BGR_DELTA):
    """Extract purple shell pixels from the brightened camera frame."""
    b, g, r = cv2.split(cv2.blur(brightened_bgr, (9, 9)).astype(np.int16))
    mask = ((b - g > thresholds[0]) & (r - g > thresholds[1]) &
            (b - r > thresholds[2])).astype(np.uint8)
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
    """Shift camera X/Y until the CAD bounding-box center matches the color box.

    Z and orientation are held fixed. This produces an image-plane correction,
    not a new 3D depth measurement.
    """
    pose = np.asarray(pose, dtype=float).copy()
    model_center = box_center(projected)
    color_center = box_center(color_contour)
    pair = np.stack((model_center, color_center)).reshape(2, 1, 2)
    rays = cv2.undistortPoints(pair, camera_matrix, distortion).reshape(2, 2)
    pose[3:5] += (rays[1] - rays[0]) * pose[5]
    return pose, float(np.linalg.norm(color_center - model_center))


def projection_fits_color(projected, color_contour):
    """Reject a CAD outline that extends far beyond the observed color region."""
    _, _, model_w, model_h = cv2.boundingRect(projected.astype(np.float32))
    _, _, color_w, color_h = cv2.boundingRect(color_contour)
    center_error = np.linalg.norm(box_center(projected) - box_center(color_contour))
    return (model_w <= 1.25 * color_w + 8 and
            model_h <= 1.25 * color_h + 8 and
            center_error <= max(8, .1 * max(color_w, color_h)))
