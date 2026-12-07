"""Image-plane position constraint from the purple Joy-Con shell."""

import cv2
import numpy as np


def purple_region(brightened_bgr):
    """Return a sufficiently solid purple component, or None if ambiguous."""
    b, g, r = cv2.split(cv2.blur(brightened_bgr, (9, 9)).astype(np.int16))
    mask = ((b - g > 45) & (r - g > 28) & (b - r > 5)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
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
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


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
