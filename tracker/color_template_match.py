"""Match pre-rendered, flat-color CAD views without runtime mesh rendering."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .color_constraint import color_support


def template_affine(size, center, scale, roll_deg):
    angle = np.deg2rad(roll_deg)
    co, si = np.cos(angle)*scale, np.sin(angle)*scale
    half = size/2
    return np.array([[co, -si, center[0] - (co-si)*half],
                     [si, co, center[1] - (si+co)*half]], np.float32)


def sample_template(image, mask, max_edge=600, max_color=400):
    edges = cv2.Canny(image, 35, 95)
    edge_y, edge_x = np.where(edges > 0)
    if len(edge_x) > max_edge:
        take = np.linspace(0, len(edge_x)-1, max_edge).astype(int)
        edge_x, edge_y = edge_x[take], edge_y[take]
    color_pixels = image.astype(np.float32)
    colorful = ((mask > 0) &
                (color_pixels.max(axis=2)-color_pixels.min(axis=2) > 45) &
                (color_pixels.max(axis=2) > 80))
    color_y, color_x = np.where(colorful)
    if len(color_x) > max_color:
        take = np.linspace(0, len(color_x)-1, max_color).astype(int)
        color_x, color_y = color_x[take], color_y[take]
    colors = color_pixels[color_y, color_x]
    colors /= np.maximum(colors.sum(axis=1, keepdims=True), 1.)
    mask_y, mask_x = np.where(mask > 0)
    if len(mask_x) > 2000:
        take = np.linspace(0, len(mask_x)-1, 2000).astype(int)
        mask_x, mask_y = mask_x[take], mask_y[take]
    return (np.stack((edge_x, edge_y), axis=1).astype(np.float32),
            np.stack((color_x, color_y), axis=1).astype(np.float32),
            colors, np.stack((mask_x, mask_y), axis=1).astype(np.float32))


def transform_points(points, matrix, shift=(0, 0)):
    return points @ matrix[:, :2].T + matrix[:, 2] + shift


def score_shifts(edge_base, color_base, colors, shifts, frame, edge_distance):
    """Evaluate the full local translation grid with NumPy instead of Python loops."""
    height, width = frame.shape[:2]
    edge_xy = np.rint(edge_base[None] + shifts[:, None]).astype(np.int32)
    edge_inside = ((edge_xy[:, :, 0] >= 0) & (edge_xy[:, :, 0] < width) &
                   (edge_xy[:, :, 1] >= 0) & (edge_xy[:, :, 1] < height))
    ex = np.clip(edge_xy[:, :, 0], 0, width-1)
    ey = np.clip(edge_xy[:, :, 1], 0, height-1)
    edge_values = np.minimum(edge_distance[ey, ex], 12.)
    edge_values[~edge_inside] = 12.
    edge_keep = max(1, int(.7*edge_values.shape[1]))
    edge_cost = np.partition(edge_values, edge_keep-1, axis=1)[:, :edge_keep].mean(axis=1)

    color_xy = np.rint(color_base[None] + shifts[:, None]).astype(np.int32)
    color_inside = ((color_xy[:, :, 0] >= 0) & (color_xy[:, :, 0] < width) &
                    (color_xy[:, :, 1] >= 0) & (color_xy[:, :, 1] < height))
    cx = np.clip(color_xy[:, :, 0], 0, width-1)
    cy = np.clip(color_xy[:, :, 1], 0, height-1)
    observed = frame[cy, cx].astype(np.float32)
    observed /= np.maximum(observed.sum(axis=2, keepdims=True), 1.)
    color_error = np.linalg.norm(observed-colors[None], axis=2)
    color_error[~color_inside] = 1.
    color_keep = max(1, int(.5*color_error.shape[1]))
    color_cost = np.partition(color_error, color_keep-1, axis=1)[:, :color_keep].mean(axis=1)
    scores = edge_cost + 18*color_cost + .0125*np.linalg.norm(shifts, axis=1)
    scores[(edge_inside.mean(axis=1) < .8) |
           (color_inside.mean(axis=1) < .8)] = np.inf
    return scores


def fit_color_template(contour, bank, imu_rotation, camera, distortion,
                       frame, edge_distance, previous=None):
    """Fit view, depth and image-plane center; return pose and match evidence."""
    if len(bank.images) == 0:
        return None
    x, y, w, h = cv2.boundingRect(contour)
    color_center = np.array([x+w/2, y+h/2], float)
    if previous is None:
        depth = float(np.clip(camera[1, 1]*.102/max(w, h), .3, 1.5))
        centers = [color_center]
    else:
        depth = float(np.clip(previous[5], .3, 1.5))
        projected = cv2.projectPoints(np.zeros((1, 3)), previous[:3],
                                      previous[3:], camera, distortion)[0].ravel()
        centers = [color_center, projected]
    depths = np.clip(depth + np.array([-.035, 0., .035]), .3, 1.5)
    shifts = np.array([(dx, dy) for dy in range(-48, 49, 12)
                       for dx in range(-48, 49, 12)], np.float32)
    best = None
    if not hasattr(bank, "_sample_cache"):
        bank._sample_cache = {}
    for template_id, roll_deg, view_error in bank.nearest(imu_rotation, 2):
        if template_id not in bank._sample_cache:
            bank._sample_cache[template_id] = sample_template(
                bank.images[template_id], bank.masks[template_id])
        edge_points, color_points, colors, mask_points = bank._sample_cache[template_id]
        if len(edge_points) < 20 or len(color_points) < 20:
            continue
        for z in depths:
            scale = bank.reference_depth/z
            for center in centers:
                matrix = template_affine(bank.images.shape[1], center,
                                         scale, roll_deg)
                edge_base = transform_points(edge_points, matrix)
                color_base = transform_points(color_points, matrix)
                scores = score_shifts(edge_base, color_base, colors, shifts,
                                      frame, edge_distance)
                choice = int(np.argmin(scores))
                score = float(scores[choice] + .004*abs(z-depth)*1000)
                if np.isfinite(score) and (best is None or score < best[0]):
                    best = (score, template_id, roll_deg, view_error,
                            z, center + shifts[choice])
    if best is None:
        return None
    score, template_id, roll_deg, view_error, z, center = best
    hull = projected_template_hull(bank, template_id, roll_deg, center, z)
    support = color_support(hull, contour, margin_px=12)
    ray = cv2.undistortPoints(np.asarray(center, np.float32).reshape(1, 1, 2),
                              camera, distortion).ravel()
    pose = np.r_[Rotation.from_matrix(imu_rotation).as_rotvec(), ray*z, z]
    return pose, int(template_id), float(score), float(support), float(view_error), float(roll_deg)


def projected_template_hull(bank, template_id, roll_deg, center, depth):
    if not hasattr(bank, "_sample_cache"):
        bank._sample_cache = {}
    if template_id not in bank._sample_cache:
        bank._sample_cache[template_id] = sample_template(
            bank.images[template_id], bank.masks[template_id])
    mask_points = bank._sample_cache[template_id][3]
    matrix = template_affine(bank.images.shape[1], center,
                             bank.reference_depth/depth, roll_deg)
    projected_mask = transform_points(mask_points, matrix)
    return cv2.convexHull(projected_mask.astype(np.float32)).reshape(-1, 2)


def draw_color_template(frame, bank, template_id, roll_deg, pose, camera,
                        distortion, opacity=.6):
    """Overlay exactly the colored view used for matching."""
    center = cv2.projectPoints(np.zeros((1, 3)), pose[:3], pose[3:],
                               camera, distortion)[0].ravel()
    matrix = template_affine(bank.images.shape[1], center,
                             bank.reference_depth/pose[5], roll_deg)
    height, width = frame.shape[:2]
    image = cv2.warpAffine(bank.images[template_id], matrix, (width, height))
    mask = cv2.warpAffine(bank.masks[template_id], matrix, (width, height)) > 0
    frame[mask] = cv2.addWeighted(frame[mask], 1-opacity,
                                  image[mask], opacity, 0)
    return mask
