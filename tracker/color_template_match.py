"""Match pre-rendered, flat-color CAD views without runtime mesh rendering."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .color_constraint import color_support
from .two_tone import template_two_tone


def template_affine(size, center, scale, roll_deg):
    angle = np.deg2rad(roll_deg)
    co, si = np.cos(angle)*scale, np.sin(angle)*scale
    half = size/2
    return np.array([[co, -si, center[0] - (co-si)*half],
                     [si, co, center[1] - (si+co)*half]], np.float32)


def visible_color_fraction(observed_area, template_color_area, scale):
    """Visible shell area relative to the projected CAD color area."""
    projected_area = template_color_area * scale**2
    return float(np.clip(observed_area/max(projected_area, 1.), 0., 1.))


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
    color_area = int(np.count_nonzero(colorful))
    two_tone_edges = cv2.Canny(template_two_tone(image, mask), 50, 150)
    tone_y, tone_x = np.where(two_tone_edges > 0)
    if len(tone_x) > max_edge:
        take = np.linspace(0, len(tone_x)-1, max_edge).astype(int)
        tone_x, tone_y = tone_x[take], tone_y[take]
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
            colors, np.stack((mask_x, mask_y), axis=1).astype(np.float32),
            color_area, np.stack((tone_x, tone_y), axis=1).astype(np.float32))


def transform_points(points, matrix, shift=(0, 0)):
    return points @ matrix[:, :2].T + matrix[:, 2] + shift


def score_shifts(edge_base, color_base, colors, shifts, frame, edge_distance,
                 color_weight=18.):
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

    scores = edge_cost + .0125*np.linalg.norm(shifts, axis=1)
    if color_weight > 0:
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
        scores += color_weight*color_cost
        scores[color_inside.mean(axis=1) < .8] = np.inf
    scores[edge_inside.mean(axis=1) < .8] = np.inf
    return scores


def fit_color_template(contour, bank, imu_rotation, camera, distortion,
                       frame, edge_distance, previous=None,
                       adaptive_color=False, match_mode="color", _recovery=False):
    """Fit view, depth and image-plane center; return pose and match evidence."""
    if getattr(bank, 'mesh', None) is not None:
        from .exact_pose_match import fit_exact_pose
        return fit_exact_pose(contour, bank.mesh, imu_rotation, camera, distortion,
                              frame, edge_distance, previous, match_mode)
    if len(bank.images) == 0:
        return None
    x, y, w, h = cv2.boundingRect(contour)
    observed_color_area = cv2.contourArea(contour)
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
        edge_points, color_points, colors, mask_points, template_color_area, tone_points = bank._sample_cache[template_id]
        matching_edges = tone_points if match_mode == "two_tone" else edge_points
        if len(matching_edges) < 20 or (match_mode == "color" and len(color_points) < 20):
            continue
        for z in depths:
            scale = bank.reference_depth/z
            visible_fraction = visible_color_fraction(
                observed_color_area, template_color_area, scale)
            # Keep a color floor so small patches can still identify L/R;
            # reduce the influence of occluded color samples when little of
            # the shell is visible. Internal and outer edges remain scored.
            color_weight = (0. if match_mode == "two_tone" else
                            18*(.25+.75*visible_fraction) if adaptive_color else 18.)
            for center in centers:
                matrix = template_affine(bank.images.shape[1], center,
                                         scale, roll_deg)
                edge_base = transform_points(matching_edges, matrix)
                color_base = transform_points(color_points, matrix)
                scores = score_shifts(edge_base, color_base, colors, shifts,
                                      frame, edge_distance, color_weight)
                # A CAD center can be displaced from a partly visible color
                # patch, but it cannot be arbitrarily far from that patch.
                max_offset_px = min(220., max(80., .075*camera[0, 0]/z))
                trial_centers = center + shifts
                scores[np.linalg.norm(trial_centers-color_center, axis=1) >
                       max_offset_px] = np.inf
                for choice in np.argsort(scores)[:12]:
                    score = float(scores[choice] + .004*abs(z-depth)*1000)
                    if not np.isfinite(score) or (best is not None and score >= best[0]):
                        break
                    trial_center = trial_centers[choice]
                    hull = projected_template_hull(bank, template_id, roll_deg,
                                                   trial_center, z)
                    support = color_support(hull, contour, margin_px=12)
                    if support >= .8:
                        best = (score, template_id, roll_deg, view_error,
                                z, trial_center, visible_fraction, support)
                        break
    if best is None:
        if previous is not None and not _recovery:
            recovered = []
            for offset in (-.105, .105):
                widened = np.asarray(previous, dtype=float).copy()
                widened[5] = np.clip(depth + offset, .3, 1.5)
                widened[3:5] *= widened[5]/depth
                result = fit_color_template(
                    contour, bank, imu_rotation, camera, distortion,
                    frame, edge_distance, previous=widened,
                    adaptive_color=adaptive_color, match_mode=match_mode,
                    _recovery=True)
                if result is not None:
                    recovered.append(result)
            if recovered:
                return min(recovered, key=lambda result:
                           result[2] + .004*abs(result[0][5]-depth)*1000)
        return None
    score, template_id, roll_deg, view_error, z, center, visible_fraction, support = best
    ray = cv2.undistortPoints(np.asarray(center, np.float32).reshape(1, 1, 2),
                              camera, distortion).ravel()
    pose = np.r_[Rotation.from_matrix(imu_rotation).as_rotvec(), ray*z, z]
    return (pose, int(template_id), float(score), float(support),
            float(view_error), float(roll_deg), float(visible_fraction))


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
                        distortion, opacity=.6, render_mode="color"):
    """Overlay the CAD view, using the two-tone classes when matched that way."""
    if getattr(bank, 'mesh', None) is not None:
        from .exact_pose_match import draw_exact_pose
        return draw_exact_pose(frame, bank.mesh, pose, camera, distortion,
                               opacity, render_mode)
    center = cv2.projectPoints(np.zeros((1, 3)), pose[:3], pose[3:],
                               camera, distortion)[0].ravel()
    matrix = template_affine(bank.images.shape[1], center,
                             bank.reference_depth/pose[5], roll_deg)
    height, width = frame.shape[:2]
    if render_mode == "two_tone":
        if not hasattr(bank, "_tone_render_cache"):
            bank._tone_render_cache = {}
        if template_id not in bank._tone_render_cache:
            labels = template_two_tone(bank.images[template_id],
                                       bank.masks[template_id])
            bank._tone_render_cache[template_id] = cv2.cvtColor(
                labels, cv2.COLOR_GRAY2BGR)
        source = bank._tone_render_cache[template_id]
    else:
        source = bank.images[template_id]
    image = cv2.warpAffine(source, matrix, (width, height))
    mask = cv2.warpAffine(bank.masks[template_id], matrix, (width, height)) > 0
    if np.any(mask):
        frame[mask] = cv2.addWeighted(frame[mask], 1-opacity,
                                      image[mask], opacity, 0)
    return mask
