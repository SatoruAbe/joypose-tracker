"""Match a shaded CAD rendering to camera edges and local tonal pattern."""

import cv2
import numpy as np

from .shaded_render import render_shaded


def refine_translation(frame, mesh, pose, camera_matrix, distortion,
                       region, max_shift_px=12):
    """Return pixel shift, baseline score, and best score for an already fitted pose."""
    x0, y0, width, height = region
    actual = frame[y0:y0+height, x0:x0+width]
    if actual.shape[:2] != (height, width):
        return np.zeros(2), float("inf"), float("inf")
    shaded, coverage = render_shaded(mesh, pose[:3], pose[3:],
                                     camera_matrix, distortion, region)
    model_gray = cv2.cvtColor(shaded, cv2.COLOR_BGR2GRAY)
    actual_gray = cv2.cvtColor(actual, cv2.COLOR_BGR2GRAY)
    model_edges = cv2.Canny(model_gray, 35, 95)
    actual_edges = cv2.Canny(cv2.GaussianBlur(actual_gray, (3, 3), 0), 35, 95)
    actual_distance = cv2.distanceTransform(255-actual_edges, cv2.DIST_L2, 3)
    model_distance = cv2.distanceTransform(255-model_edges, cv2.DIST_L2, 3)
    my, mx = np.where(model_edges > 0)
    ay, ax = np.where(actual_edges > 0)
    py, px = np.where(coverage[::3, ::3] > 0)
    py, px = py*3, px*3
    if len(mx) < 20 or len(px) < 30:
        return np.zeros(2), float("inf"), float("inf")
    if len(ax) > 4000:
        indices = np.linspace(0, len(ax)-1, 4000).astype(int)
        ax, ay = ax[indices], ay[indices]
    model_tone = model_gray[py, px].astype(float)
    model_tone = (model_tone - model_tone.mean()) / max(model_tone.std(), 8)

    def score(dx, dy):
        valid = ((mx+dx >= 0) & (mx+dx < width) &
                 (my+dy >= 0) & (my+dy < height))
        if valid.mean() < .8:
            return float("inf")
        forward = np.minimum(actual_distance[my[valid]+dy, mx[valid]+dx], 12).mean()
        bx, by = ax-dx, ay-dy
        inside = ((bx >= 0) & (bx < width) & (by >= 0) & (by < height))
        bx, by = bx[inside], by[inside]
        in_body = coverage[by, bx] > 0
        if in_body.sum() < 15:
            return float("inf")
        reverse = np.minimum(model_distance[by[in_body], bx[in_body]], 12).mean()
        valid_tone = ((px+dx >= 0) & (px+dx < width) &
                      (py+dy >= 0) & (py+dy < height))
        camera_tone = actual_gray[py[valid_tone]+dy, px[valid_tone]+dx].astype(float)
        camera_tone = (camera_tone-camera_tone.mean()) / max(camera_tone.std(), 8)
        tone = np.minimum(np.abs(camera_tone-model_tone[valid_tone]), 2).mean()
        return .5*forward + .5*reverse + .5*tone + .025*np.hypot(dx, dy)

    baseline = score(0, 0)
    best = (baseline, 0, 0)
    # Coarse-to-fine search limits the number of image comparisons.
    for dy in range(-max_shift_px, max_shift_px+1, 3):
        for dx in range(-max_shift_px, max_shift_px+1, 3):
            candidate = score(dx, dy)
            if candidate < best[0]:
                best = (candidate, dx, dy)
    _, coarse_x, coarse_y = best
    for dy in range(max(-max_shift_px, coarse_y-2), min(max_shift_px, coarse_y+2)+1):
        for dx in range(max(-max_shift_px, coarse_x-2), min(max_shift_px, coarse_x+2)+1):
            candidate = score(dx, dy)
            if candidate < best[0]:
                best = (candidate, dx, dy)
    return np.array([best[1], best[2]], float), float(baseline), float(best[0])
