"""CAD silhouette fitting constrained to 5 degrees around recorded IMU pose."""

import argparse
import csv
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from optical_only import K, DIST, MESHES, outline, sample_ring
from tracker.imu_orientation import (orientation_at_frames, acceleration_at_frames,
                                     cad_front_anchor, FRONT_CAD_FRAME_CHANGE)
from tracker.motion_gate import MotionGate
from tracker.feature_edges import (load_features, edge_distance_map,
                                   edge_distance_in_roi, feature_residuals,
                                   projected_boundaries)
from tracker.color_constraint import (purple_candidates, color_search_roi,
                                      align_pose_xy_to_color, color_support)
from tracker.shaded_render import load_shaded_mesh
from tracker.shaded_match import refine_translation


STEM = Path("recordings/joycon-test-20261207-005722")
OUTPUT = STEM.with_name(STEM.name + "-shaded-occlusion")
POSITION_RADIUS_M = .100
MAX_ROTATION = np.deg2rad(5)
MIN_IOU = .50
FEATURES = [load_features(f"models/{side}_features.npz")
            for side in ("left", "right")]
SHADED_MESHES = [load_shaded_mesh("models/switch.glb", side)
                 for side in ("left", "right")]


def bounded_rotation(parameters):
    """Smoothly map an unconstrained vector inside the 5 degree rotation ball."""
    length = np.linalg.norm(parameters)
    return MAX_ROTATION * (np.tanh(length) / length if length else 1) * parameters


def fit_contour(contour, vertices, imu_rotation, edge_distance, features,
                previous=None):
    observed = sample_ring(contour.reshape(-1, 2).astype(float))
    observed_tree = cKDTree(observed)
    x, y, w, h = cv2.boundingRect(contour)
    center = np.array([x + w/2, y + h/2], float)
    ray = cv2.undistortPoints(center.reshape(1, 1, 2), K, DIST).ravel()
    direction = Rotation.from_matrix(imu_rotation).as_rotvec()
    if previous is None:
        # Projected long dimension gives a view-aware starting depth.
        unit_points = cv2.projectPoints(vertices, direction, np.array([0., 0., 1.]), K, DIST)[0].reshape(-1, 2)
        extent = np.max(np.ptp(unit_points, axis=0))
        depth = np.clip(extent / max(w, h), .3, 1.5)
    else:
        depth = np.clip(previous[5], .3, 1.5)
    seed = np.r_[np.zeros(3), ray * depth, depth]

    def pose_of(p):
        rotation = imu_rotation @ Rotation.from_rotvec(bounded_rotation(p[:3])).as_matrix()
        return np.r_[Rotation.from_matrix(rotation).as_rotvec(), p[3:]]

    def residual(p):
        pose = pose_of(p)
        projected = sample_ring(outline(vertices, pose))
        forward = np.minimum(observed_tree.query(projected)[0], 25)
        backward = np.minimum(cKDTree(projected).query(observed)[0], 25)
        physical_edges = .8 * feature_residuals(
            edge_distance, features, pose, K, DIST, samples_per_part=12)
        # Weak position prior; optical outline still determines translation.
        regularizer = np.r_[(p[3:5] - seed[3:5]) * 12,
                            (p[5] - seed[5]) * 5, p[:3] * .5]
        return np.r_[forward, backward, physical_edges, regularizer]

    result = least_squares(residual, seed, loss="soft_l1", f_scale=4,
                           max_nfev=22, diff_step=1e-3,
                           bounds=([-3]*3 + [-1, -1, .25],
                                   [3]*3 + [1, 1, 1.8]))
    pose = pose_of(result.x)
    projected = outline(vertices, pose)
    observed_hull = cv2.convexHull(contour).astype(np.float32)
    intersection = cv2.intersectConvexConvex(projected.astype(np.float32), observed_hull)[0]
    union = cv2.contourArea(projected.astype(np.float32)) + cv2.contourArea(observed_hull) - intersection
    support = color_support(projected, contour)
    edge_residual = feature_residuals(edge_distance, features, pose, K, DIST,
                                     samples_per_part=12)
    edge_score = float(np.mean(edge_residual))
    return (pose, projected, intersection / max(union, 1), support,
            np.rad2deg(np.linalg.norm(bounded_rotation(result.x[:3]))), edge_score)


def partial_pose_from_color(contour, vertices, imu_rotation, previous):
    """Keep prior depth and minimally move the CAD to contain visible color."""
    if previous is None:
        return None
    pose = previous.copy()
    pose[:3] = Rotation.from_matrix(imu_rotation).as_rotvec()
    projected = outline(vertices, pose)
    pose, shift_px = align_pose_xy_to_color(pose, projected, contour, K, DIST)
    projected = outline(vertices, pose)
    observed_area = max(cv2.contourArea(contour), 1)
    projected_area = max(cv2.contourArea(projected.astype(np.float32)), 1)
    visible_fraction = observed_area / projected_area
    support = color_support(projected, contour)
    if not (.08 <= visible_fraction <= .7 and support >= .9 and shift_px <= 80):
        return None
    hull = cv2.convexHull(contour).astype(np.float32)
    intersection = cv2.intersectConvexConvex(projected.astype(np.float32), hull)[0]
    union = projected_area + cv2.contourArea(hull) - intersection
    return pose, projected, intersection / max(union, 1), support, 0., np.nan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Process a short prefix for matcher validation")
    parser.add_argument("--vision-every-n", type=int, default=1,
                        help="Run color, edge and CAD matching every N camera frames")
    args = parser.parse_args()
    if args.vision_every_n < 1:
        parser.error("--vision-every-n must be >= 1")
    output = (OUTPUT.with_name(OUTPUT.name + f"-vision-n{args.vision_every_n}")
              if args.vision_every_n > 1 else OUTPUT)
    frame_times = np.loadtxt(str(STEM) + ".frames.csv", delimiter=",", skiprows=1)[:, 1]
    if args.max_frames is not None:
        frame_times = frame_times[:args.max_frames]
    with (STEM.with_name(STEM.name + "-optical-only.csv")).open(newline="") as stream:
        anchors = {(int(r["frame"]), r["side"]): r for r in csv.DictReader(stream)}
    rotations = []
    accelerations = []
    for side, letter in (("left", "L"), ("right", "R")):
        anchor = anchors[(0, letter)]
        if anchor["status"] != "FIT":
            raise ValueError(f"No camera pose at anchor for {side}")
        camera_rotation = cad_front_anchor(Rotation.from_rotvec(
            [float(anchor[k]) for k in ("rx", "ry", "rz")]).as_matrix())
        rotations.append(orientation_at_frames(str(STEM) + ".imu.csv", frame_times,
                                               side, camera_rotation,
                                               body_frame_rotation=FRONT_CAD_FRAME_CHANGE))
        accelerations.append(acceleration_at_frames(str(STEM) + ".imu.csv", frame_times,
                                                    side, rotations[-1],
                                                    body_frame_rotation=FRONT_CAD_FRAME_CHANGE))

    capture = cv2.VideoCapture(str(STEM) + ".avi")
    fps = capture.get(cv2.CAP_PROP_FPS)
    width, height = int(capture.get(3)), int(capture.get(4))
    writer = cv2.VideoWriter(str(output) + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not capture.isOpened() or not writer.isOpened():
        raise RuntimeError("Could not open input or output video")
    previous = [None, None]
    # Equal bounds make the candidate radius independent of IMU acceleration and age.
    gates = [MotionGate(max_age=.35, min_radius_m=POSITION_RADIUS_M,
                        max_radius_m=POSITION_RADIUS_M, center_accel_scale=.3)
             for _ in range(2)]
    recent = [deque(maxlen=max(1, round(fps))) for _ in range(2)]
    totals = [0, 0]
    with open(str(output) + ".csv", "w", newline="") as stream:
        log = csv.writer(stream)
        log.writerow("frame,time_s,side,status,iou,color_support,imu_offset_deg,edge_px,shade_before,shade_after,rx,ry,rz,x,y,z,roi_x,roi_y,roi_w,roi_h".split(","))
        for frame_index, timestamp in enumerate(frame_times):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Video ended at frame {frame_index}")
            panel = cv2.LUT(frame, np.uint8(255*5*np.arange(256.)/(255+4*np.arange(256.))))
            vision_due = frame_index % args.vision_every_n == 0
            if vision_due:
                _, image_edges = edge_distance_map(panel)
                b, g, r = cv2.split(cv2.blur(panel, (9, 9)).astype(np.int16))
                yellow_mask = (g-b>17)&(r-b>27)&(r-g>7)
            cv2.putText(panel, "Shaded CAD / IMU 5 deg / color-limited edge ROI", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
            for side in range(2):
                if not vision_due:
                    log.writerow([frame_index, timestamp, "LR"[side], "SKIPPED",
                                  *([""] * 16)])
                    cv2.putText(panel, f'{"LR"[side]} SKIPPED / IMU',
                                (width-455, 45+side*40),
                                cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 165, 255), 2)
                    continue
                if side == 0:
                    contours = purple_candidates(panel)
                else:
                    mask = cv2.morphologyEx(yellow_mask.astype(np.uint8), cv2.MORPH_CLOSE,
                                            np.ones((13, 13), np.uint8))
                    contours = [c for c in cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)[0] if cv2.contourArea(c) > 200
                                and min(cv2.boundingRect(c)[2:]) >= 8]
                depth = previous[side][5] if previous[side] is not None else .7
                prediction = gates[side].predict(timestamp,
                    accelerations[side][frame_index], K[0, 0] / depth)
                if prediction is not None:
                    predicted_center, radius = prediction
                    contours = [c for c in contours if np.linalg.norm(
                        np.mean(c.reshape(-1, 2), axis=0) - predicted_center) < radius]
                    contours.sort(key=lambda c: np.linalg.norm(
                        np.mean(c.reshape(-1, 2), axis=0) - predicted_center))
                elif previous[side] is not None:
                    old_center = cv2.projectPoints(np.zeros((1, 3)), previous[side][:3],
                                                   previous[side][3:], K, DIST)[0].ravel()
                    contours = [c for c in contours if np.linalg.norm(
                        np.mean(c.reshape(-1, 2), axis=0) - old_center) < 160]
                    contours.sort(key=lambda c: np.linalg.norm(
                        np.mean(c.reshape(-1, 2), axis=0) - old_center))
                else:
                    contours.sort(key=cv2.contourArea, reverse=True)
                found = None
                for contour in contours[:2]:
                    roi = color_search_roi(contour, panel.shape)
                    local_edges = edge_distance_in_roi(image_edges, roi)
                    candidate = fit_contour(contour, MESHES[side],
                                            rotations[side][frame_index], local_edges,
                                            FEATURES[side], previous[side])
                    rank = candidate[2] - .02 * candidate[5]
                    old_rank = (found[2] - .02 * found[5]
                                if found is not None else -np.inf)
                    if candidate[2] >= MIN_IOU and rank > old_rank:
                        found = (*candidate, contour, roi, False)
                if found is None and previous[side] is not None:
                    for contour in contours[:2]:
                        candidate = partial_pose_from_color(
                            contour, MESHES[side], rotations[side][frame_index],
                            previous[side])
                        if candidate is not None:
                            found = (*candidate, contour,
                                     color_search_roi(contour, panel.shape), True)
                            break
                if found is None:
                    previous[side] = None
                    recent[side].append(0)
                    log.writerow([frame_index, timestamp, "LR"[side], "LOST",
                                  *([""] * 16)])
                else:
                    pose, projected, iou, support, offset, edge_score, contour, roi, partial = found
                    shade_before = shade_after = ""
                    if not partial and cv2.Rodrigues(pose[:3])[0][2, 2] < -.65:
                        shift, before, after = refine_translation(
                            panel, SHADED_MESHES[side], pose, K, DIST, roi)
                        shade_before, shade_after = round(before, 3), round(after, 3)
                        if np.isfinite(after) and after < before-.05:
                            candidate_pose = pose.copy()
                            candidate_pose[3] += shift[0] * pose[5] / K[0, 0]
                            candidate_pose[4] += shift[1] * pose[5] / K[1, 1]
                            candidate_outline = outline(MESHES[side], candidate_pose)
                            observed_hull = cv2.convexHull(contour).astype(np.float32)
                            intersection = cv2.intersectConvexConvex(
                                candidate_outline.astype(np.float32), observed_hull)[0]
                            area = (cv2.contourArea(candidate_outline.astype(np.float32))
                                    + cv2.contourArea(observed_hull) - intersection)
                            candidate_iou = intersection / max(area, 1)
                            if candidate_iou >= iou-.03:
                                pose, projected, iou = candidate_pose, candidate_outline, candidate_iou
                                support = color_support(projected, contour)
                    previous[side] = pose
                    x, y, w, h = cv2.boundingRect(contour)
                    gates[side].update(timestamp, (x + w/2, y + h/2))
                    recent[side].append(1)
                    totals[side] += 1
                    x0, y0, rw, rh = roi
                    cv2.rectangle(panel, (x0, y0), (x0+rw, y0+rh),
                                  (255, 0, 255) if side == 0 else (0, 200, 255), 1)
                    cv2.polylines(panel, [projected.astype(np.int32)], True,
                                  (0, 165, 255) if partial else (255, 255, 0), 2)
                    if not partial:
                        for _, boundary, _ in projected_boundaries(FEATURES[side], pose, K, DIST, 12):
                            cv2.polylines(panel, [boundary.astype(np.int32)], True, (50, 220, 50), 1)
                        axes = cv2.projectPoints(np.vstack((np.zeros(3), np.eye(3)*.035)),
                                                 pose[:3], pose[3:], K, DIST)[0].reshape(-1, 2).astype(int)
                        for endpoint, color in zip(axes[1:], ((0, 0, 255), (0, 255, 0), (255, 80, 0))):
                            cv2.arrowedLine(panel, axes[0], endpoint, color, 3)
                    log.writerow([frame_index, timestamp, "LR"[side],
                                  "PARTIAL" if partial else "FIT",
                                  round(iou, 3), round(support, 3), round(offset, 3),
                                  round(edge_score, 3) if not partial else "",
                                  shade_before, shade_after, *pose, *roi])
                rate = sum(recent[side]) / len(recent[side])
                state = ("PARTIAL" if found[-1] else "FIT") if found else "LOST"
                label = f'{"LR"[side]} {state}  1s {rate:.0%}  total {totals[side]/(frame_index+1):.0%}'
                cv2.putText(panel, label, (width-455, 45+side*40),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
            writer.write(panel)
            if (frame_index + 1) % 75 == 0:
                print(frame_index + 1, totals, flush=True)
    capture.release()
    writer.release()
    print("complete", len(frame_times), totals)


if __name__ == "__main__":
    main()
