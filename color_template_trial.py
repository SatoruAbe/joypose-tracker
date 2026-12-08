"""Threaded recorded Joy-Con tracker with exact or stored-view CAD matching."""

import argparse
import csv
import json
from pathlib import Path
from queue import Empty, Full, Queue
import threading
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from optical_only import K, DIST
from tracker.color_constraint import (align_pose_xy_to_color, purple_candidates,
                                      yellow_mask)
from tracker.color_template_bank import ColorTemplateBank
from tracker.color_template_match import (draw_color_template, fit_color_template,
                                          projected_template_hull)
from tracker.imu_orientation import (FRONT_CAD_FRAME_CHANGE, acceleration_at_frames,
                                     cad_front_anchor, orientation_at_frames)
from tracker.orientation_anchor import VisualOrientationAnchor
from tracker.output_smoothing import AdaptivePositionSmoother
from tracker.translation_filter import TranslationFilter
from tracker.two_tone import camera_two_tone
from tracker.shaded_render import load_shaded_mesh
from tracker.exact_pose_match import pose_hull, align_exact_pose_xy_to_color
from tracker.visual_inertial_ekf import VisualInertialEKF


STEM = Path("recordings/joycon-test-20261207-005722")


def color_candidates(frame, side, combine_fragments=False):
    if side == 0:
        contours = purple_candidates(frame)
    else:
        mask = yellow_mask(frame)
        contours = [c for c in cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                                cv2.CHAIN_APPROX_SIMPLE)[0]
                    if cv2.contourArea(c) > 200 and
                    min(cv2.boundingRect(c)[2:]) >= 20]
    if not contours:
        return []
    largest_area = max(cv2.contourArea(c) for c in contours)
    selected = [c for c in contours if cv2.contourArea(c) >= .35*largest_area]
    if combine_fragments:
        from tracker.color_fragments import merge_nearby_fragments
        selected = merge_nearby_fragments(selected)
    return selected


def prepare_imu(times, stem=STEM, clock='arrival'):
    anchor_path = stem.with_name(stem.name + "-optical-only.csv")
    if not anchor_path.exists():
        raise FileNotFoundError(
            f"Optical anchor missing: {anchor_path}. "
            f"Run optical_only.py --recording-stem {stem} --auto-anchor --max-frames 1")
    with anchor_path.open(newline="") as stream:
        anchors = {(int(r["frame"]), r["side"]): r for r in csv.DictReader(stream)}
    common_frames = sorted({frame for frame, side in anchors if side == 'L'
                            and (frame, 'R') in anchors
                            and anchors[frame, 'L']['status'] == 'FIT'
                            and anchors[frame, 'R']['status'] == 'FIT'})
    if not common_frames:
        raise ValueError(f"No paired optical pose in {anchor_path}")
    anchor_frame = common_frames[0]
    if anchor_frame >= len(times):
        raise ValueError(f"Anchor frame {anchor_frame} is outside selected frames")
    rotations, accelerations, initial_poses = [], [], []
    for side, letter in (("left", "L"), ("right", "R")):
        anchor = anchors[anchor_frame, letter]
        initial_poses.append(np.array([float(anchor[k]) for k in
                                       ("rx", "ry", "rz", "x", "y", "z")]))
        initial = cad_front_anchor(Rotation.from_rotvec(
            [float(anchor[k]) for k in ("rx", "ry", "rz")]).as_matrix())
        rotation = orientation_at_frames(str(stem) + ".imu.csv", times, side,
                                         initial, anchor_frame=anchor_frame,
                                         body_frame_rotation=FRONT_CAD_FRAME_CHANGE, clock=clock)
        rotations.append(rotation)
        accelerations.append(acceleration_at_frames(str(stem) + ".imu.csv", times,
                                                    side, rotation,
                                                    body_frame_rotation=FRONT_CAD_FRAME_CHANGE,
                                                    gravity_frame=anchor_frame, clock=clock))
    return rotations, accelerations, initial_poses, anchor_frame


def pose_worker(inputs, outputs, stop, banks, rotations, accelerations,
                initial_poses, vision_every_n, smooth_positions,
                max_smoothing_lag_mm, fusion, adaptive_color, match_mode,
                anchor_frame, anchor_time, brightness_gain):
    values = np.arange(256, dtype=np.float32)
    brightness_lut = np.uint8(np.rint(
        255*brightness_gain*values/(255+(brightness_gain-1)*values)))
    filters = [TranslationFilter(min_radius_m=.1, max_radius_m=.1,
                                 max_depth_innovation_m=.025,
                                 center_accel_scale=.3,
                                 continuous_output=True) for _ in range(2)]
    anchors = [VisualOrientationAnchor() for _ in range(2)]
    ekfs = [VisualInertialEKF(pose[3:], time_s=anchor_time)
            for pose in initial_poses]
    smoothers = [AdaptivePositionSmoother(max_lag_m=max_smoothing_lag_mm/1000)
                 for _ in range(2)]
    previous = [pose.copy() for pose in initial_poses]
    for side in range(2):
        filters[side].step(anchor_time, np.zeros(3), initial_poses[side][3:])
    try:
        while not stop.is_set():
            try:
                item = inputs.get(timeout=.1)
            except Empty:
                continue
            if item is None:
                break
            index, timestamp, frame = item
            started = time.perf_counter()
            panel = cv2.LUT(frame, brightness_lut)
            if index >= anchor_frame:
                if match_mode == "two_tone":
                    labels = camera_two_tone(frame)
                    camera_edges = cv2.Canny(labels, 50, 150)
                else:
                    gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
                    camera_edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 35, 95)
                edge_distance = cv2.distanceTransform(255-camera_edges,
                                                       cv2.DIST_L2, 3)
            results = []
            for side in range(2):
                raw_imu = rotations[side][index]
                if index < anchor_frame:
                    template_id, roll_deg, view_error = banks[side].nearest(raw_imu, 1)[0]
                    results.append(("WAIT_ANCHOR", None, None,
                        Rotation.from_matrix(raw_imu).as_rotvec(), template_id,
                        roll_deg, None, None, None, view_error, None,
                        np.full(3, np.nan), None, None, None, None))
                    continue
                orientation = anchors[side].predict(raw_imu)
                candidate = None
                contours = []
                if (index-anchor_frame) % vision_every_n == 0:
                    contours = color_candidates(frame, side,
                        combine_fragments=getattr(banks[side], 'mesh', None) is not None)
                    if previous[side] is not None:
                        centre = cv2.projectPoints(np.zeros((1, 3)),
                            previous[side][:3], previous[side][3:], K, DIST)[0].ravel()
                        contours.sort(key=lambda c: np.linalg.norm(
                            np.mean(c.reshape(-1, 2), axis=0) - centre))
                    else:
                        contours.sort(key=cv2.contourArea, reverse=True)
                    for contour in contours[:2]:
                        fit = fit_color_template(contour, banks[side], raw_imu,
                                                 K, DIST, panel, edge_distance,
                                                 previous=previous[side],
                                                 adaptive_color=adaptive_color,
                                                 match_mode=match_mode)
                        if fit is None:
                            continue
                        pose, template_id, score, support, view_error, roll_deg, coverage = fit
                        if score > 8 or support < .8:
                            continue
                        rank = score-support+(2*(1-coverage) if adaptive_color else 0)
                        previous_rank = (np.inf if candidate is None else
                            candidate[2]-candidate[3]+(2*(1-candidate[6])
                            if adaptive_color else 0))
                        if rank < previous_rank:
                            candidate = (pose, template_id, score, support,
                                         view_error, roll_deg, coverage)
                measured = candidate[0][3:] if candidate is not None else None
                predicted = None
                if fusion == "ekf":
                    ekf = ekfs[side]
                    ekf.predict(timestamp, accelerations[side][index])
                    predicted = ekf.position
                    ray_ok = depth_ok = False
                    reacquired = False
                    if candidate is not None:
                        # The CAD fitter obtains XYZ from an image ray and a
                        # weak monocular scale estimate. Treat them separately.
                        quality = (np.clip((candidate[2]/8 + 1-candidate[3] +
                                            1-candidate[6])/3, 0., 1.) if adaptive_color
                                   else np.clip((candidate[2]/8 + 1-candidate[3])/2,
                                                0., 1.))
                        sigma_px = 14. + 16.*quality + (12.*(1-candidate[6])
                                                        if adaptive_color else 0.)
                        ray_ok = ekf.update_ray(timestamp,
                            measured[:2]/measured[2], sigma_px,
                            focal_px=(K[0, 0]+K[1, 1])/2)
                        if (not ray_ok and candidate[3] >= .8 and
                                (not adaptive_color or candidate[6] >= .2) and
                                candidate[2] < 5.):
                            reacquired = ekf.reacquire_ray(timestamp,
                                measured[:2]/measured[2])
                        depth_tolerance = (.15 if candidate[6] >= .5 and
                                           candidate[2] <= 6. else .025)
                        if (ray_ok and candidate[3] >= .8 and candidate[6] >= .5 and
                                candidate[2] <= 6. and
                                abs(measured[2]-ekf.position[2]) <= depth_tolerance):
                            depth_ok = ekf.update_depth(timestamp, measured[2],
                                sigma_m=.06+.04*quality)
                    position = ekf.position
                    status = ("REINIT_2D" if reacquired else
                              ekf.status(timestamp, ray_ok, depth_ok))
                else:
                    position, status = filters[side].step(timestamp,
                        accelerations[side][index], measured,
                        reacquire_allowed=candidate is not None and
                        candidate[3] >= .65,
                        depth_allowed=candidate is None or
                        (candidate[3] >= .8 and
                         (not adaptive_color or candidate[6] >= .5)))
                if candidate is not None and status in ("VISION", "XY_ONLY", "REINIT_2D"):
                    pose, template_id, score, support, view_error, roll_deg, coverage = candidate
                    rvec = pose[:3]
                    previous[side] = pose
                    if support >= .9 and score < 4 and status != "REINIT_2D":
                        anchors[side].update(timestamp, raw_imu,
                                             Rotation.from_rotvec(rvec).as_matrix())
                else:
                    template_id, roll_deg, view_error = banks[side].nearest(orientation, 1)[0]
                    if getattr(banks[side], 'mesh', None) is not None:
                        template_id, roll_deg = -1, 0.
                        view_error = float(np.rad2deg((Rotation.from_matrix(orientation) *
                                                       Rotation.from_matrix(raw_imu).inv()).magnitude()))
                    score = support = coverage = None
                    rvec = Rotation.from_matrix(orientation).as_rotvec()
                    if position is not None and contours:
                        # A small visible shell patch can still constrain the
                        # image-plane position when CAD edge scoring fails.
                        contour = contours[0]
                        min_fallback_area = 600 if side == 0 else 1200
                        if cv2.contourArea(contour) >= min_fallback_area:
                            pose = np.r_[rvec, position]
                            center = cv2.projectPoints(np.zeros((1, 3)),
                                rvec, position, K, DIST)[0].ravel()
                            hull = (pose_hull(banks[side].mesh, pose, K, DIST)
                                    if getattr(banks[side], 'mesh', None) is not None else
                                    projected_template_hull(banks[side], template_id,
                                                            roll_deg, center, position[2]))
                            aligned, shift_px = align_pose_xy_to_color(
                                pose, hull, contour, K, DIST)
                            exact = getattr(banks[side], 'mesh', None) is not None
                            if exact:
                                alignment = align_exact_pose_xy_to_color(
                                    banks[side].mesh, pose, contour, K, DIST)
                                aligned, shift_px = (alignment if alignment is not None
                                                     else (pose, 0.))
                            if shift_px > 0 and (exact or shift_px <= 100):
                                if fusion == "ekf":
                                    ray_ok = shift_px <= 100 and ekfs[side].update_ray(timestamp,
                                        aligned[3:5]/aligned[5], 18.,
                                        focal_px=(K[0, 0]+K[1, 1])/2)
                                    if ray_ok:
                                        position = ekfs[side].position
                                        status = "COLOR_ONLY"
                                    elif (exact and len(contours) == 1 and
                                          timestamp-ekfs[side].last_visual_s > .25 and
                                          ekfs[side].reacquire_ray(timestamp,
                                              aligned[3:5]/aligned[5])):
                                        position = ekfs[side].position
                                        status = "COLOR_REINIT"
                                else:
                                    if shift_px <= 100:
                                        position = filters[side].correct_xy_from_color(
                                            timestamp, aligned[3:5])
                                        status = "COLOR_ONLY"
                    if position is not None:
                        previous[side] = np.r_[rvec, position]
                if fusion == "ekf" and position is not None:
                    # Search at the fused state, not a rejected CAD candidate.
                    previous[side] = np.r_[rvec, position]
                raw_position = None if position is None else position.copy()
                if smooth_positions:
                    position = smoothers[side].step(timestamp, position)
                uncertainty_mm = (ekfs[side].position_std_mm if fusion == "ekf"
                                  else np.full(3, np.nan))
                innovation_nis = (ekfs[side].last_nis if fusion == "ekf"
                                  else None)
                results.append((status, position, raw_position, rvec, template_id, roll_deg,
                                score, support, coverage, view_error,
                                anchors[side].last_update_s,
                                uncertainty_mm, innovation_nis, measured, predicted,
                                timestamp-ekfs[side].last_depth_s if fusion == 'ekf' else None))
            result = (index, timestamp, panel, results,
                      (time.perf_counter()-started)*1000)
            while not stop.is_set():
                try:
                    outputs.put(result, timeout=.1)
                    break
                except Full:
                    pass
    except BaseException as error:
        if not stop.is_set():
            outputs.put(error)
    finally:
        if not stop.is_set():
            outputs.put(None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording-stem", type=Path, default=STEM,
                        help="Input path without .avi, .imu.csv or .frames.csv")
    parser.add_argument("--vision-every-n", type=int, default=3)
    parser.add_argument("--fusion", choices=("ekf", "legacy"), default="ekf",
                        help="Translation estimator; EKF is the default")
    parser.add_argument("--adaptive-color", action="store_true",
                        help="Experimental color score scaled by visible shell area")
    parser.add_argument("--match-mode", choices=("color", "two_tone"),
                        default="color", help="Camera/template edge representation")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--position-smoothing", action="store_true",
                        help="Smooth output XYZ without changing the matcher state")
    parser.add_argument("--max-smoothing-lag-mm", type=float, default=12.,
                        help="Maximum allowed output distance from raw XYZ")
    parser.add_argument("--show", action="store_true", help="Display the recorded test live")
    parser.add_argument("--brightness-gain", type=float, default=2.,
                        help="Display and color-template brightness: 1=off, 2=default, 5=old")
    parser.add_argument("--pose-mode", choices=("exact", "legacy"), default="exact",
                        help="Exact perspective CAD fitting, or old 2D template approximation")
    parser.add_argument("--imu-clock", choices=("packet", "arrival"), default="packet",
                        help="Offline counter-clock reconstruction, or old arrival timestamps")
    args = parser.parse_args()
    if args.vision_every_n < 1:
        parser.error("--vision-every-n must be >= 1")
    if not 1 <= args.max_smoothing_lag_mm <= 100:
        parser.error("--max-smoothing-lag-mm must be between 1 and 100")
    if not 1 <= args.brightness_gain <= 5:
        parser.error("--brightness-gain must be between 1 and 5")
    stem = args.recording_stem
    output_base = stem.with_name(stem.name + "-color-templates")
    output = output_base.with_name(output_base.name + f"-n{args.vision_every_n}" +
                              ("-exact" if args.pose_mode == "exact" else "") +
                              ("-ekf" if args.fusion == "ekf" else "") +
                              ("-area" if args.adaptive_color else "") +
                              ("-twotone" if args.match_mode == "two_tone" else "") +
                              ("-packet-clock" if args.imu_clock == "packet" else "") +
                              ("-smooth" if args.position_smoothing else "") +
                              (f"-first{args.max_frames}" if args.max_frames else ""))
    times = np.loadtxt(str(stem) + ".frames.csv", delimiter=",", skiprows=1)[:, 1]
    if args.max_frames:
        times = times[:args.max_frames]
    rotations, accelerations, initial_poses, anchor_frame = prepare_imu(times, stem, args.imu_clock)
    banks = []
    for side in ("left", "right"):
        bank = ColorTemplateBank.load(f"models/{side}_color_templates.npz")
        if args.pose_mode == "exact":
            bank.mesh = load_shaded_mesh("models/switch.glb", side)
        banks.append(bank)
    capture = cv2.VideoCapture(str(stem) + ".avi")
    width, height = int(capture.get(3)), int(capture.get(4))
    fps = capture.get(cv2.CAP_PROP_FPS)
    writer = cv2.VideoWriter(str(output) + ".mp4",
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not capture.isOpened() or not writer.isOpened():
        raise RuntimeError("Cannot open input or output video")
    inputs, outputs = Queue(maxsize=2), Queue(maxsize=2)
    stop = threading.Event()
    def read_frames():
        try:
            for index, timestamp in enumerate(times):
                if stop.is_set():
                    break
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"Video ended at frame {index}")
                while not stop.is_set():
                    try:
                        inputs.put((index, timestamp, frame), timeout=.1)
                        break
                    except Full:
                        pass
        finally:
            if not stop.is_set():
                inputs.put(None)
    reader = threading.Thread(target=read_frames, daemon=True)
    worker = threading.Thread(target=pose_worker,
        args=(inputs, outputs, stop, banks, rotations, accelerations,
              initial_poses, args.vision_every_n,
              args.position_smoothing, args.max_smoothing_lag_mm,
              args.fusion, args.adaptive_color, args.match_mode,
              anchor_frame, float(times[anchor_frame]),
              args.brightness_gain), daemon=True)
    processing_start = time.perf_counter()
    processed_frames = 0
    reader.start()
    worker.start()
    with open(str(output) + ".csv", "w", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["frame", "time_s", "side", "status", "template_id",
                      "roll_deg", "color_score", "color_support", "color_area_fraction",
                      "view_error_deg", "rx", "ry", "rz",
                      "x", "y", "z", "raw_x", "raw_y", "raw_z",
                      "vision_x", "vision_y", "vision_z", "predicted_x", "predicted_y", "predicted_z",
                      "depth_age_s",
                      "sigma_x_mm", "sigma_y_mm", "sigma_z_mm", "innovation_nis",
                      "anchor_age_s", "pose_ms",
                      "draw_ms", "video_write_ms"])
        while True:
            item = outputs.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            index, timestamp, panel, results, pose_ms = item
            draw_start = time.perf_counter()
            rows_to_log = []
            mode = " + smooth" if args.position_smoothing else ""
            cv2.putText(panel, f"CAD + {args.fusion.upper()}{mode} / {args.match_mode} edges / image every {args.vision_every_n} frames",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
            for side, (status, position, raw_position, rvec, template_id, roll_deg, score, support, coverage,
                       view_error, anchor_time, uncertainty_mm, innovation_nis,
                       visual_position, predicted_position, depth_age) in enumerate(results):
                if position is not None:
                    mask = draw_color_template(panel, banks[side], template_id,
                                               roll_deg, np.r_[rvec, position],
                                               K, DIST,
                                               render_mode=args.match_mode)
                    if status == "IMU_LOST" and np.any(mask):
                        panel[mask] = cv2.addWeighted(panel[mask], .35,
                            np.tile(np.array([[60, 60, 255]], np.uint8),
                                    (int(mask.sum()), 1)), .65, 0)
                    axes = cv2.projectPoints(np.vstack((np.zeros(3), np.eye(3)*.035)),
                                             rvec, position, K, DIST)[0].reshape(-1, 2).astype(int)
                    for endpoint, axis_color in zip(axes[1:],
                            ((0, 0, 255), (0, 255, 0), (255, 80, 0))):
                        cv2.arrowedLine(panel, axes[0], endpoint, axis_color, 2)
                label = (f'{"LR"[side]} {status} CAD / IMU delta {view_error:.1f} deg'
                         if args.pose_mode == "exact" else
                         f'{"LR"[side]} {status} template {template_id}')
                cv2.putText(panel, label, (width-470, 47+side*55),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
                if position is not None:
                    cv2.putText(panel, f"XYZ {position[0]:+.3f} {position[1]:+.3f} {position[2]:+.3f}m",
                                (width-470, 69+side*55),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
                    if depth_age is not None and depth_age > .25:
                        cv2.putText(panel, 'Z HOLD', (width-90, 69+side*55),
                                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 190, 255), 1)
                rows_to_log.append([index, timestamp, "LR"[side], status, template_id,
                                    roll_deg,
                                    score if score is not None else "",
                                    support if support is not None else "",
                                    coverage if coverage is not None else "",
                                    view_error if view_error is not None else "",
                                    *(rvec if position is not None else ["", "", ""]),
                                    *(position if position is not None else ["", "", ""]),
                                    *(raw_position if raw_position is not None else ["", "", ""]),
                                    *(visual_position if visual_position is not None else ["", "", ""]),
                                    *(predicted_position if predicted_position is not None else ["", "", ""]),
                                    depth_age if depth_age is not None else "",
                                    *(uncertainty_mm if args.fusion == "ekf" else ["", "", ""]),
                                    innovation_nis if innovation_nis is not None else "",
                                    timestamp-anchor_time if anchor_time is not None else "",
                                    pose_ms])
            draw_ms = (time.perf_counter()-draw_start)*1000
            write_start = time.perf_counter()
            writer.write(panel)
            write_ms = (time.perf_counter()-write_start)*1000
            for row_values in rows_to_log:
                log.writerow([*row_values, draw_ms, write_ms])
            if args.show:
                cv2.imshow("Visible edge Joy-Con tracker", panel)
                if cv2.waitKey(1) & 255 == ord("q"):
                    stop.set()
                    break
            if (index+1) % 75 == 0:
                print(index+1, f"pose {pose_ms:.1f}ms", flush=True)
            processed_frames += 1
    reader.join(timeout=5)
    worker.join(timeout=5)
    capture.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()
    processing_elapsed_s = time.perf_counter()-processing_start
    metrics = {"frames": processed_frames,
               "anchor_frame": anchor_frame,
               "anchor_time_s": float(times[anchor_frame]),
               "fusion": args.fusion,
               "adaptive_color": args.adaptive_color,
               "brightness_gain": args.brightness_gain,
               "pose_mode": args.pose_mode,
               "imu_clock": args.imu_clock,
               "match_mode": args.match_mode,
               "vision_every_n": args.vision_every_n,
               "position_smoothing": args.position_smoothing,
               "max_smoothing_lag_mm": args.max_smoothing_lag_mm,
               "source_duration_s": float(times[min(processed_frames, len(times))-1]-times[0])
               if processed_frames else 0.,
               "processing_elapsed_s": processing_elapsed_s,
               "video_fps": fps}
    Path(str(output) + ".metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    print(metrics)
    print(output)


if __name__ == "__main__":
    main()
