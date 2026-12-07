"""Threaded recorded Joy-Con tracker using precomputed visible CAD edges."""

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
from tracker.color_constraint import (align_pose_xy_to_color, color_search_roi,
                                      color_support, purple_candidates)
from tracker.edge_template_bank import EdgeTemplateBank, draw_segments, scoring_segments
from tracker.imu_orientation import (FRONT_CAD_FRAME_CHANGE, acceleration_at_frames,
                                     cad_front_anchor, orientation_at_frames)
from tracker.orientation_anchor import VisualOrientationAnchor
from tracker.translation_filter import TranslationFilter
from tracker.visible_edge_match import fit_visible_edges


STEM = Path("recordings/joycon-test-20261207-005722")
OUTPUT = STEM.with_name(STEM.name + "-visible-edges")


def color_candidates(frame, side):
    if side == 0:
        return purple_candidates(frame)
    b, g, r = cv2.split(cv2.blur(frame, (9, 9)).astype(np.int16))
    mask = ((g-b > 17) & (r-b > 27) & (r-g > 7)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    return [c for c in cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)[0]
            if cv2.contourArea(c) > 200 and min(cv2.boundingRect(c)[2:]) >= 8]


def contour_iou(contour, projected):
    if len(projected) < 3:
        return 0.
    model = cv2.convexHull(projected.astype(np.float32))
    observed = cv2.convexHull(contour.astype(np.float32))
    intersection = cv2.intersectConvexConvex(model, observed)[0]
    union = cv2.contourArea(model) + cv2.contourArea(observed) - intersection
    return float(intersection/max(union, 1))


def prepare_imu(times):
    with (STEM.with_name(STEM.name + "-optical-only.csv")).open(newline="") as stream:
        anchors = {(int(r["frame"]), r["side"]): r for r in csv.DictReader(stream)}
    rotations, accelerations = [], []
    for side, letter in (("left", "L"), ("right", "R")):
        anchor = anchors[0, letter]
        initial = cad_front_anchor(Rotation.from_rotvec(
            [float(anchor[k]) for k in ("rx", "ry", "rz")]).as_matrix())
        rotation = orientation_at_frames(str(STEM) + ".imu.csv", times, side,
                                         initial, body_frame_rotation=FRONT_CAD_FRAME_CHANGE)
        rotations.append(rotation)
        accelerations.append(acceleration_at_frames(str(STEM) + ".imu.csv", times,
                                                    side, rotation,
                                                    body_frame_rotation=FRONT_CAD_FRAME_CHANGE))
    return rotations, accelerations


def pose_worker(inputs, outputs, stop, banks, rotations, accelerations, vision_every_n):
    filters = [TranslationFilter(min_radius_m=.1, max_radius_m=.1,
                                 max_depth_innovation_m=.025,
                                 center_accel_scale=.3,
                                 continuous_output=True) for _ in range(2)]
    anchors = [VisualOrientationAnchor() for _ in range(2)]
    previous = [None, None]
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
            panel = cv2.LUT(frame, np.uint8(255*5*np.arange(256.)/(255+4*np.arange(256.))))
            results = []
            for side in range(2):
                raw_imu = rotations[side][index]
                orientation = anchors[side].predict(raw_imu)
                candidate = None
                contours = []
                if index % vision_every_n == 0:
                    contours = color_candidates(panel, side)
                    if previous[side] is not None:
                        centre = cv2.projectPoints(np.zeros((1, 3)),
                            previous[side][:3], previous[side][3:], K, DIST)[0].ravel()
                        contours.sort(key=lambda c: np.linalg.norm(
                            np.mean(c.reshape(-1, 2), axis=0) - centre))
                    else:
                        contours.sort(key=cv2.contourArea, reverse=True)
                    for contour in contours[:2]:
                        region = color_search_roi(contour, panel.shape)
                        fit = fit_visible_edges(contour, banks[side], orientation,
                                                K, DIST, panel, region,
                                                previous=previous[side])
                        if fit is None:
                            continue
                        pose, template_id, score, view_error = fit
                        lines = cv2.projectPoints(
                            scoring_segments(banks[side].edges(template_id)).reshape(-1, 3),
                            pose[:3], pose[3:], K, DIST)[0].reshape(-1, 2)
                        iou = contour_iou(contour, lines)
                        hull = cv2.convexHull(lines.astype(np.float32)).reshape(-1, 2)
                        support = color_support(hull, contour, margin_px=12)
                        partial = (cv2.contourArea(contour) >= 600 and
                                   score <= 8 and support >= .8)
                        if score > 8 or (iou < .25 and not partial):
                            continue
                        if candidate is None or score-2*iou < candidate[2]-2*candidate[3]:
                            candidate = (pose, template_id, score, iou, view_error,
                                         partial and iou < .25)
                measured = candidate[0][3:] if candidate is not None else None
                position, status = filters[side].step(timestamp,
                    accelerations[side][index], measured,
                    reacquire_allowed=candidate is not None and
                    (candidate[3] >= .65 or candidate[5]),
                    depth_allowed=candidate is None or not candidate[5])
                if candidate is not None and status in ("VISION", "XY_ONLY", "REINIT_2D"):
                    pose, template_id, score, iou, view_error, partial = candidate
                    rvec = pose[:3]
                    previous[side] = pose
                    if iou >= .8 and score < 5 and status != "REINIT_2D":
                        anchors[side].update(timestamp, raw_imu,
                                             Rotation.from_rotvec(rvec).as_matrix())
                else:
                    template_id = banks[side].nearest(orientation, 1)[0][0]
                    score = iou = view_error = None
                    rvec = Rotation.from_matrix(orientation).as_rotvec()
                    if side == 0 and position is not None and contours:
                        # A small visible shell patch can still constrain the
                        # image-plane position when CAD edge scoring fails.
                        contour = contours[0]
                        if cv2.contourArea(contour) >= 600:
                            pose = np.r_[rvec, position]
                            lines = cv2.projectPoints(
                                scoring_segments(banks[side].edges(template_id)).reshape(-1, 3),
                                rvec, position, K, DIST)[0].reshape(-1, 2)
                            hull = cv2.convexHull(lines.astype(np.float32)).reshape(-1, 2)
                            aligned, shift_px = align_pose_xy_to_color(
                                pose, hull, contour, K, DIST)
                            if 0 < shift_px <= 100:
                                position = filters[side].correct_xy_from_color(
                                    timestamp, aligned[3:5])
                                status = "COLOR_ONLY"
                    if position is not None:
                        previous[side] = np.r_[rvec, position]
                results.append((status, position, rvec, template_id,
                                score, iou, view_error,
                                anchors[side].last_update_s))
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
    parser.add_argument("--vision-every-n", type=int, default=3)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--show", action="store_true", help="Display the recorded test live")
    args = parser.parse_args()
    if args.vision_every_n < 1:
        parser.error("--vision-every-n must be >= 1")
    output = OUTPUT.with_name(OUTPUT.name + f"-n{args.vision_every_n}" +
                              (f"-first{args.max_frames}" if args.max_frames else ""))
    times = np.loadtxt(str(STEM) + ".frames.csv", delimiter=",", skiprows=1)[:, 1]
    if args.max_frames:
        times = times[:args.max_frames]
    rotations, accelerations = prepare_imu(times)
    banks = []
    for side in ("left", "right"):
        banks.append(EdgeTemplateBank.load(f"models/{side}_visible_edges.npz"))
    capture = cv2.VideoCapture(str(STEM) + ".avi")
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
              args.vision_every_n), daemon=True)
    processing_start = time.perf_counter()
    processed_frames = 0
    reader.start()
    worker.start()
    with open(str(output) + ".csv", "w", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["frame", "time_s", "side", "status", "template_id",
                      "edge_score", "iou", "view_error_deg", "rx", "ry", "rz",
                      "x", "y", "z", "anchor_age_s", "pose_ms",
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
            cv2.putText(panel, f"Visible CAD edges / image every {args.vision_every_n} frames",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
            for side, (status, position, rvec, template_id, score, iou,
                       view_error, anchor_time) in enumerate(results):
                if position is not None:
                    color = ((80, 80, 255) if status == "IMU_LOST" else
                             (255, 255, 0) if status == "VISION" else (0, 165, 255))
                    draw_segments(panel, scoring_segments(banks[side].edges(template_id)),
                                  rvec, position, K, DIST, color)
                    axes = cv2.projectPoints(np.vstack((np.zeros(3), np.eye(3)*.035)),
                                             rvec, position, K, DIST)[0].reshape(-1, 2).astype(int)
                    for endpoint, axis_color in zip(axes[1:],
                            ((0, 0, 255), (0, 255, 0), (255, 80, 0))):
                        cv2.arrowedLine(panel, axes[0], endpoint, axis_color, 2)
                label = f'{"LR"[side]} {status} template {template_id}'
                cv2.putText(panel, label, (width-470, 47+side*55),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
                if position is not None:
                    cv2.putText(panel, f"XYZ {position[0]:+.3f} {position[1]:+.3f} {position[2]:+.3f}m",
                                (width-470, 69+side*55),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
                rows_to_log.append([index, timestamp, "LR"[side], status, template_id,
                                    score if score is not None else "",
                                    iou if iou is not None else "",
                                    view_error if view_error is not None else "",
                                    *(rvec if position is not None else ["", "", ""]),
                                    *(position if position is not None else ["", "", ""]),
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
               "vision_every_n": args.vision_every_n,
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
