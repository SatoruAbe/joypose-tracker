"""Render camera/IMU fusion, including low-confidence inertial-only output."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from optical_only import K, DIST, MESHES, outline
from tracker.imu_orientation import (acceleration_at_frames, orientation_at_frames,
                                     cad_front_anchor, FRONT_CAD_FRAME_CHANGE)
from tracker.translation_filter import TranslationFilter
from tracker.orientation_anchor import VisualOrientationAnchor
from tracker.color_constraint import (purple_region, align_pose_xy_to_color,
                                      box_center, projection_contains_color)


STEM = Path("recordings/joycon-test-20261207-005722")
INPUT = STEM.with_name(STEM.name + "-shaded-occlusion.csv")
OUTPUT = STEM.with_name(STEM.name + "-shaded-imu-continuous-fused")
POSITION_RADIUS_M = .100
DEPTH_INNOVATION_M = .025


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate-loss", nargs=2, type=float, metavar=("START_S", "END_S"),
                        help="Ignore optical measurements in this interval for validation")
    parser.add_argument("--vision-every-n", type=int, default=1,
                        help="Use the corresponding sparse optical matcher output")
    args = parser.parse_args()
    if args.vision_every_n < 1:
        parser.error("--vision-every-n must be >= 1")
    if args.simulate_loss and not 0 <= args.simulate_loss[0] < args.simulate_loss[1]:
        parser.error("--simulate-loss requires 0 <= START_S < END_S")
    suffix = f"-vision-n{args.vision_every_n}" if args.vision_every_n > 1 else ""
    input_path = INPUT.with_name(INPUT.stem + suffix + INPUT.suffix)
    output = OUTPUT.with_name(OUTPUT.name + suffix +
                              ("-sim-loss" if args.simulate_loss else ""))
    times = np.loadtxt(str(STEM) + ".frames.csv", delimiter=",", skiprows=1)[:, 1]
    with input_path.open(newline="") as stream:
        rows = {(int(r["frame"]), r["side"]): r for r in csv.DictReader(stream)}
    with (STEM.with_name(STEM.name + "-optical-only.csv")).open(newline="") as stream:
        anchor_rows = {(int(r["frame"]), r["side"]): r for r in csv.DictReader(stream)}
    accelerations = []
    rotations = []
    for side, letter in (("left", "L"), ("right", "R")):
        anchor = anchor_rows[(0, letter)]
        rotation = cad_front_anchor(Rotation.from_rotvec(
            [float(anchor[k]) for k in ("rx", "ry", "rz")]).as_matrix())
        orientations = orientation_at_frames(str(STEM) + ".imu.csv", times, side, rotation,
                                             body_frame_rotation=FRONT_CAD_FRAME_CHANGE)
        rotations.append(orientations)
        accelerations.append(acceleration_at_frames(str(STEM) + ".imu.csv", times, side,
                                                    orientations,
                                                    body_frame_rotation=FRONT_CAD_FRAME_CHANGE))

    capture = cv2.VideoCapture(str(STEM) + ".avi")
    width, height = int(capture.get(3)), int(capture.get(4))
    writer = cv2.VideoWriter(str(output) + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                             capture.get(5), (width, height))
    if not capture.isOpened() or not writer.isOpened():
        raise RuntimeError("Cannot open input or output video")
    filters = [TranslationFilter(min_radius_m=POSITION_RADIUS_M,
                                 max_radius_m=POSITION_RADIUS_M,
                                 max_depth_innovation_m=DEPTH_INNOVATION_M,
                                 center_accel_scale=.3,
                                 continuous_output=True) for _ in range(2)]
    orientation_anchors = [VisualOrientationAnchor() for _ in range(2)]
    last_match_times = [None, None]
    last_purple_center = None
    counts = {side: {status: 0 for status in ("VISION", "XY_ONLY", "REINIT_2D",
                                          "PRED", "LOST", "IMU_LOST", "COLOR_2D",
                                          "COLOR_UNCERTAIN", "OCCLUDED")} for side in "LR"}
    with open(str(output) + ".csv", "w", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["frame", "time_s", "side", "status", "roi_radius_mm",
                      "x", "y", "z", "rx", "ry", "rz",
                      "raw_x", "raw_y", "raw_z",
                      "color_containment_shift_px", "center_offset_after_px",
                      "color_inside_model", "visible_area_ratio", "visual_age_s",
                      "orientation_anchor_update", "orientation_residual_deg",
                      "orientation_anchor_age_s"])
        for index, time_s in enumerate(times):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Video ended at frame {index}")
            panel = cv2.LUT(frame, np.uint8(255*5*np.arange(256.)/(255+4*np.arange(256.))))
            cv2.putText(panel, f"IMU / visual every {args.vision_every_n} frame(s) / XY 100 mm / Z 25 mm",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
            simulated_loss = bool(args.simulate_loss and
                                  args.simulate_loss[0] <= time_s < args.simulate_loss[1])
            if simulated_loss:
                cv2.putText(panel, "SIMULATED OPTICAL LOSS", (12, 58),
                            cv2.FONT_HERSHEY_SIMPLEX, .75, (0, 80, 255), 2)
            for side_index, letter in enumerate("LR"):
                row = rows[(index, letter)]
                has_visual = row["status"] == "FIT" and not simulated_loss
                raw = np.array([float(row[k]) for k in "xyz"]) if has_visual else None
                previous_depth = (filters[side_index].position[2]
                                  if filters[side_index].position is not None else None)
                if last_match_times[side_index] is not None and time_s - last_match_times[side_index] <= .35:
                    radius_mm = 1000 * POSITION_RADIUS_M
                else:
                    radius_mm = None
                position, status = filters[side_index].step(
                    time_s, accelerations[side_index][index], raw,
                    reacquire_allowed=has_visual and float(row["iou"]) >= .65)
                if has_visual:
                    last_match_times[side_index] = time_s
                visual_status = status
                imu_rotation = rotations[side_index][index]
                if has_visual and visual_status in ("VISION", "XY_ONLY", "REINIT_2D"):
                    rvec = np.array([float(row[k]) for k in ("rx", "ry", "rz")])
                else:
                    rvec = Rotation.from_matrix(
                        orientation_anchors[side_index].predict(imu_rotation)).as_rotvec()

                color_contour = (purple_region(panel, last_purple_center)
                                 if side_index == 0 and not simulated_loss
                                 and index % args.vision_every_n == 0 else None)
                color_error = ""
                color_error_after = ""
                within_color = ""
                visible_area_ratio = ""
                projected = None
                if side_index == 0 and color_contour is not None and filters[0].position is not None:
                    last_purple_center = box_center(color_contour)
                    if position is None:
                        position = filters[0].position.copy()
                    pose = np.r_[rvec, position]
                    projected = outline(MESHES[0], pose)
                    pose, color_error = align_pose_xy_to_color(
                        pose, projected, color_contour, K, DIST)
                    position = filters[0].correct_xy_from_color(time_s, pose[3:5])
                    projected = outline(MESHES[0], np.r_[rvec, position])
                    within_color = projection_contains_color(projected, color_contour)
                    visible_area_ratio = (cv2.contourArea(color_contour) /
                                          max(cv2.contourArea(projected.astype(np.float32)), 1))
                    depth_reverted = False
                    if ((not within_color or visible_area_ratio < .55) and
                            visual_status == "VISION" and previous_depth is not None):
                        # Partial visibility cannot validate a new depth.
                        filters[0].position[2] = previous_depth
                        filters[0].velocity[2] = 0
                        position = filters[0].position.copy()
                        projected = outline(MESHES[0], np.r_[rvec, position])
                        pose, _ = align_pose_xy_to_color(
                            np.r_[rvec, position], projected, color_contour, K, DIST)
                        position = filters[0].correct_xy_from_color(time_s, pose[3:5])
                        projected = outline(MESHES[0], np.r_[rvec, position])
                        within_color = projection_contains_color(projected, color_contour)
                        visible_area_ratio = (cv2.contourArea(color_contour) /
                                              max(cv2.contourArea(projected.astype(np.float32)), 1))
                        depth_reverted = True
                    color_error_after = float(np.linalg.norm(
                        box_center(projected) - box_center(color_contour)))
                    if not within_color or visual_status in ("PRED", "LOST", "IMU_LOST", "REINIT_2D"):
                        status = "COLOR_2D"
                    elif visible_area_ratio < .55:
                        status = "OCCLUDED"
                    elif depth_reverted:
                        status = "XY_ONLY"
                    cv2.drawContours(panel, [color_contour], -1, (255, 0, 255), 2)
                elif side_index == 0 and position is not None and has_visual:
                    status = "COLOR_UNCERTAIN"
                anchor_updated = False
                anchor_residual = ""
                reliable_visual = (has_visual and status in ("VISION", "XY_ONLY")
                                   and float(row["iou"]) >= .8
                                   and (side_index == 1 or
                                        (within_color and visible_area_ratio >= .55)))
                if reliable_visual:
                    anchor_updated, anchor_residual = orientation_anchors[side_index].update(
                        time_s, imu_rotation, Rotation.from_rotvec(rvec).as_matrix())
                counts[letter][status] += 1
                raw_values = list(raw) if raw is not None else ["", "", ""]
                log.writerow([index, time_s, letter, status,
                              round(float(radius_mm), 1) if radius_mm is not None else "",
                              *(position if position is not None else ["", "", ""]),
                              *(rvec if position is not None else ["", "", ""]),
                              *raw_values, color_error, color_error_after, within_color,
                              visible_area_ratio,
                              round(time_s - filters[side_index].last_visual_time, 3)
                              if filters[side_index].last_visual_time is not None else "",
                              anchor_updated, anchor_residual,
                              round(time_s - orientation_anchors[side_index].last_update_s, 3)
                              if orientation_anchors[side_index].last_update_s is not None else ""])
                radius_label = f"ROI {radius_mm:.0f}mm" if radius_mm is not None else "ROI full"
                depth_label = (f"Z {position[2]:.2f}m / raw {raw[2]:.2f}m"
                               if position is not None and raw is not None else
                               f"Z {position[2]:.2f}m" if position is not None else "Z --")
                cv2.putText(panel, f"{letter}: {status}  {radius_label}  {depth_label}",
                            (width - 650, 48 + side_index*42),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
                if position is not None:
                    cv2.putText(panel, f"XYZ {position[0]:+.3f} {position[1]:+.3f} {position[2]:+.3f} m",
                                (width - 650, 67 + side_index*42),
                                cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
                if position is None:
                    continue
                if projected is None:
                    projected = outline(MESHES[side_index], np.r_[rvec, position])
                lost = status == "IMU_LOST"
                color = ((80, 80, 255) if lost else (255, 255, 0)
                         if status == "VISION" else (0, 165, 255))
                polygon = projected.astype(np.int32)
                if lost:
                    tint = panel.copy()
                    cv2.fillPoly(tint, [polygon], (20, 20, 180))
                    cv2.addWeighted(tint, .22, panel, .78, 0, panel)
                cv2.polylines(panel, [polygon], True, color, 2)
                axes = cv2.projectPoints(np.vstack((np.zeros(3), np.eye(3)*.035)),
                                         rvec, position, K, DIST)[0].reshape(-1, 2).astype(int)
                axis_colors = (((80, 80, 210), (80, 160, 80), (180, 110, 80)) if lost
                               else ((0, 0, 255), (0, 255, 0), (255, 80, 0)))
                for endpoint, axis_color in zip(axes[1:], axis_colors):
                    cv2.arrowedLine(panel, axes[0], endpoint, axis_color, 3)
            writer.write(panel)
    capture.release()
    writer.release()
    print(counts)


if __name__ == "__main__":
    main()
