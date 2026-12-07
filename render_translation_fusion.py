"""Render short-term IMU translation prediction over the recorded camera video."""

import csv
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from optical_only import K, DIST, MESHES, outline
from tracker.imu_orientation import (acceleration_at_frames, orientation_at_frames,
                                     cad_front_anchor, FRONT_CAD_FRAME_CHANGE)
from tracker.translation_filter import TranslationFilter


STEM = Path("recordings/joycon-test-20261207-005722")
INPUT = STEM.with_name(STEM.name + "-shaded-fixed100.csv")
OUTPUT = STEM.with_name(STEM.name + "-shaded-fixed100-fused")
POSITION_RADIUS_M = .100
DEPTH_INNOVATION_M = .025


def main():
    times = np.loadtxt(str(STEM) + ".frames.csv", delimiter=",", skiprows=1)[:, 1]
    with INPUT.open(newline="") as stream:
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
    writer = cv2.VideoWriter(str(OUTPUT) + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                             capture.get(5), (width, height))
    if not capture.isOpened() or not writer.isOpened():
        raise RuntimeError("Cannot open input or output video")
    filters = [TranslationFilter(min_radius_m=POSITION_RADIUS_M,
                                 max_radius_m=POSITION_RADIUS_M,
                                 max_depth_innovation_m=DEPTH_INNOVATION_M,
                                 center_accel_scale=.3) for _ in range(2)]
    last_match_times = [None, None]
    counts = {side: {status: 0 for status in ("VISION", "XY_ONLY", "REINIT_2D",
                                          "PRED", "LOST")} for side in "LR"}
    with open(str(OUTPUT) + ".csv", "w", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["frame", "time_s", "side", "status", "roi_radius_mm",
                      "x", "y", "z", "raw_x", "raw_y", "raw_z"])
        for index, time_s in enumerate(times):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Video ended at frame {index}")
            panel = cv2.LUT(frame, np.uint8(255*5*np.arange(256.)/(255+4*np.arange(256.))))
            cv2.putText(panel, "IMU rotation 5 deg / XY gate fixed 100 mm / Z gate 25 mm",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
            for side_index, letter in enumerate("LR"):
                row = rows[(index, letter)]
                has_visual = row["status"] == "FIT"
                raw = np.array([float(row[k]) for k in "xyz"]) if has_visual else None
                if last_match_times[side_index] is not None and time_s - last_match_times[side_index] <= .35:
                    radius_mm = 1000 * POSITION_RADIUS_M
                else:
                    radius_mm = None
                position, status = filters[side_index].step(
                    time_s, accelerations[side_index][index], raw,
                    reacquire_allowed=has_visual and float(row["iou"]) >= .65)
                if has_visual:
                    last_match_times[side_index] = time_s
                counts[letter][status] += 1
                raw_values = list(raw) if raw is not None else ["", "", ""]
                log.writerow([index, time_s, letter, status,
                              round(float(radius_mm), 1) if radius_mm is not None else "",
                              *(position if position is not None else ["", "", ""]),
                              *raw_values])
                radius_label = f"ROI {radius_mm:.0f}mm" if radius_mm is not None else "ROI full"
                depth_label = (f"Z {position[2]:.2f}m / raw {raw[2]:.2f}m"
                               if position is not None and raw is not None else
                               f"Z {position[2]:.2f}m" if position is not None else "Z --")
                cv2.putText(panel, f"{letter}: {status}  {radius_label}  {depth_label}",
                            (width - 650, 48 + side_index*42),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
                if position is None:
                    continue
                # Display the current IMU-constrained orientation even during a
                # brief optical loss; position is marked PRED, not a visual fit.
                if has_visual and status in ("VISION", "XY_ONLY", "REINIT_2D"):
                    rvec = np.array([float(row[k]) for k in ("rx", "ry", "rz")])
                else:
                    rvec = Rotation.from_matrix(rotations[side_index][index]).as_rotvec()
                pose = np.r_[rvec, position]
                projected = outline(MESHES[side_index], pose).astype(np.int32)
                color = (255, 255, 0) if status == "VISION" else (0, 165, 255)
                cv2.polylines(panel, [projected], True, color, 2)
                axes = cv2.projectPoints(np.vstack((np.zeros(3), np.eye(3)*.035)),
                                         rvec, position, K, DIST)[0].reshape(-1, 2).astype(int)
                for endpoint, axis_color in zip(axes[1:], ((0, 0, 255), (0, 255, 0), (255, 80, 0))):
                    cv2.arrowedLine(panel, axes[0], endpoint, axis_color, 3)
            writer.write(panel)
    capture.release()
    writer.release()
    print(counts)


if __name__ == "__main__":
    main()
