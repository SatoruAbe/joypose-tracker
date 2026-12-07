"""Add per-side CAD silhouette fit rates to an existing optical-only video."""

from collections import deque
import csv
from pathlib import Path

import cv2


STEM = Path("recordings/joycon-test-20261207-005722")
SOURCE = STEM.with_name(STEM.name + "-optical-only.mp4")
DATA = STEM.with_name(STEM.name + "-optical-only.csv")
OUTPUT = STEM.with_name(STEM.name + "-optical-only-rates.mp4")


def load_fits(path):
    by_frame = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            frame = int(row["frame"])
            by_frame.setdefault(frame, {})[row["side"]] = row
    return by_frame


def main():
    fits = load_fits(DATA)
    capture = cv2.VideoCapture(str(SOURCE))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {SOURCE}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(OUTPUT), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot write {OUTPUT}")
    window = max(1, round(fps))
    recent = {side: deque(maxlen=window) for side in "LR"}
    totals = {side: 0 for side in "LR"}
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        overlay = frame.copy()
        cv2.rectangle(overlay, (width - 480, 8), (width - 8, 144), (20, 20, 20), -1)
        cv2.addWeighted(overlay, .72, frame, .28, 0, frame)
        cv2.putText(frame, "CAD silhouette fit rate (IoU >= 0.50)",
                    (width - 466, 35), cv2.FONT_HERSHEY_SIMPLEX, .62, (255, 255, 255), 2)
        for index, side in enumerate("LR"):
            row = fits.get(frame_index, {}).get(side)
            if row is None:
                raise RuntimeError(f"Missing CSV result: frame {frame_index}, {side}")
            accepted = row["status"] == "FIT"
            recent[side].append(int(accepted))
            totals[side] += int(accepted)
            current = "FIT" if accepted else "LOST"
            iou = f' IoU {float(row["iou"]):.2f}' if accepted else ""
            label = (f"{side} {current}{iou}  |  last 1s "
                     f"{sum(recent[side])/len(recent[side]):.0%}  "
                     f"total {totals[side]/(frame_index+1):.0%}")
            color = (140, 220, 255) if side == "L" else (245, 180, 245)
            cv2.putText(frame, label, (width - 466, 75 + index*50),
                        cv2.FONT_HERSHEY_SIMPLEX, .58, color, 2)
        writer.write(frame)
        frame_index += 1
    capture.release()
    writer.release()
    if frame_index != len(fits):
        raise RuntimeError(f"Video/CSV frame mismatch: {frame_index} vs {len(fits)}")
    print(f"{OUTPUT}: {frame_index} frames, L={totals['L']}, R={totals['R']}")


if __name__ == "__main__":
    main()
