"""Side-by-side camera and shaded CAD preview at a front-facing recording frame."""

import csv

import cv2
import numpy as np

from optical_only import K, DIST, MESHES, outline
from tracker.shaded_render import load_shaded_mesh, render_shaded


STEM = "recordings/joycon-test-20261207-005722"
FRAME = 45


def main():
    rows = {(int(row["frame"]), row["side"]): row for row in
            csv.DictReader(open(STEM + "-shaded-match.csv", newline=""))}
    capture = cv2.VideoCapture(STEM + ".avi")
    capture.set(cv2.CAP_PROP_POS_FRAMES, FRAME)
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError("Missing recording frame")
    frame = cv2.LUT(frame, np.uint8(255*5*np.arange(256.)/(255+4*np.arange(256.))))
    panels = []
    for side_index, (side, letter) in enumerate((("left", "L"), ("right", "R"))):
        row = rows[FRAME, letter]
        pose = np.array([float(row[k]) for k in ("rx", "ry", "rz", "x", "y", "z")])
        x, y, w, h = cv2.boundingRect(outline(MESHES[side_index], pose))
        x0, y0 = max(0, x-30), max(0, y-30)
        region = (x0, y0, w+60, h+60)
        actual = frame[y0:y0+region[3], x0:x0+region[2]].copy()
        mesh = load_shaded_mesh("models/switch.glb", side)
        shaded, mask = render_shaded(mesh, pose[:3], pose[3:], K, DIST, region)
        blended = actual.copy()
        blend = cv2.addWeighted(actual, .5, shaded, .5, 0)
        blended[mask > 0] = blend[mask > 0]
        items = []
        for label, image in ((f"{letter} camera", actual),
                             (f"{letter} CAD shaded", shaded),
                             (f"{letter} overlay", blended)):
            resized = cv2.resize(image, (210, 320))
            cv2.putText(resized, label, (5, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, (255, 255, 255), 2)
            items.append(resized)
        panels.append(np.hstack(items))
    cv2.imwrite("recordings/shaded-fit-preview.jpg", np.vstack(panels))


if __name__ == "__main__":
    main()
