"""Compare front/back CAD hypotheses using shaded mesh rendering."""

import csv

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from optical_only import K, DIST, MESHES, outline
from tracker.shaded_render import load_shaded_mesh, render_shaded


STEM = "recordings/joycon-test-20261207-005722"


def edge_score(actual, rendered, mask):
    camera_edges = cv2.Canny(cv2.GaussianBlur(actual, (3, 3), 0), 35, 95)
    model_edges = cv2.Canny(rendered, 35, 95)
    distance = cv2.distanceTransform(255-camera_edges, cv2.DIST_L2, 3)
    values = distance[(model_edges > 0) & (cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0)]
    interior = cv2.erode(mask, np.ones((5, 5), np.uint8)) > 0
    reverse_distance = cv2.distanceTransform(255-model_edges, cv2.DIST_L2, 3)
    reverse = reverse_distance[(camera_edges > 0) & interior]
    if not len(values) or not len(reverse):
        return float("inf")
    return float(.5 * np.minimum(values, 12).mean() +
                 .5 * np.minimum(reverse, 12).mean())


def main():
    rows = {(int(row["frame"]), row["side"]): row for row in
            csv.DictReader(open(STEM + "-all-edges.csv", newline=""))}
    capture = cv2.VideoCapture(STEM + ".avi")
    index = 45
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError("Missing reference frame")
    frame = cv2.LUT(frame, np.uint8(255*5*np.arange(256.)/(255+4*np.arange(256.))))
    meshes = [load_shaded_mesh("models/switch.glb", side) for side in ("left", "right")]
    panels = []
    for side_index, letter in enumerate("LR"):
        row = rows[index, letter]
        pose = np.array([float(row[k]) for k in ("rx", "ry", "rz", "x", "y", "z")])
        x, y, w, h = cv2.boundingRect(outline(MESHES[side_index], pose))
        margin = 40
        region = (max(0, x-margin), max(0, y-margin), w+2*margin, h+2*margin)
        x0, y0, width, height = region
        actual = frame[y0:y0+height, x0:x0+width].copy()
        current_rotation = Rotation.from_rotvec(pose[:3]).as_matrix()
        relative = Rotation.from_euler("x", 180, degrees=True).as_matrix() @ \
                   Rotation.from_euler("z", -180, degrees=True).as_matrix()
        candidates = [("Z 180", pose[:3]),
                      ("X 180", Rotation.from_matrix(relative @ current_rotation).as_rotvec())]
        comparison = [actual]
        for name, rvec in candidates:
            shaded, coverage = render_shaded(meshes[side_index], rvec, pose[3:], K, DIST, region)
            score = edge_score(actual, shaded, coverage)
            cv2.putText(shaded, f"{letter} {name} edge {score:.1f}px", (5, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
            comparison.append(shaded)
            print(letter, name, "edge distance", round(score, 2))
        common_height = 330
        panels.append(np.hstack([cv2.resize(item, (210, common_height)) for item in comparison]))
    cv2.imwrite("recordings/shading-front-rotation.jpg", np.vstack(panels))


if __name__ == "__main__":
    main()
