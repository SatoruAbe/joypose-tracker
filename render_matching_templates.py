"""Visualize the CAD evidence used by the recorded Joy-Con matcher."""

import csv
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from optical_only import K, DIST, MESHES, outline
from tracker.feature_edges import load_features, projected_boundaries
from tracker.shaded_render import load_shaded_mesh, render_shaded


STEM = Path("recordings/joycon-test-20261207-005722")
OUTPUT = Path("docs/images/current-matching-templates.png")
CELL_W, CELL_H = 360, 400


def make_cell(side_index, view, base_rotation, features, shaded_mesh):
    local = {"front": Rotation.identity(),
             "side": Rotation.from_euler("y", 90, degrees=True),
             "bumper": Rotation.from_euler("x", 90, degrees=True)}[view]
    rvec = (Rotation.from_matrix(base_rotation) * local).as_rotvec()
    pose = np.r_[rvec, [0., 0., .7]]
    contour = outline(MESHES[side_index], pose)
    x, y, w, h = cv2.boundingRect(contour)
    margin = 25
    region = (x-margin, y-margin, w+2*margin, h+2*margin)
    if view == "front":
        tile, _ = render_shaded(shaded_mesh, rvec, pose[3:], K, DIST, region)
    else:
        tile = np.full((region[3], region[2], 3), 34, dtype=np.uint8)
        local_contour = contour - np.array(region[:2])
        cv2.fillPoly(tile, [local_contour.astype(np.int32)], (75, 75, 75))
    offset = np.array(region[:2])
    cv2.polylines(tile, [(contour-offset).astype(np.int32)], True, (255, 255, 0), 2)
    for _, ring, weight in projected_boundaries(features, pose, K, DIST, 12):
        if weight >= .05:
            cv2.polylines(tile, [(ring-offset).astype(np.int32)], True,
                          (40, 240, 90), 2)
    image = np.full((CELL_H, CELL_W, 3), 20, dtype=np.uint8)
    max_w, max_h = CELL_W-26, CELL_H-95
    scale = min(max_w / tile.shape[1], max_h / tile.shape[0])
    size = (round(tile.shape[1]*scale), round(tile.shape[0]*scale))
    tile = cv2.resize(tile, size, interpolation=cv2.INTER_NEAREST)
    x0, y0 = (CELL_W-size[0])//2, 50+(max_h-size[1])//2
    image[y0:y0+size[1], x0:x0+size[0]] = tile
    side = "LEFT / purple" if side_index == 0 else "RIGHT / yellow"
    view_title = {"front": "FRONT (shade + edges)",
                  "side": "SIDE (outline + edges)",
                  "bumper": "BUMPER (outline + edges)"}[view]
    cv2.putText(image, side, (12, 23), cv2.FONT_HERSHEY_SIMPLEX,
                .55, (240, 240, 240), 1)
    cv2.putText(image, view_title, (12, CELL_H-28), cv2.FONT_HERSHEY_SIMPLEX,
                .52, (240, 240, 240), 1)
    return image


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with (STEM.with_name(STEM.name + "-shaded-occlusion.csv")).open(newline="") as stream:
        anchors = {(int(row["frame"]), row["side"]): row
                   for row in csv.DictReader(stream)}
    rows = []
    for side_index, (side, letter) in enumerate((("left", "L"), ("right", "R"))):
        anchor = anchors[0, letter]
        base = Rotation.from_rotvec([float(anchor[key]) for key in ("rx", "ry", "rz")]).as_matrix()
        features = load_features(f"models/{side}_features.npz")
        shaded_mesh = load_shaded_mesh("models/switch.glb", side)
        rows.append(np.hstack([make_cell(side_index, view, base, features, shaded_mesh)
                               for view in ("front", "side", "bumper")]))
    sheet = np.vstack(rows)
    cv2.imwrite(str(OUTPUT), sheet)
    print(OUTPUT)


if __name__ == "__main__":
    main()
