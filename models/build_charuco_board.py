"""Generate a flat, two-colour 120 x 150 mm ChArUco calibration plate."""

from pathlib import Path

import cv2
import numpy as np
import trimesh


OUT = Path(__file__).resolve().parent / "charuco_120x150"
WIDTH, HEIGHT, THICKNESS = 120.0, 150.0, 2.6
SQUARES_X, SQUARES_Y = 6, 8
SQUARE, MARKER = 18.0, 13.5
CELL = SQUARE / 8  # 2.25 mm: marker cells and its surrounding margin
PATTERN_W, PATTERN_H = SQUARES_X * SQUARE, SQUARES_Y * SQUARE
MARGIN_X, MARGIN_Y = (WIDTH - PATTERN_W) / 2, (HEIGHT - PATTERN_H) / 2
BASE_HEIGHT, TOP_HEIGHT = 2.2, 0.4
MARKER_IDS = np.arange(26, 50, dtype=np.int32)


def box(width, depth, height, x, y, z):
    mesh = trimesh.creation.box(extents=(width, depth, height))
    mesh.apply_translation((x, y, z))
    return mesh


def row_runs(dark, ink):
    """Compress each row of 2.25 mm pattern cells into printable strips."""
    parts = []
    rows, cols = dark.shape
    for row in range(rows):
        start = None
        for col in range(cols + 1):
            match = col < cols and bool(dark[row, col]) == ink
            if match and start is None:
                start = col
            elif not match and start is not None:
                parts.append(box((col - start) * CELL, CELL, TOP_HEIGHT,
                                 MARGIN_X + (col + start) * CELL / 2,
                                 MARGIN_Y + (rows - row - 0.5) * CELL,
                                 BASE_HEIGHT + TOP_HEIGHT / 2))
                start = None
    return parts


def main():
    OUT.mkdir(exist_ok=True)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), SQUARE, MARKER,
                                  dictionary, MARKER_IDS)
    # Ten raster pixels per 2.25 mm cell; sample the middle to retain exact edges.
    raster = board.generateImage((SQUARES_X * 80, SQUARES_Y * 80))
    dark = raster[5::10, 5::10] == 0
    assert dark.shape == (64, 48)

    white = [box(WIDTH, HEIGHT, BASE_HEIGHT, WIDTH / 2, HEIGHT / 2, BASE_HEIGHT / 2)]
    white.extend((
        box(WIDTH, MARGIN_Y, TOP_HEIGHT, WIDTH / 2, MARGIN_Y / 2,
            BASE_HEIGHT + TOP_HEIGHT / 2),
        box(WIDTH, MARGIN_Y, TOP_HEIGHT, WIDTH / 2, HEIGHT - MARGIN_Y / 2,
            BASE_HEIGHT + TOP_HEIGHT / 2),
        box(MARGIN_X, PATTERN_H, TOP_HEIGHT, MARGIN_X / 2, HEIGHT / 2,
            BASE_HEIGHT + TOP_HEIGHT / 2),
        box(MARGIN_X, PATTERN_H, TOP_HEIGHT, WIDTH - MARGIN_X / 2, HEIGHT / 2,
            BASE_HEIGHT + TOP_HEIGHT / 2),
    ))
    white.extend(row_runs(dark, False))
    black = row_runs(dark, True)
    trimesh.util.concatenate(white).export(OUT / "charuco_120x150_white.stl")
    trimesh.util.concatenate(black).export(OUT / "charuco_120x150_black.stl")

    preview = np.full((1500, 1200), 255, dtype=np.uint8)
    preview[30:1470, 60:1140] = cv2.resize(raster, (1080, 1440),
                                             interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(OUT / "charuco_120x150_preview.png"), preview)
    print("Created 120 x 150 x 2.6 mm ChArUco board with IDs 26-49")


if __name__ == "__main__":
    main()
