"""Build flush two-colour ArUco plates with recessed IDs on the back."""

from pathlib import Path

import cv2
import numpy as np
import trimesh

OUT = Path(__file__).resolve().parent / "aruco_30mm"
IDS = {"headset": range(1, 4), "left": range(11, 16), "right": range(21, 26)}
PLATE, MARKER = 30.0, 25.0
MARGIN, CELL = (PLATE - MARKER) / 2, MARKER / 6
BASE_HEIGHT, INK_HEIGHT = 2.2, 0.4
PIXEL = 0.5

# Block digits use strokes at least 0.5 mm wide for the 0.4 mm nozzle.
DIGITS = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "10000", "11110", "00001", "00001", "11110"),
}


def box(width, depth, height, x, y, z):
    mesh = trimesh.creation.box(extents=(width, depth, height))
    mesh.apply_translation((x, y, z))
    return mesh


def underside_mask(marker_id):
    """True pixels are empty bottom-layer cells forming the recessed ID."""
    mask = np.zeros((60, 60), dtype=bool)
    digits = str(marker_id)
    start_col = (60 - (6 * len(digits) - 1)) // 2
    for digit_index, digit in enumerate(digits):
        for row, pattern in enumerate(DIGITS[digit]):
            for col, bit in enumerate(pattern):
                if bit == "1":
                    # Mirror X so the digits read normally when viewed from below.
                    mask[33 - row, 59 - (start_col + digit_index * 6 + col)] = True
    return mask


def bottom_layer(mask):
    """Join intact pixels into long strips to keep STL size small."""
    parts = []
    for row in range(60):
        start = None
        for col in range(61):
            solid = col < 60 and not mask[row, col]
            if solid and start is None:
                start = col
            elif not solid and start is not None:
                parts.append(box((col - start) * PIXEL, PIXEL, INK_HEIGHT,
                                 (col + start) * PIXEL / 2,
                                 (row + 0.5) * PIXEL, INK_HEIGHT / 2))
                start = None
    return parts


def main():
    OUT.mkdir(exist_ok=True)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for side, ids in IDS.items():
        for marker_id in ids:
            image = cv2.aruco.generateImageMarker(dictionary, marker_id, 600, borderBits=1)
            # Lower white core and top white regions leave space for flush black tiles.
            white = bottom_layer(underside_mask(marker_id))
            white.append(box(PLATE, PLATE, BASE_HEIGHT - INK_HEIGHT,
                             PLATE / 2, PLATE / 2, (BASE_HEIGHT + INK_HEIGHT) / 2))
            white.extend((
                box(PLATE, MARGIN, INK_HEIGHT, 15, MARGIN / 2, BASE_HEIGHT + INK_HEIGHT / 2),
                box(PLATE, MARGIN, INK_HEIGHT, 15, PLATE - MARGIN / 2, BASE_HEIGHT + INK_HEIGHT / 2),
                box(MARGIN, MARKER, INK_HEIGHT, MARGIN / 2, 15, BASE_HEIGHT + INK_HEIGHT / 2),
                box(MARGIN, MARKER, INK_HEIGHT, PLATE - MARGIN / 2, 15, BASE_HEIGHT + INK_HEIGHT / 2),
            ))
            dark = []
            for row in range(6):
                for col in range(6):
                    cell = box(CELL, CELL, INK_HEIGHT,
                               MARGIN + (col + 0.5) * CELL,
                               MARGIN + (5 - row + 0.5) * CELL,
                               BASE_HEIGHT + INK_HEIGHT / 2)
                    (dark if image[row * 100 + 50, col * 100 + 50] == 0 else white).append(cell)
            stem = f"{side}_{marker_id:02d}"
            trimesh.util.concatenate(white).export(OUT / f"{stem}_white.stl")
            trimesh.util.concatenate(dark).export(OUT / f"{stem}_black.stl")
            preview = np.full((600, 600), 255, dtype=np.uint8)
            preview[50:550, 50:550] = cv2.resize(image, (500, 500), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(OUT / f"{stem}_preview.png"), preview)
            back = np.full((600, 600), 235, dtype=np.uint8)
            mask = underside_mask(marker_id)
            for row, col in zip(*np.nonzero(mask)):
                # Back view reverses X; shade recesses for the reference image.
                x, y = (59 - col) * 10, (59 - row) * 10
                back[y:y+10, x:x+10] = 110
            cv2.imwrite(str(OUT / f"{stem}_back_preview.png"), back)
            print(stem)


if __name__ == "__main__":
    main()
