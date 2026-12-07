"""Two-tone shell and nearby dark-part segmentation for edge matching."""

import cv2
import numpy as np

from .color_constraint import purple_mask


def camera_two_tone(brightened_bgr, dark_limit=105, adjacency_px=18):
    """White colored shells, gray nearby dark parts, black elsewhere."""
    image = np.asarray(brightened_bgr, np.uint8)
    blurred = cv2.blur(image, (9, 9)).astype(np.int16)
    b, g, r = cv2.split(blurred)
    yellow = ((g-b > 17) & (r-b > 27) & (r-g > 7)).astype(np.uint8)
    purple = purple_mask(image)
    shells = (yellow | purple).astype(np.uint8)
    shells = cv2.morphologyEx(shells, cv2.MORPH_CLOSE,
                              np.ones((7, 7), np.uint8))
    near = cv2.dilate(shells, np.ones((adjacency_px*2+1,)*2, np.uint8)) > 0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dark_parts = (gray < dark_limit) & near & (shells == 0)
    labels = np.zeros(image.shape[:2], np.uint8)
    labels[dark_parts] = 127
    labels[shells > 0] = 255
    return labels


def template_two_tone(image, mask):
    """Apply the same material classes to a pre-rendered CAD view."""
    pixels = image.astype(np.int16)
    colorful = ((pixels.max(axis=2)-pixels.min(axis=2) > 45) &
                (pixels.max(axis=2) > 80) & (mask > 0))
    labels = np.zeros(mask.shape, np.uint8)
    labels[(mask > 0) & ~colorful] = 127
    labels[colorful] = 255
    return labels
