import cv2
import numpy as np

from tracker.two_tone import camera_two_tone, template_two_tone


def test_camera_two_tone_keeps_shell_and_nearby_dark_part():
    image = np.full((100, 130, 3), 200, np.uint8)
    image[20:80, 30:60] = (0, 190, 250)  # yellow shell
    image[20:80, 60:70] = (35, 35, 35)  # rail beside shell
    image[20:80, 105:115] = (25, 25, 25)  # unrelated dark object
    labels = camera_two_tone(image, adjacency_px=12)
    assert labels[50, 45] == 255
    assert labels[50, 65] == 127
    assert labels[50, 110] == 0


def test_template_two_tone_preserves_internal_boundary():
    image = np.zeros((64, 64, 3), np.uint8)
    mask = np.zeros((64, 64), np.uint8)
    image[8:56, 8:56] = (40, 80, 220)
    mask[8:56, 8:56] = 255
    image[25:39, 25:39] = (30, 30, 30)
    labels = template_two_tone(image, mask)
    assert labels[15, 15] == 255
    assert labels[30, 30] == 127
    edges = cv2.Canny(labels, 50, 150)
    assert np.count_nonzero(edges[24:40, 24:40]) > 0
