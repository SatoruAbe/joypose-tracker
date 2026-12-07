import cv2
import numpy as np

from color_template_trial import color_candidates


def test_small_yellow_distractor_cannot_outvote_visible_shell():
    frame = np.zeros((240, 320, 3), np.uint8)
    cv2.rectangle(frame, (30, 60), (100, 180), (0, 190, 250), -1)
    cv2.rectangle(frame, (230, 80), (255, 110), (0, 190, 250), -1)
    contours = color_candidates(frame, 1)
    assert len(contours) == 1
    assert cv2.boundingRect(contours[0])[0] < 120
