"""Find a stable front-facing pair for the initial optical pose."""

from collections import deque

import cv2
import numpy as np


def front_candidates(panel):
    """Large, upright colored shells in the lower camera area."""
    b, g, r = cv2.split(cv2.blur(panel, (9, 9)).astype(np.int16))
    masks = [(b-g>40)&(r-g>24)&(b-r>3),
             (g-b>17)&(r-b>27)&(r-g>7)]
    sides = []
    for raw in masks:
        mask = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_CLOSE,
                                np.ones((13, 13), np.uint8))
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)[0]
        options = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if y > panel.shape[0]*.35 and h > 90 and h/w > 1.5 and area > 3000:
                options.append((area, contour, np.array([x+w/2, y+h/2])))
        sides.append(sorted(options, key=lambda item: item[0], reverse=True))
    return sides


def find_front_anchor(video, max_seconds=12, stable_frames=8):
    """Find the first stable pair of front-facing shell candidates."""
    history = deque(maxlen=stable_frames)
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    for index in range(int(max_seconds*fps)):
        ok, frame = video.read()
        if not ok:
            break
        panel = cv2.LUT(frame, np.uint8(255*5*np.arange(256.)/
                                         (255+4*np.arange(256.))))
        options = front_candidates(panel)
        if not all(options):
            history.clear()
            continue
        centers = np.stack([options[side][0][2] for side in range(2)])
        history.append((index, centers))
        if len(history) == stable_frames:
            positions = np.stack([entry[1] for entry in history])
            if np.max(np.ptp(positions, axis=0)) < 18:
                return history[stable_frames//2][0]
    raise ValueError('No stable front-facing pair found in the first 12 seconds')
