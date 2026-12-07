import cv2
import numpy as np

from tracker.anchor_detection import find_front_anchor, front_candidates


class FakeVideo:
    def __init__(self, frames):
        self.frames = frames
        self.index = 0

    def get(self, property_id):
        return 30 if property_id == cv2.CAP_PROP_FPS else 0

    def read(self):
        if self.index >= len(self.frames):
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        return True, frame


def front_frame(offset=0):
    frame = np.full((720, 1280, 3), 180, np.uint8)
    cv2.rectangle(frame, (690+offset, 400), (755+offset, 580),
                  (200, 40, 150), -1)
    cv2.rectangle(frame, (250+offset, 400), (315+offset, 580),
                  (0, 190, 250), -1)
    return frame


def test_finds_first_stable_visible_front_pair():
    blank = np.full((720, 1280, 3), 180, np.uint8)
    frames = [blank]*5 + [front_frame(offset) for offset in (0, 20, 40, 60, 80)]
    frames += [front_frame(80)]*10
    assert all(front_candidates(front_frame(80)))
    anchor = find_front_anchor(FakeVideo(frames))
    assert 12 <= anchor <= 17
