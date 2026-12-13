"""Definition shared by camera preview and sampling for the printed plate."""
import cv2
import numpy as np


class CharucoPlate:
    def __init__(self):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.board = cv2.aruco.CharucoBoard((6, 8), .018, .0135, dictionary,
                                           np.arange(26, 50, dtype=np.int32))
        self.detector = cv2.aruco.CharucoDetector(self.board)

    def observe(self, gray):
        corners, ids, _, _ = self.detector.detectBoard(gray)
        if ids is None or len(ids) < 6:
            return None
        objects = self.board.getChessboardCorners()[ids.ravel()]
        if np.any(np.ptp(objects[:, :2], axis=0) < .035):
            return None
        return objects, corners

    def outline(self, gray):
        observation = self.observe(gray)
        if observation is None:
            return None
        objects, pixels = observation
        transform, _ = cv2.findHomography(objects[:, :2], pixels)
        if transform is None:
            return None
        outer = np.float32([[[0, 0], [.108, 0], [.108, .144], [0, .144]]])
        return cv2.perspectiveTransform(outer, transform)[0]
