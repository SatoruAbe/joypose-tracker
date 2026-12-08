"""Perspective rendered markers for repeatable tests, not a physical accuracy claim."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .markers import square_points


def render_markers(K, size, markers, side_m=0.025):
    """markers is [(id, rvec, tvec), ...]. Render with zero lens distortion."""
    image = np.full((size[1], size[0]), 215, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    n = 300
    # Pixel coordinates represent black-square boundaries, rather than pixel centres.
    src = np.float32([[-0.5, -0.5], [n - 0.5, -0.5], [n - 0.5, n - 0.5], [-0.5, n - 0.5]])
    for marker_id, rvec, tvec in markers:
        white = cv2.projectPoints(square_points(side_m * 1.2), rvec, tvec, K, np.zeros(5))[0]
        cv2.fillConvexPoly(image, np.round(white).astype(np.int32), 255)
        dst = cv2.projectPoints(square_points(side_m), rvec, tvec, K, np.zeros(5))[0].reshape(4, 2)
        pattern = cv2.aruco.generateImageMarker(dictionary, marker_id, n)
        homography = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
        warped = cv2.warpPerspective(pattern, homography, size, flags=cv2.INTER_LINEAR, borderValue=255)
        image = np.minimum(image, warped)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def demo_frame(index, fps=30):
    size = (1280, 720)
    K = np.array([[1400., 0, 640], [0, 1400., 360], [0, 0, 1]])
    t = index / fps
    markers = []
    for marker_id, direction in ((11, -1), (21, 1)):
        r = (Rotation.from_euler('xyz', [16 * np.sin(t), 25 * np.cos(t), direction * 15], degrees=True)
             * Rotation.from_euler('x', 180, degrees=True)).as_rotvec()
        pos = np.array([direction * 0.065 + 0.008 * np.sin(t), 0.018 * np.cos(t), 0.38 + .025 * np.sin(t)])
        markers.append((marker_id, r, pos))
    return render_markers(K, size, markers), K, markers
