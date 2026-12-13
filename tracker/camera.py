import cv2
import numpy as np


def load_calibration(path):
    data = np.load(path)
    return data['K'].astype(np.float64), data['dist'].astype(np.float64)


def calibrate(images, pattern=(9, 6), square_m=0.025):
    corners, size = [], None
    for image in images:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        found, points = cv2.findChessboardCorners(gray, pattern)
        if found:
            points = cv2.cornerSubPix(gray, points, (11, 11), (-1, -1),
                                      (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            corners.append(points)
    return fit_chessboard(corners, size, pattern, square_m)


def fit_chessboard(corners, size, pattern, square_m):
    if len(corners) < 5:
        raise ValueError('At least five visible chessboards are required / 異なる構図を5枚以上撮影してください')
    grid = np.zeros((pattern[0]*pattern[1],3),np.float32)
    grid[:,:2] = np.mgrid[:pattern[0],:pattern[1]].T.reshape(-1,2)*square_m
    objects = [grid] * len(corners)
    rms, K, dist, _, _ = cv2.calibrateCamera(objects, corners, size, None, None)
    if not np.isfinite(rms) or not np.isfinite(K).all() or not np.isfinite(dist).all():
        raise ValueError("Calibration failed: invalid solution")
    return rms, K, dist


def capture(source, width=1280, height=720, fps=30, backend='msmf'):
    source = int(source) if str(source).isdigit() else source
    backends = {'msmf': cv2.CAP_MSMF, 'dshow': cv2.CAP_DSHOW, 'any': cv2.CAP_ANY}
    if backend not in backends:
        raise ValueError(f'Unknown camera backend: {backend}')
    camera = cv2.VideoCapture(source, backends[backend] if isinstance(source, int) else cv2.CAP_ANY)
    if not camera.isOpened():
        raise RuntimeError(f'Cannot open camera/video: {source}')
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    camera.set(cv2.CAP_PROP_FPS, fps)
    return camera
