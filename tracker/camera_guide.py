"""Image-space placement guides for the 10 by 7 square calibration target."""
import cv2
import numpy as np


# Centre fractions, target width in units of the shorter image side, pitch/yaw degrees.
GUIDES = [
    ("中央で正面を向ける", .5, .5, .68, 0, 0),
    ("左上へ移動する", .25, .28, .53, 0, 0),
    ("右上へ移動する", .75, .28, .53, 0, 0),
    ("右下へ移動する", .75, .72, .53, 0, 0),
    ("左下へ移動する", .25, .72, .53, 0, 0),
    ("中央で右端をカメラに近づける", .5, .5, .78, 0, 35),
    ("中央で左端をカメラに近づける", .5, .5, .78, 0, -35),
    ("中央で上端をカメラに近づける", .5, .5, .78, 30, 0),
    ("中央で下端をカメラに近づける", .5, .5, .78, -30, 0),
    ("中央で正面を向け、少し近づける", .5, .5, 1.05, 0, 0),
]


def target_outline(width, height, step, ratio=.7):
    _, cx, cy, scale, pitch, yaw = GUIDES[step]
    points = np.float32([[-.5,-.35,0],[.5,-.35,0],[.5,.35,0],[-.5,.35,0]])
    points[:,1] *= ratio/.7
    rotation = cv2.Rodrigues(np.deg2rad([pitch, yaw, 0.]))[0]
    points = points @ rotation.T
    projection = points[:, :2] / (1 + .5 * points[:, 2:3])
    return np.float32(projection * min(width, height)*scale + [cx*width,cy*height])


def board_outline(corners):
    # Map internal intersections (1..9,1..6) to the outer boundary of the printed grid.
    grid = np.mgrid[1:10,1:7].T.reshape(-1,2).astype(np.float32)
    H, _ = cv2.findHomography(grid,corners.reshape(-1,2))
    if H is None:
        return None
    outer = np.float32([[0,0],[10,0],[10,7],[0,7]])
    return cv2.perspectiveTransform(outer[None],H)[0]


def draw_guide(image, step, plate=None):
    h,w = image.shape[:2]
    target = target_outline(w,h,step,.75 if plate else .7) if step < len(GUIDES) else None
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    if plate is not None:
        actual = plate.outline(gray)
    else:
        ok,corners = cv2.findChessboardCorners(gray,(9,6),cv2.CALIB_CB_ADAPTIVE_THRESH |
                                               cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
        actual = board_outline(corners) if ok else None
    if target is not None:
        # Broken target outline remains visible where the solid detected outline overlaps.
        for a,b in zip(target,np.roll(target,-1,axis=0)):
            segments = max(1,int(np.linalg.norm(b-a)/12))
            for i in range(segments):
                start = np.rint(a+(b-a)*i/segments).astype(int)
                end = np.rint(a+(b-a)*(i+.6)/segments).astype(int)
                cv2.line(image,start,end,(255,200,0),3,cv2.LINE_AA)
    if actual is None:
        return "盤全体を映してください"
    cv2.polylines(image,[np.rint(actual).astype(np.int32)],True,(40,225,65),2,cv2.LINE_AA)
    if target is None:
        return "追加撮影または校正・保存"
    # Detection can start at the diagonally opposite intersection.
    error = min(np.linalg.norm(a-target,axis=1).max() for a in (np.roll(actual,i,axis=0) for i in range(4)))
    return "撮影の目安に合っています" if error < .06*min(w,h) else "緑の実線を水色の破線に合わせてください"
