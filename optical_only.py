"""Offline CAD silhouette pose fitting without IMU input."""
import argparse
import csv
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, cKDTree
from tracker.camera import load_calibration
from tracker.anchor_detection import find_front_anchor, front_candidates
from tracker.model import load_mesh

STEM = 'recordings/joycon-test-20261207-005722'
K, DIST = load_calibration('calibration.npz')
MESHES = []
for side in ('left', 'right'):
    vertices, _ = load_mesh(f'models/{side}.obj')
    MESHES.append(vertices[ConvexHull(vertices).vertices])


def outline(vertices, pose):
    points = cv2.projectPoints(vertices, pose[:3], pose[3:], K, DIST)[0].reshape(-1, 2)
    return cv2.convexHull(points.astype(np.float32)).reshape(-1, 2)


def sample_ring(points, count=80):
    closed = np.vstack((points, points[0]))
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    if distance[-1] < 1:
        return np.tile(points[0], (count, 1))
    u = np.linspace(0, distance[-1], count, endpoint=False)
    return np.stack([np.interp(u, distance, closed[:, axis]) for axis in (0, 1)], axis=1)


def solve(contour, vertices, prior=None):
    observed = sample_ring(contour.reshape(-1, 2).astype(float))
    tree = cKDTree(observed)
    x, y, w, h = cv2.boundingRect(contour)
    center = np.array([x+w/2, y+h/2], float)
    size = max(w, h)
    depth = np.clip(K[1, 1]*.102/max(size, 20), .25, 1.5)
    ray = cv2.undistortPoints(center.reshape(1, 1, 2), K, DIST).ravel()
    seed = np.r_[np.zeros(3), ray*depth, depth]
    if prior is not None:
        seed[:3] = prior[:3]
        seed[5] = np.clip(prior[5], .25, 1.5)
        seed[3:5] = ray*seed[5]
    else:
        rectangle = cv2.minAreaRect(contour)
        angle = np.radians(rectangle[2] + (90 if rectangle[1][0] > rectangle[1][1] else 0))
        seed[2] = (angle + np.pi/2) % np.pi - np.pi/2

    def residual(p):
        projected = sample_ring(outline(vertices, p))
        a = np.minimum(tree.query(projected)[0], 25)
        b = np.minimum(cKDTree(projected).query(observed)[0], 25)
        regularize = (p-seed)*np.array([2, 2, 2, 15, 15, 8])
        return np.r_[a, b, regularize]

    seeds = [seed]
    if prior is None:
        seeds += [seed + np.r_[rotation, np.zeros(3)] for rotation in
                  ([np.pi/2, 0, 0], [-np.pi/2, 0, 0], [0, np.pi/2, 0])]
    solutions = []
    for initial in seeds:
        initial = np.clip(initial, [-3.14]*3+[-2, -2, .1], [3.14]*3+[2, 2, 3])
        result = least_squares(residual, initial, loss='soft_l1', f_scale=4,
                               max_nfev=14, diff_step=1e-3,
                               bounds=([-3.15]*3+[-2, -2, .1], [3.15]*3+[2, 2, 3]))
        solutions.append(result.x)
    pose = min(solutions, key=lambda candidate: np.mean(np.abs(residual(candidate)[:160])))
    projected = outline(vertices, pose)
    intersection = cv2.intersectConvexConvex(projected.astype(np.float32),
                                             cv2.convexHull(contour).astype(np.float32))[0]
    area = cv2.contourArea(projected.astype(np.float32)) + cv2.contourArea(cv2.convexHull(contour)) - intersection
    iou = intersection / max(area, 1)
    return pose, projected, iou


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording-stem', default=STEM)
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--auto-anchor', action='store_true',
                        help='Start at the first stable front-facing pair')
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error('--max-frames must be positive')
    stem = args.recording_stem
    video = cv2.VideoCapture(stem+'.avi')
    if not video.isOpened():
        raise RuntimeError(f'Cannot open recording: {stem}.avi')
    anchor_index = find_front_anchor(video) if args.auto_anchor else 0
    if args.auto_anchor:
        video.set(cv2.CAP_PROP_POS_FRAMES, anchor_index)
        print(f'FRONT ANCHOR frame {anchor_index}', flush=True)
    width, height = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output = cv2.VideoWriter(stem+'-optical-only.mp4', cv2.VideoWriter_fourcc(*'mp4v'),
                             video.get(cv2.CAP_PROP_FPS), (width, height))
    if not output.isOpened():
        video.release()
        raise RuntimeError('Cannot create optical-only video')
    previous = [None, None]
    counts = [0, 0]
    with open(stem+'-optical-only.csv', 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow('frame side status iou rx ry rz x y z'.split())
        frame_index = anchor_index
        processed = 0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            panel = cv2.LUT(frame, np.uint8(255*5*np.arange(256.)/(255+4*np.arange(256.))))
            b, g, r = cv2.split(cv2.blur(panel, (9, 9)).astype(np.int16))
            masks = [(b-g>45)&(r-g>28)&(b-r>5), (g-b>17)&(r-b>27)&(r-g>7)]
            cv2.putText(panel, 'CAD silhouette only / no IMU / ambiguous rotations',
                        (12, 28), 0, .7, (255, 255, 255), 2)
            for side, raw_mask in enumerate(masks):
                if args.auto_anchor:
                    contours = [item[1] for item in front_candidates(panel)[side]]
                else:
                    mask = cv2.morphologyEx(raw_mask.astype(np.uint8), cv2.MORPH_CLOSE,
                                            np.ones((13, 13), np.uint8))
                    contours = [contour for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)[0] if cv2.contourArea(contour)>200]
                if previous[side] is not None:
                    predicted = cv2.projectPoints(np.zeros((1, 3)), previous[side][:3],
                                                  previous[side][3:], K, DIST)[0].ravel()
                    contours.sort(key=lambda contour: np.linalg.norm(
                        np.mean(contour.reshape(-1, 2), axis=0)-predicted))
                else:
                    contours.sort(key=cv2.contourArea, reverse=True)
                found = None
                for contour in contours[:2]:
                    if min(cv2.boundingRect(contour)[2:]) < 8:
                        continue
                    pose, projected, iou = solve(contour, MESHES[side], previous[side])
                    if iou >= .50 and (found is None or iou > found[2]):
                        found = pose, projected, iou
                if found:
                    pose, projected, iou = found
                    previous[side] = pose
                    counts[side] += 1
                    cv2.polylines(panel, [projected.astype(np.int32)], True, (255, 255, 0), 2)
                    axes = cv2.projectPoints(np.vstack((np.zeros(3), np.eye(3)*.035)),
                                             pose[:3], pose[3:], K, DIST)[0].reshape(-1, 2).astype(int)
                    for endpoint, color in zip(axes[1:], ((0, 0, 255), (0, 255, 0), (255, 80, 0))):
                        cv2.arrowedLine(panel, axes[0], endpoint, color, 3)
                    writer.writerow([frame_index, 'LR'[side], 'FIT', round(iou, 3), *pose])
                else:
                    previous[side] = None
                    writer.writerow([frame_index, 'LR'[side], 'LOST', '', *['']*6])
            output.write(panel)
            frame_index += 1
            processed += 1
            if args.max_frames is not None and processed >= args.max_frames:
                break
            if frame_index % 75 == 0:
                print(frame_index, counts, flush=True)
    video.release()
    output.release()
    print('complete', frame_index, counts)


if __name__ == '__main__':
    main()
