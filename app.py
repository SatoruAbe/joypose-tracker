"""Prototype viewer. Keys: q quit, s save settings, 1/2 register left/right HSV from central patch."""
import argparse
import glob
import time
import cv2
import numpy as np
from tracker.camera import calibrate, capture, load_calibration
from tracker.color import mask_and_regions, range_from_patch
from tracker.config import color_range, load, save
from tracker.model import box_mesh, load_mesh
from tracker.pose import estimate_pose, silhouette


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--calibrate', help='Glob of chessboard images')
    p.add_argument('--calibration', default='calibration.npz')
    p.add_argument('--config', default='settings.json')
    p.add_argument('--source', help='Camera index or recorded video')
    p.add_argument('--model', help='Licensed, dimensionally verified OBJ/STL')
    p.add_argument('--left-model', help='Left housing/colored region OBJ/STL')
    p.add_argument('--right-model', help='Right housing/colored region OBJ/STL')
    p.add_argument('--model-scale', type=float, default=1.0, help='Model units to metres')
    args = p.parse_args()
    if args.calibrate:
        images = [cv2.imread(f) for f in sorted(glob.glob(args.calibrate))]
        images = [i for i in images if i is not None]
        rms, K, dist = calibrate(images)
        np.savez(args.calibration, K=K, dist=dist)
        print(f'RMS reprojection error: {rms:.3f} px; saved {args.calibration}')
        return
    cfg = load(args.config)
    camera = capture(args.source or cfg['camera']['source'], cfg['camera']['width'],
                     cfg['camera']['height'], cfg['camera']['fps'], cfg['camera'].get('backend', 'msmf'))
    fallback = load_mesh(args.model, args.model_scale) if args.model else box_mesh()
    meshes = {'left': load_mesh(args.left_model, args.model_scale) if args.left_model else fallback,
              'right': load_mesh(args.right_model, args.model_scale) if args.right_model else fallback}
    try:
        K, dist = load_calibration(args.calibration)
    except FileNotFoundError:
        camera.release()
        raise SystemExit('Calibrate camera first; see README')
    previous = {}
    cv2.namedWindow('Settings', cv2.WINDOW_NORMAL)
    sliders = [('left H min', 'left', 'low', 0, 179), ('left H max', 'left', 'high', 0, 179),
               ('right H min', 'right', 'low', 0, 179), ('right H max', 'right', 'high', 0, 179)]
    for label, side, bound, channel, limit in sliders:
        cv2.createTrackbar(label, 'Settings', cfg[side][bound][channel], limit, lambda _: None)
    cv2.createTrackbar('Min area', 'Settings', cfg['matching']['min_area'], 10000, lambda _: None)
    cv2.createTrackbar('Fit iterations', 'Settings', cfg['matching']['max_nfev'], 100, lambda _: None)
    cv2.createTrackbar('Housing weight x100', 'Settings', int(cfg['weights']['housing']*100), 200, lambda _: None)
    while True:
        start = time.perf_counter()
        ok, frame = camera.read()
        if not ok:
            break
        for label, side, bound, channel, _ in sliders:
            cfg[side][bound][channel] = cv2.getTrackbarPos(label, 'Settings')
        cfg['matching']['min_area'] = max(1, cv2.getTrackbarPos('Min area', 'Settings'))
        cfg['matching']['max_nfev'] = max(1, cv2.getTrackbarPos('Fit iterations', 'Settings'))
        cfg['weights']['housing'] = cv2.getTrackbarPos('Housing weight x100', 'Settings')/100
        panel = frame.copy()
        masks = []
        lines = []
        for side, color in [('left', (255, 255, 0)), ('right', (0, 0, 255))]:
            vertices, faces = meshes[side]
            mask, boxes = mask_and_regions(frame, color_range(cfg, side), cfg['matching']['min_area'])
            masks.append(mask)
            if not boxes:
                lines.append(f'{side}: LOST')
                previous.pop(side, None)
                continue
            x, y, w, h = boxes[0]
            cv2.rectangle(panel, (x, y), (x+w, y+h), color, 2)
            roi_mask = np.zeros_like(mask)
            roi_mask[y:y+h, x:x+w] = mask[y:y+h, x:x+w]
            t0 = time.perf_counter()
            pose = estimate_pose(roi_mask, vertices, faces, K, dist, previous.get(side), cfg['matching']['max_nfev'])
            fit_ms = (time.perf_counter()-t0)*1000
            if pose:
                previous[side] = np.r_[pose.rvec, pose.tvec]
                _, edge, _ = silhouette(vertices, faces, pose.rvec, pose.tvec, K, dist, frame.shape)
                panel[edge > 0] = color
                R = cv2.Rodrigues(pose.rvec)[0]
                roll = np.arctan2(R[2,1], R[2,2])
                pitch = np.arcsin(np.clip(-R[2,0], -1, 1))
                yaw = np.arctan2(R[1,0], R[0,0])
                angles = np.degrees([roll, pitch, yaw])
                lines.append(f'{side}: xyz={np.round(pose.tvec,3)} m  RPY={np.round(angles,1)} deg score={pose.score_px:.1f}px conf={pose.confidence:.2f} fit={fit_ms:.1f}ms')
        elapsed = (time.perf_counter()-start)*1000
        lines.append(f'FPS={1000/max(elapsed,0.01):.1f} frame={elapsed:.1f}ms optical only; IMU unavailable')
        for i, line in enumerate(lines):
            cv2.putText(panel, line, (10, 25+i*27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
        cv2.imshow('Joy-Con prototype', panel)
        cv2.imshow('HSV masks: left | right', np.hstack(masks))
        key = cv2.waitKey(1) & 255
        if key == ord('q'):
            break
        if key == ord('s'):
            save(args.config, cfg)
        if key in (ord('1'), ord('2')):
            side = 'left' if key == ord('1') else 'right'
            H, W = frame.shape[:2]
            selected = range_from_patch(frame, (W//2-20, H//2-20, 40, 40))
            cfg[side] = {'low': list(selected.low), 'high': list(selected.high)}
            cv2.setTrackbarPos(f'{side} H min', 'Settings', selected.low[0])
            cv2.setTrackbarPos(f'{side} H max', 'Settings', selected.high[0])
            save(args.config, cfg)
    camera.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
