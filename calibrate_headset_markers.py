"""Measure rigid transforms from headset markers 2/3 into front marker 1."""
import argparse
from collections import deque
from datetime import datetime
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from marker_imu_tracker import Detector
from tracker.camera import capture
from tracker.markers import Calibration, MarkerTracker


def relative_pose(front, side):
    rf = Rotation.from_rotvec(front.rvec).inv()
    return rf.apply(side.tvec - front.tvec), (rf * Rotation.from_rotvec(side.rvec)).as_matrix()


def summarize(samples):
    if len(samples) < 15:
        return None
    offsets = np.array([p for p, _ in samples])
    rotations = Rotation.from_matrix([r for _, r in samples])
    centre = np.median(offsets, axis=0)
    rotation = rotations.mean()
    keep = ((np.linalg.norm(offsets - centre, axis=1) <= .008)
            & ((rotation.inv() * rotations).magnitude() <= np.deg2rad(6)))
    if keep.sum() < 15 or keep.mean() < .75:
        return None
    centre = offsets[keep].mean(axis=0)
    rotation = rotations[keep].mean()
    return dict(translation_mm=(1000 * centre).tolist(),
                distance_mm=float(1000 * np.linalg.norm(centre)),
                rotation_matrix=rotation.as_matrix().tolist(),
                quaternion_xyzw=rotation.as_quat().tolist(),
                accepted_frames=int(keep.sum()), sampled_frames=len(samples),
                translation_rms_mm=float(1000 * np.sqrt(np.mean(np.sum((offsets[keep]-centre)**2, axis=1)))),
                rotation_rms_deg=float(np.rad2deg(np.sqrt(np.mean((rotation.inv()*rotations[keep]).magnitude()**2)))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='0')
    parser.add_argument('--gain', type=float, help='Optional MSMF camera gain, e.g. 255')
    parser.add_argument('--calibration', type=Path, default=Path('calibration.npz'))
    parser.add_argument('--marker-mm', type=float, nargs='+', required=True,
                        help='Black square edge: one common value or three values in ID 1,2,3 order')
    parser.add_argument('--output-dir', type=Path, default=Path('recordings/headset-marker-layouts'))
    args = parser.parse_args()
    sizes = args.marker_mm * 3 if len(args.marker_mm) == 1 else args.marker_mm
    if len(sizes) != 3 or any(not np.isfinite(s) or s <= 0 for s in sizes):
        parser.error('--marker-mm requires one or three positive edge lengths')
    calibration = Calibration.load(args.calibration)
    K, dist = calibration.K, calibration.dist
    detector = Detector()
    trackers = {i: MarkerTracker(K, dist, side_m=s/1000, allowed_ids=(i,), min_side_px=35)
                for i, s in enumerate(sizes, 1)}
    samples = {i: deque(maxlen=120) for i in (2, 3)}
    camera = capture(args.source, *calibration.image_size)
    status = 'Show 1 + 2, then 1 + 3. S: save | R: clear | Q: quit'
    try:
        if args.gain is not None:
            ok, _ = camera.read()
            if not ok or not camera.set(cv2.CAP_PROP_GAIN, args.gain):
                raise RuntimeError('Camera rejected gain adjustment')
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            calibration.for_frame((frame.shape[1], frame.shape[0]))
            detections = detector.detect(frame)
            poses = {}
            timestamp = time.monotonic()
            for marker_id, tracker in trackers.items():
                points = detections.get(marker_id)
                if points is None:
                    continue
                observation = tracker.estimate(marker_id, points, timestamp)
                if observation.valid:
                    poses[marker_id] = observation.pose
                color = (0, 220, 0) if observation.valid else (0, 170, 255)
                cv2.polylines(frame, [points.astype(np.int32)], True, color, 2)
                cv2.putText(frame, str(marker_id), tuple(points[0].astype(int)), 0, .7, color, 2)
            for marker_id, history in samples.items():
                if 1 in poses and marker_id in poses:
                    history.append(relative_pose(poses[1], poses[marker_id]))
            results = {i: summarize(history) for i, history in samples.items()}
            for row, (marker_id, result) in enumerate(results.items()):
                label = 'wearer left' if marker_id == 2 else 'wearer right'
                detail = (f'{result["distance_mm"]:.1f} mm ({result["accepted_frames"]} samples)'
                          if result else f'collecting: {len(samples[marker_id])} samples')
                cv2.putText(frame, f'1 -> {marker_id} {label}: {detail}', (12, 55+row*25), 0, .62, (0,255,255), 2)
            cv2.putText(frame, status, (12,25), 0, .55, (0,255,255), 2)
            cv2.imshow('Headset marker layout', frame)
            key = cv2.waitKey(1) & 255
            if key in (27, ord('q')) or cv2.getWindowProperty('Headset marker layout',cv2.WND_PROP_VISIBLE)<1:
                break
            if key == ord('r'):
                for history in samples.values():
                    history.clear()
                status = 'Samples cleared'
            if key == ord('s'):
                if not all(results.values()):
                    status = 'Need stable measurements for both sides'
                    continue
                args.output_dir.mkdir(parents=True, exist_ok=True)
                output = args.output_dir / f'headset-{datetime.now():%Y%m%d-%H%M%S-%f}.json'
                report = dict(reference_id=1, labels={1:'front',2:'wearer_left',3:'wearer_right'},
                              coordinate_system='marker 1: print right, print up, out of face',
                              transform='p_front = R @ p_side + translation_mm',
                              black_edge_mm=dict(enumerate(sizes,1)), calibration_resolution=calibration.image_size,
                              calibration_resolution_assumed=calibration.assumed_size, markers=results)
                output.write_text(json.dumps(report, indent=2), encoding='utf-8')
                status = f'Saved {output.name}'
                print(output.resolve(), flush=True)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
