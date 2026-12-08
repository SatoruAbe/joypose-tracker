"""Timed raw marker recording and reproducible optical stability analysis."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from marker_tracker import draw_snapshot
from tracker.camera import capture
from tracker.markers import Calibration, MarkerTracker


def record(path, seconds=15, countdown=3, demo=False):
    from tracker.marker_synthetic import demo_frame
    cap, writer = None, None
    times = []
    try:
        if not demo:
            cap = capture('0')
            cv2.namedWindow('Marker recording', cv2.WINDOW_NORMAL)
            cv2.resizeWindow('Marker recording', 1280, 720)
        ready, first = None, None
        announced = False
        while True:
            if demo:
                frame = demo_frame(len(times))[0]
            else:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError('Camera frame unavailable')
            now = time.perf_counter()
            if not announced:
                print('Camera ready; SPACE: start countdown, Q/Esc: cancel', flush=True)
                announced = True
                if demo:
                    # Headless synthetic smoke tests do not have a keyboard window.
                    ready = now + countdown
            if ready is not None and now >= ready:
                if first is None:
                    first = now
                    path.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 30,
                                             (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise RuntimeError('Cannot create raw recording')
                    print('RECORDING', flush=True)
                if now - first >= seconds:
                    break
                writer.write(frame)
                times.append(now - first)
            if not demo:
                preview = frame.copy()
                if ready is None:
                    text = 'SPACE: start  |  Q/Esc: cancel - show both markers'
                elif first is None:
                    text = f'START IN {int(np.ceil(max(0, ready-now)))} - show both markers'
                else:
                    text = f'REC {now-first:.1f} / {seconds:.0f}s - Q: stop'
                cv2.rectangle(preview, (0, 0), (frame.shape[1], 60), (0, 0, 0), -1)
                cv2.putText(preview, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, .9, (0, 0, 255), 2)
                cv2.imshow('Marker recording', preview)
                key = cv2.waitKey(1) & 255
                if key in (ord('q'), 27):
                    break
                if key == 32 and ready is None:
                    ready = time.perf_counter() + countdown
                    print(f'SPACE pressed; recording begins in {countdown:g}s', flush=True)
                if cv2.getWindowProperty('Marker recording', cv2.WND_PROP_VISIBLE) < 1:
                    break
            else:
                time.sleep(1/30)
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if not demo:
            cv2.destroyAllWindows()
        if times:
            path.with_suffix('.timestamps.json').write_text(json.dumps(times), encoding='utf-8')
    return times


def analyze(path, times=None, calibration_path='calibration.npz', demo=False):
    from tracker.marker_synthetic import demo_frame
    if times is None:
        times = json.loads(path.with_suffix('.timestamps.json').read_text())
    calibration = (Calibration(demo_frame(0)[1], np.zeros(5), (1280, 720)) if demo
                   else Calibration.load(calibration_path))
    cap = cv2.VideoCapture(str(path))
    output = path.with_name(path.stem + '-axes.mp4')
    fps = (len(times)-1)/(times[-1]-times[0]) if len(times) > 1 else 30
    records, measurements = [], {}
    annotated = None
    tracker = None
    try:
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index >= len(times):
                raise ValueError('Video has more frames than timestamps')
            if tracker is None:
                K, dist = calibration.for_frame((frame.shape[1], frame.shape[0]))
                tracker = MarkerTracker(K, dist)
            obs, timing = tracker.process(frame, times[index])
            measurements[index] = obs
            for o in obs:
                row = dict(frame=index, time_s=times[index], id=o.marker_id, state=o.state,
                           valid=int(o.valid), min_side_px=o.min_side_px,
                           error_px=o.pose.error_px if o.pose else '',
                           x_m='', y_m='', z_m='', qx='', qy='', qz='', qw='')
                if o.pose:
                    row.update(zip(('x_m', 'y_m', 'z_m'), o.pose.tvec))
                    row.update(zip(('qx', 'qy', 'qz', 'qw'), o.pose.quaternion))
                records.append(row)
            snapshot = dict(frame=frame, index=index, stamp=times[index], observations=obs,
                            missing={11, 21} - {o.marker_id for o in obs}, timing=timing,
                            K=K, dist=dist, notice='RECORDED | CALIB SIZE ASSUMED' if calibration.assumed_size
                            else 'RECORDED', loop_fps=fps)
            panel = draw_snapshot(snapshot, 25)
            # Fixed output size even when an unexpected marker is detected.
            panel = panel[:720, :1750]
            if annotated is None:
                annotated = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps,
                                             (panel.shape[1], panel.shape[0]))
                if not annotated.isOpened():
                    raise RuntimeError('Cannot create annotated video')
            annotated.write(panel)
            index += 1
        if index != len(times):
            raise ValueError(f'Frame/timestamp mismatch: {index} vs {len(times)}')
    finally:
        cap.release()
        if annotated is not None:
            annotated.release()
    report = summarize(measurements, times)
    report.update(raw_video=str(path), annotated_video=str(output), black_side_mm=25,
                  calibration_size_assumed=calibration.assumed_size,
                  note='Detection/acceptance and adjacent motion, NOT ground-truth pose accuracy. '
                       'Denominator includes out-of-view frames. Motion jumps can be real motion.')
    report_path = path.with_suffix('.analysis.json')
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    if records:
        with path.with_suffix('.poses.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(json.dumps(report, indent=2), flush=True)
    return report


def summarize(measurements, times):
    n = len(times)
    result = dict(frames=n, duration_s=times[-1]-times[0],
                  observed_fps=(n-1)/(times[-1]-times[0]) if n > 1 else None, markers={})
    ids = {11, 21} | {o.marker_id for observations in measurements.values() for o in observations}
    for marker_id in sorted(ids):
        detected, states, errors, steps = 0, {}, [], []
        previous = None
        absent_start, longest_absence = None, 0.
        for i, t in enumerate(times):
            found = [o for o in measurements[i] if o.marker_id == marker_id]
            observation = found[0] if len(found) == 1 else None
            state = observation.state if observation else 'LOST'
            detected += int(bool(found))
            states[state] = states.get(state, 0) + 1
            if not found:
                if absent_start is None:
                    absent_start = t
                longest_absence = max(longest_absence, t - absent_start)
            else:
                absent_start = None
            if observation and observation.valid:
                pose = observation.pose
                errors.append(pose.error_px)
                if previous is not None:
                    old = previous
                    steps.append(dict(frame=i, time_s=t,
                                      translation_mm=float(np.linalg.norm(pose.tvec-old.tvec)*1000),
                                      rotation_deg=float(np.degrees((Rotation.from_rotvec(old.rvec).inv()
                                                         * Rotation.from_rotvec(pose.rvec)).magnitude()))))
                previous = pose
            else:
                previous = None
        result['markers'][str(marker_id)] = dict(detected_frames=detected, states=states,
            detection_pct=100*detected/n, accepted_pct=100*states.get('TRACKED',0)/n,
            reprojection_median_px=float(np.median(errors)) if errors else None,
            reprojection_p95_px=float(np.percentile(errors,95)) if errors else None,
            longest_absence_s=longest_absence,
            max_adjacent_translation_mm=max((s['translation_mm'] for s in steps), default=None),
            max_adjacent_rotation_deg=max((s['rotation_deg'] for s in steps), default=None),
            flagged_steps=[s for s in steps if s['translation_mm'] > 20 or s['rotation_deg'] > 20])
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds', type=float, default=15)
    p.add_argument('--countdown', type=float, default=3, help='Seconds after SPACE (default: 3)')
    p.add_argument('--analyze', type=Path)
    p.add_argument('--demo', action='store_true')
    args = p.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0 or not np.isfinite(args.countdown) or args.countdown < 0:
        p.error('seconds must be positive; countdown must be nonnegative')
    path = args.analyze or Path(f'recordings/marker-trial-{datetime.now():%Y%m%d-%H%M%S}.avi')
    times = None if args.analyze else record(path, args.seconds, args.countdown, args.demo)
    if args.analyze or times:
        analyze(path, times, demo=args.demo)
    else:
        print('Cancelled before recording; no video saved.')
