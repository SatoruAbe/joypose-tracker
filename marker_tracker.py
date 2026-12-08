"""Live/recorded ArUco pose viewer. Detection worker and GUI run separately."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np

from tracker.camera import capture
from tracker.markers import Calibration, DEFAULT_IDS, MarkerTracker
from tracker.marker_synthetic import demo_frame


ROOT = Path(__file__).resolve().parent
WINDOW = 'ArUco 6DoF - Q / Esc: quit, S: screenshot'
FIELDS = ['frame', 'timestamp_s', 'time_basis', 'marker_id', 'role', 'state', 'pose_valid',
          'x_m', 'y_m', 'z_m', 'qx', 'qy', 'qz', 'qw', 'error_px', 'min_side_px',
          'branch_gap_px', 'branch_angle_deg', 'detect_ms', 'pose_ms']


def role(marker_id):
    return 'L' if 11 <= marker_id <= 15 else 'R' if 21 <= marker_id <= 25 else 'marker'


class TrackingWorker(threading.Thread):
    def __init__(self, args):
        super().__init__(name='marker-pose', daemon=True)
        self.args = args
        self.stop_event = threading.Event()
        self.done = threading.Event()
        self.latest = queue.Queue(maxsize=1)
        self.error = None
        self.summary = {}

    def run(self):
        cap, csv_file = None, None
        args = self.args
        try:
            calibration = (Calibration(np.eye(3), np.zeros(5), (1280, 720)) if args.demo else
                           Calibration.load(args.calibration, args.calibration_size))
            if calibration.assumed_size:
                print('CALIBRATION NOTICE: no image_size in NPZ; assuming 1280x720. '
                      'Verify the camera and calibration resolution.', flush=True)
            still = None
            is_camera = str(args.source).isdigit()
            if args.demo:
                fps, time_basis = 30.0, 'SYNTHETIC'
            elif Path(args.source).suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'):
                still = cv2.imread(args.source)
                if still is None:
                    raise ValueError(f'Cannot read image: {args.source}')
                fps, time_basis = 1.0, 'STILL_IMAGE'
            else:
                cap = capture(args.source, args.width, args.height, args.fps, args.backend)
                fps = cap.get(cv2.CAP_PROP_FPS)
                if not np.isfinite(fps) or fps <= 0:
                    fps = args.fps
                time_basis = 'HOST_READ_COMPLETION' if is_camera else 'VIDEO_CFR_ESTIMATE'
            if args.csv:
                args.csv.parent.mkdir(parents=True, exist_ok=True)
                csv_file = args.csv.open('w', newline='', encoding='utf-8')
                writer = csv.DictWriter(csv_file, fieldnames=FIELDS)
                writer.writeheader()
            tracker, index, seen, counts = None, 0, set(), {}
            durations, intervals, previous_arrival = [], [], None
            started = time.perf_counter()
            notice = 'SYNTHETIC DEMO' if args.demo else (
                'CALIB SIZE ASSUMED 1280x720' if calibration.assumed_size else 'CALIBRATION LOADED')
            while not self.stop_event.is_set() and (not args.frames or index < args.frames):
                if args.demo:
                    frame, demo_K, _ = demo_frame(index)
                    calibration.K = demo_K
                elif still is not None:
                    if index:
                        break
                    frame = still.copy()
                else:
                    ok, frame = cap.read()
                    if not ok:
                        if is_camera or index == 0:
                            raise RuntimeError('Camera/video did not return a frame; check device/source')
                        break
                arrived = time.perf_counter()
                if previous_arrival is not None:
                    intervals.append(arrived - previous_arrival)
                previous_arrival = arrived
                stamp = arrived - started if time_basis == 'HOST_READ_COMPLETION' else index / fps
                size = frame.shape[1], frame.shape[0]
                if tracker is None:
                    K, dist = calibration.for_frame(size, args.allow_calibration_resize)
                    tracker = MarkerTracker(K, dist, args.marker_mm / 1000, args.ids,
                                            args.min_side_px, args.max_error_px)
                    print(f'{time_basis}: {size[0]}x{size[1]}, black square {args.marker_mm:g} mm; '
                          f'IDs {args.ids}; optical only, no IMU.', flush=True)
                elif size != frame_size:
                    raise ValueError('Input resolution changed during capture')
                frame_size = size
                observations, timing = tracker.process(frame, stamp)
                durations.append(timing['detect_ms'] + timing['pose_ms'])
                current = {o.marker_id for o in observations if o.marker_id in tracker.allowed_ids}
                seen |= current
                missing = seen - current
                for marker_id in current:
                    stat = counts.setdefault(str(marker_id), {'detected_frames': 0, 'tracked_frames': 0,
                                                               'ambiguous_frames': 0})
                    stat['detected_frames'] += 1
                    stat['tracked_frames'] += int(any(o.marker_id == marker_id and o.valid for o in observations))
                    stat['ambiguous_frames'] += int(any(o.marker_id == marker_id and o.state == 'AMBIGUOUS'
                                                         for o in observations))
                if csv_file:
                    for marker_id, observation in ([(o.marker_id, o) for o in observations]
                                                   + [(i, None) for i in sorted(missing)]):
                        row = dict(frame=index, timestamp_s=stamp, time_basis=time_basis, marker_id=marker_id,
                                   role=role(marker_id), state=observation.state if observation else 'LOST',
                                   pose_valid=int(observation.valid) if observation else 0,
                                   detect_ms=timing['detect_ms'], pose_ms=timing['pose_ms'])
                        if observation:
                            row.update(min_side_px=observation.min_side_px,
                                       branch_gap_px=observation.branch_gap_px,
                                       branch_angle_deg=observation.branch_angle_deg)
                            if observation.pose:
                                row.update(zip(['x_m', 'y_m', 'z_m'], observation.pose.tvec))
                                row.update(zip(['qx', 'qy', 'qz', 'qw'], observation.pose.quaternion))
                                row['error_px'] = observation.pose.error_px
                        writer.writerow(row)
                    if not observations and not seen:
                        writer.writerow(dict(frame=index, timestamp_s=stamp, time_basis=time_basis,
                                             state='NO_MARKERS', pose_valid=0,
                                             detect_ms=timing['detect_ms'], pose_ms=timing['pose_ms']))
                    if index % 30 == 0:
                        csv_file.flush()
                snapshot = dict(frame=frame, index=index, stamp=stamp, observations=observations,
                                missing=missing, timing=timing, K=tracker.K, dist=tracker.dist,
                                notice=notice, time_basis=time_basis,
                                loop_fps=1 / np.mean(intervals[-60:]) if intervals else 0)
                # Latest-only handoff prevents the display from backing up pose processing.
                try:
                    self.latest.put_nowait(snapshot)
                except queue.Full:
                    try:
                        self.latest.get_nowait()
                    except queue.Empty:
                        pass
                    self.latest.put_nowait(snapshot)
                index += 1
                if args.demo and not args.no_display:
                    self.stop_event.wait(max(0, started + index / fps - time.perf_counter()))
            self.summary = dict(frames=index, markers=counts, time_basis=time_basis,
                                calibration_size=list(calibration.image_size),
                                calibration_size_assumed=calibration.assumed_size,
                                frame_size=list(frame_size) if index else None,
                                K=tracker.K.tolist() if tracker else None,
                                dist=tracker.dist.tolist() if tracker else None,
                                black_side_mm=args.marker_mm, dictionary='DICT_4X4_50',
                                allowed_ids=args.ids, min_side_px=args.min_side_px,
                                max_error_px=args.max_error_px, opencv=cv2.__version__,
                                pose_median_ms=float(np.median(durations)) if durations else None,
                                pose_p95_ms=float(np.percentile(durations, 95)) if durations else None,
                                note='Optical marker centres. Counts are not physical pose accuracy.')
            if args.csv:
                args.csv.with_suffix('.metrics.json').write_text(
                    json.dumps(self.summary, ensure_ascii=False, indent=2), encoding='utf-8')
        except Exception as exc:
            self.error = exc
        finally:
            if cap is not None:
                cap.release()
            if csv_file is not None:
                csv_file.close()
            self.done.set()


def draw_snapshot(snapshot, side_mm):
    image = snapshot['frame'].copy()
    observations = snapshot['observations']
    rows = [(o.marker_id, o) for o in sorted(observations, key=lambda o: o.marker_id)]
    rows += [(i, None) for i in sorted(snapshot['missing'])]
    h, w = image.shape[:2]
    canvas = np.zeros((max(h, 190 + len(rows) * 90), w + 470, 3), np.uint8)
    for _, o in rows:
        if o is None:
            continue
        color = (80, 225, 80) if o.valid else (0, 190, 255) if o.state == 'AMBIGUOUS' else (70, 70, 230)
        cv2.polylines(image, [np.rint(o.corners).astype(np.int32)], True, color, 2)
        corner = tuple(np.rint(o.corners[0]).astype(int))
        cv2.circle(image, corner, 4, (255, 0, 255), -1)
        cv2.putText(image, f'{role(o.marker_id)} ID {o.marker_id} {o.state}',
                    (max(0, corner[0]), max(20, corner[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
        if o.pose and o.state in ('TRACKED', 'AMBIGUOUS'):
            cv2.drawFrameAxes(image, snapshot['K'], snapshot['dist'], o.pose.rvec,
                             o.pose.tvec, side_mm / 1000 * .65, 2)
    canvas[:h, :w] = image

    def line(text, y, color=(225, 225, 225), scale=.5):
        cv2.putText(canvas, text, (w + 12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    timing = snapshot['timing']
    line(f"Frame {snapshot['index']} | {snapshot['stamp']:.2f}s | loop {snapshot['loop_fps']:.1f}fps", 25)
    line(f"Detect {timing['detect_ms']:.1f}ms | PnP {timing['pose_ms']:.1f}ms", 48)
    line(f"{snapshot['notice']} | side {side_mm:g}mm", 71, (0, 210, 255), .45)
    line('Camera XYZ: right, down, forward | mm', 94)
    line('Marker axes: X red / Y green / Z blue', 117)
    line('Optical only | Q/Esc quit | S screenshot', 140)
    if not rows:
        line('NO MARKERS - show the printed face', 190, (0, 210, 255))
    for row_index, (marker_id, observation) in enumerate(rows):
        y = 180 + row_index * 90
        state = observation.state if observation else 'LOST'
        line(f'{role(marker_id)} ID {marker_id}: {state}', y,
             (80, 225, 80) if state == 'TRACKED' else (0, 190, 255), .6)
        if observation and observation.pose and state in ('TRACKED', 'AMBIGUOUS'):
            pose = observation.pose
            xyz = pose.tvec * 1000
            # Euler display is descriptive only; quaternion is the logged rotation.
            R = cv2.Rodrigues(pose.rvec)[0]
            pitch = np.arcsin(np.clip(-R[2, 0], -1, 1))
            angles = np.degrees([np.arctan2(R[2, 1], R[2, 2]), pitch, np.arctan2(R[1, 0], R[0, 0])])
            line(f'XYZ {xyz[0]:+.1f} {xyz[1]:+.1f} {xyz[2]:+.1f} mm', y + 22)
            line(f'RPY {angles[0]:+.1f} {angles[1]:+.1f} {angles[2]:+.1f} deg', y + 43)
            line(f'Error {pose.error_px:.2f}px | min side {observation.min_side_px:.1f}px', y + 64)
        else:
            line('No accepted pose (no stale axes)', y + 23)
    return canvas


def save_snapshot(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Cannot save screenshot: {path}')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='0', help='Camera index, video, or still image')
    p.add_argument('--calibration', type=Path, default=ROOT / 'calibration.npz')
    p.add_argument('--calibration-size', type=int, nargs=2, metavar=('WIDTH', 'HEIGHT'),
                   help='Original calibration resolution for legacy NPZ without image_size')
    p.add_argument('--allow-calibration-resize', action='store_true', help='Same-FOV uniform image resize only')
    p.add_argument('--marker-mm', type=float, default=25, help='Measured OUTER BLACK SQUARE side, not white plate')
    p.add_argument('--ids', type=int, nargs='+', default=list(DEFAULT_IDS))
    p.add_argument('--min-side-px', type=float, default=20)
    p.add_argument('--max-error-px', type=float, default=2)
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--fps', type=float, default=30)
    p.add_argument('--backend', choices=['msmf', 'dshow', 'any'], default='msmf')
    p.add_argument('--demo', action='store_true', help='Synthetic moving markers, no hardware/calibration required')
    p.add_argument('--frames', type=int, default=0, help='Stop after this many observations; 0 means until EOF/Q')
    p.add_argument('--no-display', action='store_true')
    p.add_argument('--csv', type=Path, help='Write all observation frames and metadata (GUI may skip frames)')
    p.add_argument('--snapshot', type=Path, help='Save last annotated frame')
    return p


def main():
    p = parser()
    args = p.parse_args()
    if args.frames < 0 or args.width <= 0 or args.height <= 0 or not np.isfinite(args.fps) or args.fps <= 0:
        p.error('Dimensions/FPS must be positive; frames must be nonnegative')
    if args.no_display and (args.demo or args.source.isdigit()) and not args.frames:
        p.error('Use --frames with a headless live/demo source')
    # Validate marker options before acquiring a camera.
    MarkerTracker(np.eye(3), np.zeros(5), args.marker_mm / 1000, args.ids,
                  args.min_side_px, args.max_error_px)
    worker = TrackingWorker(args)
    worker.start()
    panel = None
    window_created = False
    try:
        while True:
            try:
                snapshot = worker.latest.get(timeout=.05)
                if not args.no_display or args.snapshot:
                    panel = draw_snapshot(snapshot, args.marker_mm)
                    if not args.no_display:
                        if not window_created:
                            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                            cv2.resizeWindow(WINDOW, 1400, 650)
                            window_created = True
                        cv2.imshow(WINDOW, panel)
            except queue.Empty:
                if worker.done.is_set():
                    break
            if not args.no_display and panel is not None:
                key = cv2.waitKey(1) & 255
                if key in (ord('q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord('s'):
                    path = ROOT / 'recordings' / f'marker-{datetime.now():%Y%m%d-%H%M%S-%f}.png'
                    save_snapshot(path, panel)
                    print(f'Screenshot: {path}', flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        worker.stop_event.set()
        worker.join(timeout=5)
        if not args.no_display:
            cv2.destroyAllWindows()
    if worker.is_alive():
        raise RuntimeError('Camera read did not stop; close the process before reopening this camera')
    if worker.error:
        raise worker.error
    if args.snapshot and panel is not None:
        save_snapshot(args.snapshot, panel)
    print(json.dumps(worker.summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, KeyError, cv2.error) as exc:
        raise SystemExit(f'Marker tracker: {exc}')
