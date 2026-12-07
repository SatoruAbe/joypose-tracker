"""Record synchronized webcam and Joy-Con IMU data after a user-triggered reset."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import os
import time
import cv2
from tracker.camera import capture
from tracker.config import load
from tracker.imu import Recorder


IMU_CALIBRATION_S = 3.0
POSE_SETUP_S = 3.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--guided-calibration', action='store_true', help='Show known static poses for IMU/CAD alignment')
    parser.add_argument('--duration', type=float,
                        help='Recording duration in seconds (default: 30; guided: 25)')
    args = parser.parse_args()
    cfg = load('settings.json')
    camera = capture(cfg['camera']['source'], cfg['camera']['width'], cfg['camera']['height'],
                     cfg['camera']['fps'], cfg['camera'].get('backend', 'msmf'))
    out_dir = Path('recordings')
    out_dir.mkdir(exist_ok=True)
    state = 'ready'
    started = 0.0
    writer = None
    path = None
    raw_path = None
    frames = 0
    recorded_until = None
    imu = Recorder()
    times = []
    duration_limit = args.duration if args.duration is not None else (
        25 if args.guided_calibration else 30)
    if duration_limit <= 0:
        parser.error('--duration must be positive')
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError('Camera stopped during recording')
            now = time.monotonic()
            if state == 'calibrating' and now-started >= IMU_CALIBRATION_S:
                imu.complete_reset(now)
                state, started = 'countdown', now
            if state == 'countdown' and now-started >= POSE_SETUP_S:
                height, width = frame.shape[:2]
                path = out_dir / f'joycon-test-{datetime.now():%Y%m%d-%H%M%S}.avi'
                raw_path = path.with_suffix('.raw.avi')
                writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*'MJPG'),
                                         min(camera.get(cv2.CAP_PROP_FPS) or 30, 60), (width, height))
                if not writer.isOpened():
                    raise RuntimeError('Cannot create MJPG video')
                state, started = 'recording', now
            if state == 'recording':
                writer.write(frame)
                times.append(now)
                frames += 1
                recorded_until = now
                if now-started >= duration_limit:
                    break
            panel = frame.copy()
            brightness = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 2].mean()
            if state == 'ready':
                message = 'SPACE: IMU reset 3s + setup 3s + 30s record   Q: cancel'
            elif state == 'calibrating':
                message = f'IMU RESET: HOLD STILL   {max(0, IMU_CALIBRATION_S-(now-started)):.1f}s'
            elif state == 'countdown':
                message = f'RESET DONE: SHOW BOTH JOY-CONS   Recording in {max(0, POSE_SETUP_S-(now-started)):.1f}s'
            else:
                message = f'RECORDING {duration_limit-(now-started):.1f}s   Q: stop and save'
            cv2.rectangle(panel, (0, 0), (min(850, panel.shape[1]), 65), (0, 0, 0), -1)
            cv2.putText(panel, message, (15, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            if args.guided_calibration and state == 'recording':
                pose_names = ('BUTTONS TO CAMERA', 'SHOULDER TO CAMERA',
                              'RAIL TO CAMERA', 'BUTTONS AWAY', 'BUTTONS TO CAMERA')
                stage = min(int((now-started)/5), 4)
                hold = (now-started)%5 >= 2
                cv2.putText(panel, f'BOTH JOY-CONS: {pose_names[stage]}  ({stage+1}/5)',
                            (15, 150), cv2.FONT_HERSHEY_SIMPLEX, .8, (255,255,255), 2)
                cv2.putText(panel, 'HOLD STILL' if hold else 'TURN TO POSE',
                            (15, 185), cv2.FONT_HERSHEY_SIMPLEX, .8,
                            (0,255,0) if hold else (0,180,255), 2)
            if brightness < 70:
                cv2.putText(panel, f'LOW LIGHT ({brightness:.0f}) - increase room lighting',
                            (15, 83), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 255), 2)
            status = imu.status()
            cv2.putText(panel, 'IMU  '+status+'    V: video only / partial', (15,115), 0,.7,
                        (0,180,255) if 'NO DATA' in status else (0,255,0),2)
            cv2.imshow('Record Joy-Con test clip', panel)
            key = cv2.waitKey(1) & 255
            if state == 'ready' and key == ord(' ') and 'NO DATA' not in status:
                imu.reset_reference(now)
                state, started = 'calibrating', now
            elif state == 'ready' and key == ord('v'):
                # Preserve the video-only escape path when Bluetooth is absent.
                state, started = 'countdown', now
            if key == ord('q'):
                break
    finally:
        if writer:
            writer.release()
        camera.release()
        cv2.destroyAllWindows()
        imu.finish(path,times)
    if frames:
        duration = max(recorded_until-started, 0.1)
        measured_fps = (frames-1) / duration if frames > 1 else 1.0
        source = cv2.VideoCapture(str(raw_path))
        output = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'),
                                 measured_fps, (width, height))
        if not output.isOpened():
            raise RuntimeError('Cannot finalize recording')
        try:
            while True:
                ok, frame = source.read()
                if not ok:
                    break
                output.write(frame)
        finally:
            source.release()
            output.release()
        os.remove(raw_path)
        if args.guided_calibration:
            with path.with_suffix('.poses.csv').open('w', newline='') as output_file:
                pose_writer = csv.writer(output_file)
                pose_writer.writerow(['start_s', 'end_s', 'pose'])
                for stage, pose in enumerate(('front', 'top', 'side', 'back', 'front')):
                    pose_writer.writerow([stage*5+2, (stage+1)*5, pose])
        print(f'SAVED {path} FRAMES {frames} DURATION {duration:.1f}s FPS {measured_fps:.1f}', flush=True)
    else:
        print('CANCELLED', flush=True)


if __name__ == '__main__':
    main()
