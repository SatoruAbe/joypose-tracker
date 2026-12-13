"""Compare two raw clips with the same marker detector and recorded frame times."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from marker_imu_tracker import Detector


def measure(directory, *, legacy=False):
    times = np.asarray(json.loads((directory / 'frames.json').read_text()))
    camera = cv2.VideoCapture(str(directory / 'raw.avi'))
    detector = Detector()
    hits = {'left': [], 'right': []}
    brightness = []
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            ids = detector.detect(frame, legacy=legacy)
            hits['left'].append(any(11 <= i <= 15 for i in ids))
            hits['right'].append(any(21 <= i <= 25 for i in ids))
            brightness.append(float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()))
    finally:
        camera.release()
    if len(times) < 2 or len(times) != len(brightness) or times[-1] <= times[0] or np.any(np.diff(times) < 0):
        raise ValueError(f'Incomplete video or invalid frame timestamps: {directory}')
    fps = (len(times) - 1) / (times[-1] - times[0])
    boundaries = np.r_[times, times[-1] + 1 / fps]
    settings = json.loads((directory / 'session.json').read_text())['config'].get('capture_settings')
    result = dict(frames=len(times), fps=fps, median_luma=float(np.median(brightness)), settings=settings)
    for side, detected in hits.items():
        edges = np.flatnonzero(np.diff(np.r_[False, np.logical_not(detected), False]))
        gaps = boundaries[edges[1::2]] - boundaries[edges[::2]]
        result[side] = dict(hits=sum(detected), percent=100 * np.mean(detected),
                            longest_gap_s=float(gaps.max()) if len(gaps) else 0.)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('--legacy-before', action='store_true', help='Use the original 20px detector for the first clip')
    args = parser.parse_args()
    before, after = measure(args.before, legacy=args.legacy_before), measure(args.after)
    report = dict(before=before, after=after,
                  change_percentage_points={s: after[s]['percent'] - before[s]['percent']
                                            for s in ('left', 'right')})
    print(json.dumps(report, indent=2))
