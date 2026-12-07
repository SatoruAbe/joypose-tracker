"""Check whether a guided clip contains usable stationary IMU intervals."""
import argparse
import csv
from pathlib import Path
import numpy as np


def report(stem):
    stem = Path(stem)
    samples = list(csv.DictReader(stem.with_suffix('.imu.csv').open(newline='')))
    stages = list(csv.DictReader(stem.with_suffix('.poses.csv').open(newline='')))
    output = []
    for side in ('left', 'right'):
        side_rows = [row for row in samples if row['side'] == side]
        time = np.array([float(row['estimated_s']) for row in side_rows])
        gyro = np.array([[float(row['g'+axis+'_raw']) for axis in 'xyz'] for row in side_rows])
        front = stages[0]
        baseline = gyro[(time >= float(front['start_s'])) & (time < float(front['end_s']))]
        bias = np.median(baseline, axis=0) if len(baseline) else np.zeros(3)
        for stage in stages:
            selected = gyro[(time >= float(stage['start_s'])) & (time < float(stage['end_s']))]
            speed = np.linalg.norm(selected-bias, axis=1)*.070 if len(selected) else np.array([])
            output.append({'side': side, 'pose': stage['pose'], 'samples': len(selected),
                           'median_dps': round(float(np.median(speed)), 1) if len(speed) else '',
                           'quiet_fraction': round(float(np.mean(speed < 5)), 2) if len(speed) else ''})
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('recording_stem')
    args = parser.parse_args()
    for row in report(args.recording_stem):
        print(row)
