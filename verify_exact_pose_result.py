"""Verify a complete recorded exact-pose run against its original IMU poses.

This validates output consistency, not accuracy relative to the real object.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from color_template_trial import prepare_imu


def verify(stem, result, clock='arrival'):
    times = np.loadtxt(str(stem) + '.frames.csv', delimiter=',', skiprows=1)[:, 1]
    rotations, _, _, anchor = prepare_imu(times, stem, clock)
    with result.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    keys = [(int(row['frame']), row['side']) for row in rows]
    expected = {(frame, side) for frame in range(len(times)) for side in 'LR'}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError('Result must contain exactly one row per frame and controller')
    report = {'frames': len(times), 'anchor_frame': anchor, 'imu_clock': clock, 'sides': {},
              'meaning': 'Output/IMU consistency only; no real-object ground truth'}
    for side, letter in enumerate('LR'):
        selected = [row for row in rows if row['side'] == letter
                    and int(row['frame']) >= anchor]
        selected.sort(key=lambda row: int(row['frame']))
        angles = []
        ray_only_depth_checks = 0
        held_depth_checks = 0
        previous_depth = None
        for row in selected:
            index = int(row['frame'])
            pose = np.array([float(row[k]) for k in ('rx', 'ry', 'rz', 'x', 'y', 'z')])
            if not np.isfinite(pose).all() or pose[5] <= 0:
                raise ValueError(f'Invalid output at {index}/{letter}')
            if abs(float(row['time_s']) - times[index]) > 1e-6:
                raise ValueError(f'Timestamp mismatch at {index}/{letter}')
            angle = float(np.rad2deg((Rotation.from_rotvec(pose[:3]) *
                Rotation.from_matrix(rotations[side][index]).inv()).magnitude()))
            if angle > 5.00002 or abs(angle - float(row['view_error_deg'])) > 1e-5:
                raise ValueError(f'IMU bound or logged angle mismatch at {index}/{letter}: {angle}')
            if row.get('predicted_z') and row['status'] != 'VISION':
                if abs(float(row['raw_z'])-float(row['predicted_z'])) > 1e-9:
                    raise ValueError(f'Ray-only correction changed depth at {index}/{letter}')
                ray_only_depth_checks += 1
            if (row.get('depth_age_s') and float(row['depth_age_s']) > .25
                    and previous_depth is not None):
                if abs(float(row['raw_z'])-previous_depth) > 1e-9:
                    raise ValueError(f'Held depth changed at {index}/{letter}')
                held_depth_checks += 1
            previous_depth = float(row['raw_z'])
            angles.append(angle)
        report['sides'][letter] = {
            'initialized_frames': len(selected),
            'states': dict(Counter(row['status'] for row in selected)),
            'imu_delta_deg_max': max(angles),
            'imu_delta_deg_p95': float(np.percentile(angles, 95)),
            'ray_only_depth_checks': ray_only_depth_checks,
            'held_depth_checks': held_depth_checks,
        }
    timing = np.array([[float(row[k]) for k in ('pose_ms', 'draw_ms')]
                       for row in rows if row['side'] == 'L'])
    report['pose_ms_mean'], report['draw_ms_mean'] = timing.mean(0).tolist()
    report['pose_ms_p95'], report['draw_ms_p95'] = np.percentile(timing, 95, axis=0).tolist()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording-stem', required=True, type=Path)
    parser.add_argument('--result', required=True, type=Path)
    parser.add_argument('--imu-clock', choices=('arrival', 'packet'), default='arrival')
    args = parser.parse_args()
    report = verify(args.recording_stem, args.result, args.imu_clock)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    args.result.with_suffix('.validation.json').write_text(text, encoding='utf-8')
    print(text)
