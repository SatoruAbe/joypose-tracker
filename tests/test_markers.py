import csv
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tracker.markers import Calibration, MarkerTracker, pose_candidates, square_points
from tracker.marker_synthetic import demo_frame, render_markers


K = np.array([[1400., 0, 640], [0, 1400., 360], [0, 0, 1]])


def front_rotation(tilt=(0, 0, 0)):
    return (Rotation.from_euler('xyz', tilt, degrees=True)
            * Rotation.from_euler('x', 180, degrees=True)).as_rotvec()


@pytest.mark.parametrize('tilt,z', [((0, 0, 0), .4), ((25, 30, -45), .3),
                                   ((-40, 10, 90), .7), ((10, -25, 180), 1.1)])
@pytest.mark.parametrize('dist', [np.zeros(5), np.array([-.06, .04, .001, -.002, 0])])
def test_exact_pose_with_distortion_and_front_on_singularity(tilt, z, dist):
    r = front_rotation(tilt)
    t = np.array([0., 0., z])
    corners = cv2.projectPoints(square_points(.025), r, t, K, dist)[0]
    candidates = pose_candidates(corners, .025, K, dist)
    assert candidates
    best = candidates[0]
    assert np.linalg.norm(best.tvec - t) < 1e-6
    assert (Rotation.from_rotvec(best.rvec).inv() * Rotation.from_rotvec(r)).magnitude() < 1e-5


@pytest.mark.parametrize('index', [0, 10, 60, 120])
def test_rendered_two_markers_quantitative(index):
    image, Kdemo, truth = demo_frame(index)
    observations, timing = MarkerTracker(Kdemo, np.zeros(5)).process(image, index / 30)
    assert {o.marker_id for o in observations} == {11, 21}
    for o in observations:
        r, t = next((r, t) for i, r, t in truth if i == o.marker_id)
        assert o.state in ('TRACKED', 'AMBIGUOUS')
        assert np.linalg.norm(o.pose.tvec - t) < .005
        angle_deg = np.degrees((Rotation.from_rotvec(r).inv()
                               * Rotation.from_rotvec(o.pose.rvec)).magnitude())
        assert angle_deg < 3
    assert timing['detect_ms'] >= 0 and timing['pose_ms'] >= 0


@pytest.mark.parametrize('yaw', [0, 90, 180, 270])
def test_id_and_canonical_corner_order_survive_image_rotation(yaw):
    r, t = front_rotation((20, 30, yaw)), np.array([.03, -.01, .3])
    image = render_markers(K, (1280, 720), [(12, r, t)])
    observations, _ = MarkerTracker(K, np.zeros(5)).process(image, 0)
    assert len(observations) == 1 and observations[0].marker_id == 12
    pose = observations[0].pose
    assert np.linalg.norm(pose.tvec - t) < .005
    assert np.degrees((Rotation.from_rotvec(r).inv() * Rotation.from_rotvec(pose.rvec)).magnitude()) < 3


def test_black_border_dimension_controls_scale_not_white_plate():
    r, t = front_rotation((15, -20, 0)), np.array([.02, .01, .5])
    corners = cv2.projectPoints(square_points(.025), r, t, K, np.zeros(5))[0]
    right = pose_candidates(corners, .025, K, np.zeros(5))[0]
    wrong = pose_candidates(corners, .030, K, np.zeros(5))[0]
    assert np.allclose(right.tvec, t, atol=1e-7)
    assert np.allclose(wrong.tvec, 1.2 * t, atol=1e-7)


def test_unknown_tiny_and_duplicate_markers_do_not_get_valid_poses():
    tracker = MarkerTracker(K, np.zeros(5))
    corners = np.array([[100, 100], [180, 100], [180, 180], [100, 180]])
    assert tracker.estimate(3, corners, 0).state == 'UNKNOWN_ID'
    assert tracker.estimate(11, corners, 0, duplicate=True).state == 'DUPLICATE_ID'
    small = tracker.estimate(11, corners / 10, 0)
    assert small.state == 'TOO_SMALL' and small.pose is None
    r = front_rotation((20, 30, 0))
    image = render_markers(K, (1280, 720), [(11, r, np.array([-.06, 0, .4])),
                                           (11, r, np.array([.06, 0, .4]))])
    observations, _ = tracker.process(image, 1)
    assert len(observations) == 2
    assert all(o.state == 'DUPLICATE_ID' and not o.valid for o in observations)


def test_blank_occlusion_drops_history_and_axes_pose():
    frame, Kdemo, _ = demo_frame(0)
    tracker = MarkerTracker(Kdemo, np.zeros(5))
    observations, _ = tracker.process(frame, 0)
    assert observations and tracker.previous
    observations, _ = tracker.process(np.full_like(frame, 255), 1 / 30)
    assert not observations
    assert tracker.previous == {}


def test_planar_ambiguity_is_not_upgraded_by_temporal_selection():
    tracker = MarkerTracker(K, np.zeros(5))
    r, t = front_rotation((20, 0, 0)), np.array([0., 0., 1.0])
    corners = cv2.projectPoints(square_points(.025), r, t, K, np.zeros(5))[0]
    first = tracker.estimate(11, corners, 0)
    second = tracker.estimate(11, corners, 1 / 30)
    assert first.state == second.state == 'AMBIGUOUS'
    assert not first.valid and not second.valid
    assert first.branch_angle_deg > 10 and first.branch_gap_px < .25


def test_calibration_requires_consistent_resolution_and_valid_parameters(tmp_path):
    path = tmp_path / 'calibration.npz'
    np.savez(path, K=K, dist=np.zeros(5), image_size=[1280, 720])
    calibration = Calibration.load(path)
    assert not calibration.assumed_size
    with pytest.raises(ValueError, match='differs'):
        calibration.for_frame((640, 360))
    smallK, _ = calibration.for_frame((640, 360), allow_resize=True)
    assert np.allclose(smallK[:2], K[:2] / 2)
    with pytest.raises(ValueError, match='aspect ratio'):
        calibration.for_frame((640, 480), allow_resize=True)
    with pytest.raises(ValueError, match='conflicts'):
        Calibration.load(path, [640, 480])
    np.savez(path, K=K, dist=np.zeros(5))
    assert Calibration.load(path).assumed_size
    assert not Calibration.load(path, [1280, 720]).assumed_size
    np.savez(path, K=K * np.nan, dist=np.zeros(5))
    with pytest.raises(ValueError, match='intrinsic'):
        Calibration.load(path)


def test_headless_cli_records_every_frame_and_metadata(tmp_path):
    root = Path(__file__).resolve().parents[1]
    csv_path, snapshot = tmp_path / 'poses.csv', tmp_path / 'view.png'
    result = subprocess.run([sys.executable, str(root / 'marker_tracker.py'), '--demo', '--no-display',
                             '--frames', '5', '--csv', str(csv_path), '--snapshot', str(snapshot)],
                            cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10
    assert {int(row['frame']) for row in rows} == set(range(5))
    assert {row['time_basis'] for row in rows} == {'SYNTHETIC'}
    assert all(row['z_m'] and float(row['z_m']) > 0 for row in rows)
    metrics = json.loads(csv_path.with_suffix('.metrics.json').read_text())
    assert metrics['frames'] == 5 and metrics['black_side_mm'] == 25
    assert cv2.imread(str(snapshot)) is not None
