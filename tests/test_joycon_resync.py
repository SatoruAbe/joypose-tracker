import copy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from benchmark_pose_stability import CFG, D, K, project
from tracker.marker_imu import GYRO_SCALE
from tracker.marker_joycon import MarkerJoyConFusion, restore_fusion


def yaw(degrees):
    return Rotation.from_euler('y', degrees, degrees=True).as_matrix()


def distance(a, b):
    return np.rad2deg(Rotation.from_matrix(a @ b.T).magnitude())


def hand():
    config = dict(CFG['sides']['left'], gyro_to_body=np.eye(3).tolist(), gyro_bias_raw=[0, 0, 0])
    return MarkerJoyConFusion(config)


def images(body, R, faces=('front', 'right')):
    corners = {}
    for s in body.config['markers']:
        if s['face'] in faces:
            t = np.array([.015, -.01, .62]) + R @ s['offset_m']
            corners[s['id']] = project(body.config['marker_side_m'], R @ np.array(s['rotation']), t)
    return corners


def test_two_real_projected_faces_recover_after_occlusion_without_output_snap():
    body = hand()
    truth = yaw(135)
    b = images(body, truth)
    assert body.observe(b, 0, K, D)
    for i in range(281):
        t = i * .005
        body.imu(t, t, np.array([0, np.deg2rad(25), 0]) / GYRO_SCALE, np.zeros(3))
    assert distance(body.R, truth) == pytest.approx(35, abs=.1)
    # Stop the artificial bias at reappearance. The drift stays until recovery.
    i = 281
    for frame in range(4):
        exposure = 1.401 + frame / 30
        while i * .005 <= exposure + .023:
            t = i * .005
            body.imu(t, t, np.zeros(3), np.zeros(3))
            i += 1
        now = body.last_received
        before = body.output(now)['R']
        assert body.observe(b, exposure, K, D)
        after = body.output(now)['R']
        assert distance(before, after) < .0001
        assert body.resync_count == int(frame == 3)
    assert body.resync_last_deg == pytest.approx(35, abs=.1)
    assert sorted(t for t, _ in body.history) == [t for t, _ in body.history]
    assert distance(body.R, truth) < .01
    assert distance(body.output(now+.175)['R'], truth) == pytest.approx(17.5, abs=.12)
    assert distance(body.output(now+.350)['R'], truth) < .01
    clone = restore_fusion(copy.deepcopy(body.dump()))
    np.testing.assert_allclose(clone.output(now+.15)['R'], body.output(now+.15)['R'])
    np.testing.assert_allclose(body.position, [.015, -.01, .62], atol=1e-5)


def test_one_face_never_resyncs():
    body = hand()
    r = yaw(135)
    frames = images(body, r, ('front',))
    assert body.observe(images(body, r), 0., K, D)
    body.R = yaw(28) @ body.R
    for i in range(1, 33):
        now = i * .01
        body.imu(now, now, np.zeros(3), np.zeros(3))
        if i % 4 == 0:
            assert body.observe(frames, now, K, D)
    assert body.resync_count == 0
    assert distance(body.R, r) > 20


@pytest.mark.parametrize('interruption', ['bad_fit', 'other_turn', 'no_frame', 'too_far_apart'])
def test_unreliable_or_nonconsecutive_frames_do_not_confirm(interruption, monkeypatch):
    body = hand()
    truth = yaw(135)
    body.observe(images(body, truth), 0., K, D)
    body.R = yaw(35) @ body.R
    for i in range(7):
        elapsed = .001 + i*.04 + (.16 if interruption == 'too_far_apart' and i >= 3 else 0.)
        body.last_imu = body.last_received = elapsed
        body.history.append((elapsed, body.R.copy()))
        measured, error = truth, .05
        if i in (2, 5) and interruption == 'bad_fit':
            error = 1.6
        if i in (2, 5) and interruption == 'other_turn':
            measured = yaw(-25) @ truth
        pose = (measured, np.array([.015, -.01, .62]), error, True, 0.)
        missing = (interruption == 'no_frame' and i in (2, 5))
        monkeypatch.setattr('tracker.marker_joycon.cube_pose',
                            lambda *args, **kw: None if missing else pose)
        body.observe({}, elapsed, K, D)
        # For the long-gap case stop after three observations on either side.
        if interruption == 'too_far_apart' and i == 5:
            break
    assert body.resync_count == 0


def test_unbracketed_fast_turn_is_not_used_for_resync_but_short_still_lag_is():
    body = hand()
    body.R = np.eye(3)
    body.last_imu = body.last_received = 1.
    body.history.append((1., body.R))
    body.omega = np.array([0., 4., 0.])
    p = body.timed_gyro(1.012)
    assert body.recovery_prediction(p, 1.012) is None
    body.omega = np.array([0., .2, 0.])
    np.testing.assert_allclose(body.recovery_prediction(p, 1.012), yaw(np.rad2deg(.2*.012)))
    assert body.recovery_prediction(p, 1.022) is None
    # Applying a correction from a slightly future camera frame must not
    # insert an out-of-order timestamp ahead of newly arriving gyro samples.
    body.keep_imu_history(p, yaw(25) @ p, 1.012)
    body.imu(1.005, 1.013, np.zeros(3), np.zeros(3))
    assert [t for t, _ in body.history] == [1., 1.005]
    assert distance(body.rotation_at(1.005), yaw(25)) < .001


def test_fast_turn_with_timestamp_offset_is_compared_at_exposure():
    body = hand()
    initial = yaw(135)
    body.observe(images(body, initial), 0., K, D)
    i = 0
    # 400 degrees/s and 60 ms delivery offset would look like 24 degrees of
    # drift if an observation were compared against the latest IMU pose.
    for frame in range(12):
        exposure = .101 + frame*.025
        while i*.005 <= exposure+.06:
            t = i*.005
            body.imu(t, t, np.array([0., np.deg2rad(400), 0.])/GYRO_SCALE, np.zeros(3))
            i += 1
        body.observe(images(body, yaw(400*exposure) @ initial), exposure, K, D)
        newest = body.output(body.last_imu)['R']
        assert distance(newest, yaw(400*body.last_imu) @ initial) < .01
    assert body.resync_count == 0


def test_gyro_assisted_ambiguous_solution_cannot_resync(monkeypatch):
    body = hand()
    truth = yaw(135)
    body.observe(images(body, truth), 0., K, D)
    body.R = yaw(35) @ body.R
    corners = images(body, truth)
    for i in range(1, 12):
        t = .028*i
        body.last_imu = body.last_received = t
        body.history.append((t, body.R.copy()))
        pose = (truth, np.array([.015, -.01, .62]), .05, True, 0.)
        monkeypatch.setattr('tracker.marker_joycon.cube_pose',
                            lambda *args, **kw: None if kw.get('independent_multi') else pose)
        assert body.observe(corners, t, K, D)
    assert body.resync_count == 0
    assert distance(body.R, truth) > 30


def test_discontinuity_restarts_confirmation():
    body = hand()
    truth = yaw(135)
    image = images(body, truth)
    body.observe(image, 0., K, D)
    for i in (1, 2, 3, 6, 7, 8):
        if i == 6:
            body.discontinuity()
        t = i*.04
        body.R = yaw(35) @ truth
        body.last_imu = body.last_received = t
        body.history.append((t, body.R.copy()))
        assert body.observe(image, t, K, D)
    assert body.resync_count == 0
