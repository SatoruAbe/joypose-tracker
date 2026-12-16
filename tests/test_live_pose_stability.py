from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from benchmark_pose_stability import anchor, headset, joycon
from tracker.marker_joycon import MarkerJoyConFusion


def test_exposure_interpolation_and_delayed_visual_correction_keep_actual_imu_motion():
    tracker = MarkerJoyConFusion(dict(gyro_to_body=np.eye(3).tolist()))
    a = Rotation.from_euler('x', 3, degrees=True).as_matrix()
    b = a @ Rotation.from_euler('y', 2, degrees=True).as_matrix()
    c = b @ Rotation.from_euler('z', 3, degrees=True).as_matrix()
    tracker.history = deque([(1., a), (1.01, b), (1.02, c)], maxlen=400)
    tracker.R = c.copy()
    timed = tracker.rotation_at(1.005)
    np.testing.assert_allclose(timed, a @ Rotation.from_euler('y', 1, degrees=True).as_matrix(), atol=1e-12)
    delta = Rotation.from_euler('z', -1, degrees=True).as_matrix()
    tracker.keep_imu_history(timed, delta @ timed, 1.005)
    assert [t for t, _ in tracker.history] == [1., 1.005, 1.01, 1.02]
    np.testing.assert_allclose(tracker.history[0][1], a, atol=1e-12)
    np.testing.assert_allclose(tracker.history[2][1], delta @ b, atol=1e-12)
    np.testing.assert_allclose(tracker.R, delta @ c, atol=1e-12)
    for _ in range(300):
        tracker.keep_imu_history(timed, delta @ timed, 1.005)
    np.testing.assert_allclose(tracker.R.T @ tracker.R, np.eye(3), atol=1e-10)
    assert tracker.rotation_at(.95) is None
    assert tracker.rotation_at(1.2) is None


def test_static_noise_and_moving_joycon_limits():
    static = joycon(False)
    moving = joycon(True)
    assert static['angular_step_rms_deg'] < .042
    assert static['position_step_rms_mm'] < 1.0
    assert moving['rotating_error_rms_deg'] < .70
    assert moving['moving_position_error_rms_mm'] < 10.


def test_headset_pose_and_shared_hand_anchor_reject_stationary_jitter():
    assert headset(False)['angular_step_rms_deg'] < 3.0
    assert headset(True)['moving_error_rms_deg'] < 4.8
    assert anchor()['both_hands_origin_step_rms_mm'] < 2.5
