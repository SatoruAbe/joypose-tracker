import numpy as np

from tracker.visual_inertial_ekf import VisualInertialEKF


def test_constant_acceleration_and_visual_ray():
    filt = VisualInertialEKF([0, 0, .7])
    for tick in range(1, 11):
        filt.predict(tick*.02, [1, 0, 0])
    assert 0 < filt.position[0] < .03
    assert filt.update_ray(.2, [.1, 0], sigma_px=4.)
    assert filt.position[0] > .02
    assert np.all(np.linalg.eigvalsh(filt.covariance) >= -1e-12)


def test_outlier_rejected_and_depth_not_reset_by_ray():
    filt = VisualInertialEKF([0, 0, .7])
    assert not filt.update_ray(0, [1, 1])
    assert filt.last_rejection == "innovation"
    assert np.isclose(filt.position[2], .7)
    assert filt.status(.3) == "IMU_LOST"
    assert filt.update_ray(.3, [.02, 0], sigma_px=10.)
    assert abs(filt.position[2]-.7) < .001
    assert not filt.update_depth(.3, 1.5)


def test_camera_updates_estimate_residual_acceleration_bias():
    filt = VisualInertialEKF([0, 0, 1.])
    for tick in range(1, 101):
        time_s = tick*.01
        filt.predict(time_s, [.4, 0, 0])
        if tick % 5 == 0:
            assert filt.update_ray(time_s, [0, 0], sigma_px=4.)
    assert filt.state[6] > .05
    assert np.isfinite(filt.state).all()
    assert np.all(np.linalg.eigvalsh(filt.covariance) >= -1e-12)


def test_long_loss_remains_finite_and_reacquires_ray():
    filt = VisualInertialEKF([0, 0, .7])
    for tick in range(1, 501):
        filt.predict(tick*.02, [2, -1, 3])
    assert np.isfinite(filt.state).all()
    assert .35 <= filt.position[2] <= 1.05
    assert filt.status(10.) == "IMU_LOST"
    for attempt in range(2):
        assert not filt.reacquire_ray(10.+attempt*.03, [.3, .1])
    assert filt.reacquire_ray(10.06, [.3, .1])
    np.testing.assert_allclose(filt.position[:2]/filt.position[2], [.3, .1])


def test_reacquisition_requires_distinct_recent_frames():
    filt = VisualInertialEKF([0, 0, .7])
    for _ in range(5):
        assert not filt.reacquire_ray(1., [.3, .1])
    assert not filt.reacquire_ray(1.03, [.3, .1])
    # A long gap discards earlier sightings.
    assert not filt.reacquire_ray(2., [.3, .1])
    assert not filt.reacquire_ray(2.03, [.3, .1])
    assert filt.reacquire_ray(2.06, [.3, .1])
