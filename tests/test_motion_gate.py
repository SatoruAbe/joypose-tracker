import numpy as np
from tracker.motion_gate import MotionGate


def test_short_inertial_prediction_and_expiry():
    gate = MotionGate(max_age=0.35)
    gate.update(0.0, [100, 100])
    gate.update(0.1, [110, 100])
    prediction, radius = gate.predict(0.2, [2, 0], 1000)
    assert prediction[0] > 110
    assert np.isfinite(prediction).all()
    assert 55 < radius < 220
    assert gate.predict(0.5, [0, 0], 1000) is None


def test_metric_search_radius_stays_between_10_and_50_mm():
    gate = MotionGate(min_radius_m=.01, max_radius_m=.05)
    gate.update(0.0, [100, 100])
    for dt in (.033, .1, .25, .35):
        _, pixels = gate.predict(dt, [0, 0], 2000)
        assert 10 <= pixels / 2000 * 1000 <= 50


def test_acceleration_expands_search_to_300_mm():
    gate = MotionGate(min_radius_m=.01, max_radius_m=.3,
                      accel_radius_gain_s2=.045, center_accel_scale=.3)
    gate.update(0.0, [100, 100])
    _, quiet = gate.predict(.033, [0, 0, 0], 1000)
    _, moving = gate.predict(.033, [6, 0, 0], 1000)
    assert 10 < quiet < 50
    assert 200 < moving <= 300


def test_tight_acceleration_radius_stays_10_to_25_mm():
    gate = MotionGate(min_radius_m=.01, max_radius_m=.025,
                      accel_radius_gain_s2=.002, center_accel_scale=.3)
    gate.update(0., [0, 0])
    _, quiet = gate.predict(.033, [0, 0, 0], 1000)
    _, moving = gate.predict(.033, [6, 0, 0], 1000)
    assert 10 < quiet < moving <= 25


def test_fixed_radius_is_independent_of_acceleration_and_age():
    gate = MotionGate(min_radius_m=.1, max_radius_m=.1,
                      center_accel_scale=.3)
    gate.update(0., [0, 0])
    for age in (.033, .15, .34):
        for acceleration in ([0, 0, 0], [12, -9, 3]):
            _, radius_px = gate.predict(age, acceleration, 2000)
            assert np.isclose(radius_px, 200)
