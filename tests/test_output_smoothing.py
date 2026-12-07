import numpy as np

from tracker.output_smoothing import AdaptivePositionSmoother


def test_reduces_stationary_jitter_and_isolated_jump():
    rng = np.random.default_rng(3)
    raw = rng.normal(0, .003, (120, 3))
    raw[60, 0] += .03
    smoother = AdaptivePositionSmoother()
    output = np.array([smoother.step(i/30, value)
                       for i, value in enumerate(raw)])
    assert np.std(output[:50, 0]) < np.std(raw[:50, 0])
    assert abs(output[60, 0]) < abs(raw[60, 0])*.7


def test_follows_steady_motion_without_large_lag():
    smoother = AdaptivePositionSmoother()
    output = []
    for frame in range(100):
        x = max(0., (frame-20)/30*.2)
        output.append(smoother.step(frame/30, [x, 0., .7])[0])
    assert abs(output[70]-(70-20)/30*.2) < .01


def test_does_not_create_larger_jump_from_velocity_prediction():
    smoother = AdaptivePositionSmoother()
    raw = [np.array([0., 0., .7]), np.array([.018, 0., .7]),
           np.array([.018, 0., .7])]
    result = [smoother.step(i/30, value) for i, value in enumerate(raw)]
    assert np.linalg.norm(result[2]-result[1]) <= .00501
