import numpy as np

from tracker.translation_filter import TranslationFilter


def test_rejects_large_depth_jump_and_expires_prediction():
    tracker = TranslationFilter(max_prediction_age=.1)
    first, status = tracker.step(0., [0, 0, 0], [0, 0, .7])
    assert status == "VISION"
    jumped, status = tracker.step(.033, [0, 0, 0], [0, 0, 1.3])
    assert status == "XY_ONLY"
    assert np.allclose(jumped, first)
    lost, status = tracker.step(.15, [0, 0, 0])
    assert lost is None and status == "LOST"


def test_does_not_reacquire_a_remote_false_depth():
    tracker = TranslationFilter(max_prediction_age=.1)
    tracker.step(0., [0, 0, 0], [0, 0, .7])
    tracker.step(.05, [0, 0, 0], [0, 0, 1.4])
    position, status = tracker.step(.15, [0, 0, 0], [0, 0, 1.4])
    assert status == "XY_ONLY" and np.isclose(position[2], .7)
    position, status = tracker.step(.18, [0, 0, 0], [0, 0, .71])
    assert status == "VISION" and .7 < position[2] < .71


def test_imu_acceleration_predicts_short_motion():
    tracker = TranslationFilter()
    tracker.step(0., [0, 0, 0], [0, 0, .7])
    predicted, status = tracker.step(.1, [2, 0, 0])
    assert status == "PRED"
    assert np.allclose(predicted, [.01, 0, .7])


def test_acceleration_expands_image_plane_gate_but_not_depth_gate():
    tracker = TranslationFilter(max_radius_m=.3, accel_radius_gain_s2=.045,
                                center_accel_scale=.3)
    assert tracker.radius(.033, 0) < .05
    assert .2 < tracker.radius(.033, 6) <= .3
    assert tracker.max_depth_innovation_m == .05


def test_tight_gate_accepts_only_3d_motion_inside_radius():
    tracker = TranslationFilter(max_radius_m=.025, accel_radius_gain_s2=.002,
                                full_3d_radius_gate=True)
    tracker.step(0., [0, 0, 0], [0, 0, .7])
    _, status = tracker.step(.033, [0, 0, 0], [.009, 0, .709])
    assert status == "VISION"
    position, status = tracker.step(.066, [0, 0, 0], [.01, 0, .75])
    assert status == "XY_ONLY"
    assert position[2] < .72


def test_reacquisition_restores_only_image_plane_after_three_consistent_fits():
    tracker = TranslationFilter(max_prediction_age=.1, max_radius_m=.025,
                                full_3d_radius_gate=True)
    tracker.step(0., [0, 0, 0], [0, 0, .7])
    for time_s in (.15, .18):
        position, status = tracker.step(time_s, [0, 0, 0], [.3, 0, 1.4])
        assert position is None and status == "LOST"
    position, status = tracker.step(.21, [0, 0, 0], [.3, 0, 1.4])
    assert status == "REINIT_2D"
    assert np.isclose(position[2], .7)


def test_fixed_xy_gate_accepts_fast_motion_but_rejects_depth_jump():
    tracker = TranslationFilter(min_radius_m=.1, max_radius_m=.1,
                                max_depth_innovation_m=.025,
                                center_accel_scale=.3)
    assert all(np.isclose(tracker.radius(age, acceleration), .1)
               for age in (.033, .2, .35) for acceleration in (0, 10))
    tracker.step(0., [0, 0, 0], [0, 0, .7])
    position, status = tracker.step(.033, [0, 0, 0], [.06, 0, 1.4])
    assert status == "XY_ONLY"
    assert np.isclose(position[2], .7)
    assert position[0] > 0


def test_partial_color_match_updates_xy_without_claiming_depth():
    tracker = TranslationFilter(min_radius_m=.1, max_radius_m=.1)
    tracker.step(0., [0, 0, 0], [0, 0, .7])
    position, status = tracker.step(.033, [0, 0, 0],
                                    [.04, 0, .71], depth_allowed=False)
    assert status == "XY_ONLY"
    assert position[0] > 0
    assert np.isclose(position[2], .7)


def test_continuous_output_keeps_position_after_visual_loss_and_recovers():
    tracker = TranslationFilter(max_prediction_age=.1, continuous_output=True)
    tracker.step(0., [0, 0, 0], [0, 0, .7])
    position, status = tracker.step(.05, [2, 0, 0])
    assert status == "PRED" and position is not None
    position, status = tracker.step(.15, [2, 0, 0])
    assert status == "IMU_LOST" and np.isfinite(position).all()
    position, status = tracker.step(.4, [2, 0, 0])
    assert status == "IMU_LOST" and np.isfinite(position).all()
    assert position[0] > 0
    position, status = tracker.step(.43, [0, 0, 0], position.copy())
    assert status in ("VISION", "XY_ONLY") and position is not None
