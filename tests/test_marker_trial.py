import numpy as np
from tracker.markers import Candidate, MarkerObservation
from record_marker_trial import summarize


def observation(x, state='TRACKED'):
    return MarkerObservation(11, np.zeros((4, 2)), state, 40,
                             Candidate(np.array([np.pi, 0., 0.]), np.array([x, 0., .4]), .2))


def test_absent_frames_in_denominator_and_no_jump_across_loss():
    result = summarize({0: [observation(0)], 1: [], 2: [observation(.2)],
                        3: [observation(.201)]}, [0., .03, .06, .09])
    left = result['markers']['11']
    assert left['detection_pct'] == 75
    assert left['accepted_pct'] == 75
    assert abs(left['max_adjacent_translation_mm'] - 1) < 1e-8
    assert left['flagged_steps'] == []
    assert result['markers']['21']['states'] == {'LOST': 4}


def test_ambiguous_is_detected_but_not_accepted_and_jump_is_only_a_flag():
    result = summarize({0: [observation(0, 'AMBIGUOUS')], 1: [observation(0)],
                        2: [observation(.03)]}, [0., .03, .06])
    left = result['markers']['11']
    assert left['detection_pct'] == 100
    assert abs(left['accepted_pct'] - 200 / 3) < 1e-8
    assert left['flagged_steps'][0]['frame'] == 2
