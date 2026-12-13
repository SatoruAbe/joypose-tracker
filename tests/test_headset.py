from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tracker.headset import HeadsetTracker
from tracker.markers import square_points


@pytest.mark.parametrize('marker_id', [2, 3])
def test_side_alone_recovers_hidden_front_frame(marker_id):
    layout = Path(__file__).resolve().parents[1] / 'configs/headset_marker_layout.json'
    tracker = HeadsetTracker(layout)
    spec = tracker.config['markers'][marker_id - 1]
    K = np.array([[1400., 0., 640.], [0., 1400., 360.], [0., 0., 1.]])
    dist = np.zeros(5)
    marker_rotation = Rotation.from_euler('xyz', [155, 15, 12], degrees=True).as_matrix()
    marker_position = np.array([.04, .02, .45])
    corners = cv2.projectPoints(
        square_points(.025), Rotation.from_matrix(marker_rotation).as_rotvec(),
        marker_position, K, dist)[0].reshape(4, 2)
    result = tracker.observe({marker_id: corners}, 1., K, dist)
    assert result is not None
    expected_R = marker_rotation @ spec['rotation'].T
    expected_t = marker_position - expected_R @ spec['offset_m']
    assert np.allclose(result['R'], expected_R, atol=1e-6)
    assert np.allclose(result['position'], expected_t, atol=1e-6)
    assert tracker.observe({}, 1.03, K, dist) is None
