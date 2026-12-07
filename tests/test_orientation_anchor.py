import numpy as np
from scipy.spatial.transform import Rotation

from tracker.orientation_anchor import VisualOrientationAnchor


def test_visual_orientation_correction_is_carried_into_future_imu_frames():
    anchor = VisualOrientationAnchor(gain=.5)
    imu = Rotation.from_euler("z", 6, degrees=True).as_matrix()
    visual = Rotation.identity().as_matrix()
    accepted, angle = anchor.update(.1, imu, visual)
    assert accepted and np.isclose(angle, 6)
    next_imu = Rotation.from_euler("z", 8, degrees=True).as_matrix()
    corrected = Rotation.from_matrix(anchor.predict(next_imu))
    assert np.isclose(corrected.as_euler("xyz", degrees=True)[2], 5)


def test_implausible_visual_orientation_cannot_reset_imu_anchor():
    anchor = VisualOrientationAnchor()
    bad = Rotation.from_euler("x", 90, degrees=True).as_matrix()
    accepted, angle = anchor.update(.1, np.eye(3), bad)
    assert not accepted and np.isclose(angle, 90)
    assert anchor.last_update_s is None
    assert np.allclose(anchor.predict(np.eye(3)), np.eye(3))
