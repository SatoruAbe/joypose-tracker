import numpy as np
from scipy.spatial.transform import Rotation

from tracker.imu_orientation import cad_front_anchor, FRONT_CAD_FRAME_CHANGE


def test_cad_bumper_positive_y_points_up_in_front_camera_view():
    rotation = cad_front_anchor(np.eye(3))
    bumper_direction = rotation @ np.array([0., 1., 0.])
    assert np.allclose(bumper_direction, [0, -1, 0], atol=1e-12)
    button_direction = rotation @ np.array([0., 0., 1.])
    assert np.allclose(button_direction, [0, 0, -1], atol=1e-12)


def test_front_frame_change_preserves_old_camera_motion():
    visual = Rotation.from_rotvec([.1, -.08, .03]).as_matrix()
    relative = Rotation.from_rotvec([.2, .05, -.1]).as_matrix()
    old = Rotation.from_euler("z", np.pi).as_matrix() @ visual @ relative
    anchor = cad_front_anchor(visual)
    new = anchor @ FRONT_CAD_FRAME_CHANGE.T @ relative @ FRONT_CAD_FRAME_CHANGE
    assert np.allclose(new, old @ FRONT_CAD_FRAME_CHANGE, atol=1e-12)
