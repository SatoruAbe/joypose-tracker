import numpy as np
from scipy.spatial.transform import Rotation

from tracker.steamvr import RoomAlignment


def test_optical_translation_preserves_hand_offset_from_ivry_head():
    alignment = RoomAlignment()
    marker_rotation = Rotation.from_euler("xy", [160, 15], degrees=True).as_matrix()
    head = {"R": marker_rotation, "position": np.array([0.1, -0.2, 0.9])}
    hmd_rotation = Rotation.from_euler("y", 25, degrees=True).as_matrix()
    hmd = np.column_stack((hmd_rotation, [0., 1.65, 0.]))
    for i in range(24):
        alignment.add_sample(head, hmd, i / 30)

    initial_rotation = alignment.transform[0].copy()
    head["position"] += [0.12, 0.05, 0.55]
    for i in range(3):
        alignment.update_anchor(head, hmd, 1 + i / 30)

    rotation, translation = alignment.transform
    np.testing.assert_allclose(rotation, initial_rotation)
    eye = head["position"] - 0.075 * marker_rotation[:, 2]
    for offset in ([-0.18, -0.3, -0.25], [0.18, -0.3, -0.25]):
        hand = eye + marker_rotation @ np.diag([-1., 1., -1.]) @ offset
        actual = hmd_rotation.T @ (rotation @ hand + translation - hmd[:, 3])
        np.testing.assert_allclose(actual, offset, atol=1e-7)

    alignment.observe(None, 2)
    np.testing.assert_array_equal(alignment.transform[1], translation)
