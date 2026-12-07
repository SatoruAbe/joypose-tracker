import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from imu_guided_match import partial_pose_from_color
from optical_only import MESHES, outline


def test_partial_color_is_contained_without_changing_prior_depth():
    previous = np.array([np.pi, 0., 0., -.07, .095, .7])
    projected = outline(MESHES[0], previous)
    x, y, width, height = cv2.boundingRect(projected.astype(np.float32))
    cx, cy = x + width // 2, y + height // 2
    color = np.array([[[cx-15, cy-30]], [[cx+15, cy-30]],
                      [[cx+15, cy+30]], [[cx-15, cy+30]]], np.int32)
    orientation = Rotation.from_rotvec(previous[:3]).as_matrix()
    candidate = partial_pose_from_color(color, MESHES[0], orientation, previous)
    assert candidate is not None
    assert candidate[2] < .5  # Partial visibility is not a full CAD fit.
    assert candidate[3] >= .9
    assert candidate[0][5] == previous[5]
    assert partial_pose_from_color(color, MESHES[0], orientation, None) is None
