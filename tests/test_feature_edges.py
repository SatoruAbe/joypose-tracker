import cv2
import numpy as np

from tracker.feature_edges import (feature_residuals, projected_boundaries,
                                   edge_distance_in_roi)
from tracker.feature_edges import group_weight


def test_projected_component_edges_prefer_correct_translation():
    angle = np.linspace(0, 2*np.pi, 32, endpoint=False)
    circle = np.column_stack((.015*np.cos(angle), .015*np.sin(angle),
                              np.zeros_like(angle))).astype(float)
    features = [("FaceButton0", circle)]
    camera = np.array([[400., 0, 160.], [0, 400., 120.], [0, 0, 1.]])
    distortion = np.zeros(5)
    true_pose = np.array([np.pi, 0., 0., 0., 0., .6])
    image = np.zeros((240, 320), np.uint8)
    boundary = projected_boundaries(features, true_pose, camera, distortion, 64)[0][1]
    cv2.polylines(image, [np.round(boundary).astype(np.int32)], True, 255, 2)
    distance = cv2.distanceTransform(255-image, cv2.DIST_L2, 3)
    correct = feature_residuals(distance, features, true_pose, camera, distortion, 64)
    shifted = feature_residuals(distance, features,
                                true_pose + [0, 0, 0, .02, 0, 0], camera,
                                distortion, 64)
    assert correct.mean() < shifted.mean()


def test_front_buttons_only_when_front_faces_camera():
    assert group_weight("FaceButton0", np.diag([1, -1, -1])) == 1
    assert group_weight("FaceButton0", np.eye(3)) == 0


def test_color_roi_excludes_unrelated_image_edges():
    edges = np.zeros((80, 100), np.uint8)
    edges[20, 20] = 255
    edges[20, 70] = 255
    distance = edge_distance_in_roi(edges, (10, 10, 30, 30))
    assert distance[20, 22] < 3
    assert distance[20, 70] == 12
    assert distance[20, 39] == 12
