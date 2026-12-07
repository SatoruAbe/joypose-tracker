import cv2
import numpy as np
from tracker.color import HSVRange, mask_and_regions
from tracker.config import DEFAULT, color_range
from tracker.model import box_mesh, load_mesh
from tracker.pose import estimate_pose, silhouette


def test_color_components():
    image = np.zeros((100, 100, 3), np.uint8)
    image[20:60, 20:50] = (255, 0, 0)
    mask, boxes = mask_and_regions(image, HSVRange((100, 100, 100), (130, 255, 255)), 100)
    assert boxes == [(20, 20, 30, 40)]
    assert np.count_nonzero(mask) == 1200


def test_reference_colors_are_separate():
    image = np.zeros((100, 220, 3), np.uint8)
    image[10:90, 10:90] = cv2.cvtColor(np.uint8([[[150, 200, 200]]]), cv2.COLOR_HSV2BGR)[0, 0]
    image[10:90, 130:210] = cv2.cvtColor(np.uint8([[[25, 200, 200]]]), cv2.COLOR_HSV2BGR)[0, 0]
    _, left = mask_and_regions(image, color_range(DEFAULT, 'left'))
    _, right = mask_and_regions(image, color_range(DEFAULT, 'right'))
    assert left == [(10, 10, 80, 80)]
    assert right == [(130, 10, 80, 80)]


def test_obj_units_and_triangles(tmp_path):
    path = tmp_path / 'part.obj'
    path.write_text('v 0 0 0\nv 100 0 0\nv 100 100 0\nv 0 100 0\nf 1 2 3 4\n')
    vertices, faces = load_mesh(path, 0.001)
    assert len(faces) == 2
    assert np.allclose(vertices[2], [0.1, 0.1, 0])


def test_synthetic_pose_translation():
    vertices, faces = box_mesh((0.035, 0.105, 0.025))
    K = np.array([[800., 0, 320], [0, 800., 240], [0, 0, 1]])
    dist = np.zeros(5)
    truth_r = np.array([0.15, -0.10, 0.20])
    truth_t = np.array([0.025, -0.015, 0.55])
    mask, _, _ = silhouette(vertices, faces, truth_r, truth_t, K, dist, (480, 640))
    initial = np.r_[truth_r, truth_t + [0.005, -0.005, 0.025]]
    result = estimate_pose(mask, vertices, faces, K, dist, initial, max_nfev=40)
    assert result is not None
    assert np.linalg.norm(result.tvec-truth_t) < 0.035
    assert result.score_px < 4
