import cv2
import numpy as np

from tracker.color_constraint import (purple_region, purple_candidates,
                                      align_pose_xy_to_color,
                                      projection_contains_color, color_outside_distances,
                                      purple_mask, yellow_mask, color_search_roi)
from tracker.translation_filter import TranslationFilter


def test_purple_region_finds_shell_but_rejects_tiny_spot():
    frame = np.zeros((240, 320, 3), np.uint8)
    cv2.rectangle(frame, (100, 60), (160, 190), (200, 50, 180), -1)
    contour = purple_region(frame)
    assert contour is not None
    assert cv2.boundingRect(contour)[2] > 50
    frame[:] = 0
    cv2.rectangle(frame, (100, 60), (105, 65), (200, 50, 180), -1)
    assert purple_region(frame) is None


def test_purple_region_accepts_a_diagonal_shell():
    frame = np.zeros((240, 320, 3), np.uint8)
    box = cv2.boxPoints(((160, 120), (130, 38), 35)).astype(np.int32)
    cv2.fillConvexPoly(frame, box, (200, 50, 180))
    contour = purple_region(frame)
    assert contour is not None
    assert cv2.contourArea(contour) > 3500


def test_relaxed_purple_threshold_and_bounded_search_roi():
    frame = np.zeros((200, 220, 3), np.uint8)
    cv2.rectangle(frame, (30, 40), (90, 140), (100, 55, 83), -1)
    assert purple_mask(frame).sum() > 4000
    contour = purple_region(frame)
    assert contour is not None
    x, y, w, h = color_search_roi(contour, frame.shape, padding=20)
    assert x <= 30 and y <= 40 and x + w >= 90 and y + h >= 140
    assert w < frame.shape[1] and h < frame.shape[0]


def test_yellow_hue_gate_rejects_skin_like_color():
    frame = np.zeros((120, 240, 3), np.uint8)
    frame[20:100, 20:100] = (0, 190, 250)
    frame[20:100, 140:220] = (80, 100, 130)
    mask = yellow_mask(frame)
    assert mask[40:80, 40:80].mean() > .95
    assert mask[40:80, 160:200].mean() == 0


def test_purple_candidates_keep_occluded_shell_but_reject_thin_clothing_mark():
    frame = np.zeros((240, 320, 3), np.uint8)
    shell = np.array([[30, 30], [110, 30], [110, 65], [65, 65],
                      [65, 105], [30, 105]], np.int32)
    cv2.fillPoly(frame, [shell], (200, 50, 180))
    cv2.rectangle(frame, (170, 150), (245, 169), (200, 50, 180), -1)
    boxes = [cv2.boundingRect(c) for c in purple_candidates(frame)]
    assert any(x < 120 and w >= 75 for x, y, w, h in boxes)
    assert all(x < 120 for x, y, w, h in boxes)


def test_purple_region_prefers_nearby_controller_over_larger_background():
    frame = np.zeros((240, 320, 3), np.uint8)
    cv2.rectangle(frame, (20, 60), (100, 140), (200, 50, 180), -1)
    cv2.rectangle(frame, (220, 80), (260, 140), (200, 50, 180), -1)
    contour = purple_region(frame, expected_center=np.array([240, 110]))
    assert contour is not None and cv2.boundingRect(contour)[0] > 200
    assert purple_region(frame, expected_center=np.array([500, 110]),
                         max_distance_px=100) is None


def test_color_alignment_moves_only_until_model_contains_color():
    model = np.array([[100, 80], [140, 80], [140, 120], [100, 120]], np.float32)
    color = np.array([[120, 80], [160, 80], [160, 120], [120, 120]], np.int32)
    camera = np.array([[1000, 0, 100], [0, 1000, 100], [0, 0, 1]], float)
    pose, before = align_pose_xy_to_color([0, 0, 0, 0, 0, .7], model,
                                          color, camera, np.zeros(5))
    assert np.isclose(before, 20)
    assert np.isclose(pose[3], .014)
    assert np.isclose(pose[5], .7)
    assert projection_contains_color(color.astype(np.float32), color)
    oversized = np.array([[85, 50], [195, 50], [195, 150], [85, 150]], np.float32)
    assert projection_contains_color(oversized, color)
    unchanged, shift = align_pose_xy_to_color([0, 0, 0, 0, 0, .7],
                                               oversized, color, camera, np.zeros(5))
    assert shift == 0 and np.allclose(unchanged[3:], [0, 0, .7])
    too_small = np.array([[130, 90], [145, 90], [145, 105], [130, 105]], np.float32)
    assert not projection_contains_color(too_small, color)


def test_color_outside_distance_respects_model_polygon():
    model = np.array([[0, 0], [20, 0], [20, 20], [0, 20]], np.float32)
    distances = color_outside_distances(model, [[10, 10], [24, 10]])
    assert np.isclose(distances[0], 0)
    assert np.isclose(distances[1], 4)


def test_color_update_preserves_depth_and_reanchors_prediction():
    tracker = TranslationFilter()
    tracker.step(0., [0, 0, 0], [0, 0, .7])
    tracker.step(.1, [0, 0, 0])
    position = tracker.correct_xy_from_color(.1, [.04, -.01])
    assert np.allclose(position, [.04, -.01, .7])
    assert tracker.last_visual_time == .1
