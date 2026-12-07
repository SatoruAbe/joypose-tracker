import cv2
import numpy as np

from tracker.color_constraint import (purple_region, align_pose_xy_to_color,
                                      projection_fits_color)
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


def test_color_alignment_changes_xy_only_and_rejects_oversize_outline():
    model = np.array([[100, 80], [140, 80], [140, 120], [100, 120]], np.float32)
    color = np.array([[120, 80], [160, 80], [160, 120], [120, 120]], np.int32)
    camera = np.array([[1000, 0, 100], [0, 1000, 100], [0, 0, 1]], float)
    pose, before = align_pose_xy_to_color([0, 0, 0, 0, 0, .7], model,
                                          color, camera, np.zeros(5))
    assert np.isclose(before, 20)
    assert np.isclose(pose[3], .014)
    assert np.isclose(pose[5], .7)
    assert projection_fits_color(color.astype(np.float32), color)
    oversized = np.array([[85, 50], [195, 50], [195, 150], [85, 150]], np.float32)
    assert not projection_fits_color(oversized, color)


def test_color_update_preserves_depth_and_reanchors_prediction():
    tracker = TranslationFilter()
    tracker.step(0., [0, 0, 0], [0, 0, .7])
    tracker.step(.1, [0, 0, 0])
    position = tracker.correct_xy_from_color(.1, [.04, -.01])
    assert np.allclose(position, [.04, -.01, .7])
    assert tracker.last_visual_time == .1
