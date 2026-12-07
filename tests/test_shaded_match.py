import numpy as np

from tracker.shaded_match import refine_translation
from tracker.shaded_render import ShadedMesh, render_shaded


def test_shaded_template_recovers_image_shift():
    body = np.array([[-.04, -.06, 0], [.04, -.06, 0],
                     [.04, .06, 0], [-.04, .06, 0]])
    button = np.array([[-.012, -.015, -.002], [.012, -.015, -.002],
                       [.012, .015, -.002], [-.012, .015, -.002]])
    vertices = np.vstack((body, button)).astype(np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    albedo = np.array([[200, 180, 70], [200, 180, 70],
                       [20, 20, 20], [20, 20, 20]], np.float32)
    mesh = ShadedMesh(vertices, faces, albedo)
    camera = np.array([[300., 0, 160.], [0, 300., 120.], [0, 0, 1.]])
    distortion = np.zeros(5)
    region = (0, 0, 220, 180)
    pose = np.array([0., 0., 0., 0., 0., .6])
    shifted = pose.copy()
    shifted[3:5] = [.012, -.006]
    actual, _ = render_shaded(mesh, shifted[:3], shifted[3:], camera, distortion, region)
    shift, before, after = refine_translation(actual, mesh, pose, camera,
                                               distortion, region, 10)
    assert abs(shift[0]-6) <= 2
    assert abs(shift[1]+3) <= 2
    assert after < before
