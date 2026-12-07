import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from tracker.color_template_bank import ColorTemplateBank, build_bank
from tracker.color_template_match import (draw_color_template, fit_color_template, template_affine,
                                          visible_color_fraction)
from tracker.shaded_render import ShadedMesh, render_shaded
from tracker.two_tone import template_two_tone


def test_flat_color_bank_roundtrip_and_synthetic_shift(tmp_path):
    body = np.array([[-.04, -.06, 0], [.04, -.06, 0],
                     [.04, .06, 0], [-.04, .06, 0]])
    button = np.array([[-.012, -.015, -.002], [.012, -.015, -.002],
                       [.012, .015, -.002], [-.012, .015, -.002]])
    mesh = ShadedMesh(np.vstack((body, button)).astype(np.float32),
                      np.array([[0, 1, 2], [0, 2, 3],
                                [4, 5, 6], [4, 6, 7]]),
                      np.array([[115, 45, 120], [115, 45, 120],
                                [20, 20, 20], [20, 20, 20]], np.float32))
    camera = np.array([[300., 0, 160.], [0, 300., 120.], [0, 0, 1.]])
    bank = build_bank(mesh, camera, subdivisions=1, size=128,
                      reference_depth=.6)
    path = tmp_path / "flat_color.npz"
    bank.save(path)
    bank = ColorTemplateBank.load(path, mesh)
    rotation = Rotation.from_euler("x", 180, degrees=True).as_matrix()
    template_id, roll, _ = bank.nearest(rotation, 1)[0]
    assert np.count_nonzero(bank.masks[template_id]) > 100
    center = np.array([172., 115.])
    affine = template_affine(128, center, 1., roll)
    image = cv2.warpAffine(bank.images[template_id], affine, (320, 240))
    mask = cv2.warpAffine(bank.masks[template_id], affine, (320, 240))
    contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    distance = cv2.distanceTransform(255-cv2.Canny(gray, 35, 95),
                                     cv2.DIST_L2, 3)
    prior = np.r_[Rotation.from_matrix(rotation).as_rotvec(),
                  [0., 0., .6]]
    fit = fit_color_template(contour, bank, rotation, camera, np.zeros(5),
                             image, distance, prior)
    assert fit is not None
    assert fit[2] < 5 and fit[3] > .8
    assert np.linalg.norm(fit[0][3:5]-[.024, -.01]) < .025
    assert 0 < fit[6] <= 1

    far_depth_prior = prior.copy()
    far_depth_prior[5] = .85
    recovered = fit_color_template(contour, bank, rotation, camera,
                                   np.zeros(5), image, distance,
                                   far_depth_prior)
    assert recovered is not None
    assert recovered[3] >= .8
    assert recovered[0][5] < far_depth_prior[5]

    # Partial shell visibility must lower color confidence without changing
    # camera distance or treating pixel area as a fixed threshold.
    half_mask = mask.copy()
    half_mask[:, :172] = 0
    partial = max(cv2.findContours(half_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    partial_fit = fit_color_template(partial, bank, rotation, camera,
                                      np.zeros(5), image, distance, prior)
    assert partial_fit is not None
    assert partial_fit[6] < fit[6]

    tone = template_two_tone(image, mask)
    tone_distance = cv2.distanceTransform(
        255-cv2.Canny(tone, 50, 150), cv2.DIST_L2, 3)
    tone_fit = fit_color_template(contour, bank, rotation, camera,
                                  np.zeros(5), image, tone_distance, prior,
                                  match_mode="two_tone")
    assert tone_fit is not None
    assert np.linalg.norm(tone_fit[0][3:5]-[.024, -.01]) < .025

    offscreen = np.zeros((240, 320, 3), np.uint8)
    invisible = draw_color_template(offscreen, bank, template_id, roll,
                                     np.array([0, 0, 0, 10, 10, .6]),
                                     camera, np.zeros(5), render_mode="two_tone")
    assert not invisible.any()


def test_visible_color_fraction_accounts_for_projection_scale():
    assert visible_color_fraction(100, 400, 1.) == .25
    assert visible_color_fraction(100, 400, .5) == 1.


def test_flat_render_preserves_material_colors():
    mesh = ShadedMesh(np.array([[-.02, -.02, 0], [.02, -.02, 0],
                                [.02, .02, 0], [-.02, .02, 0]], np.float32),
                      np.array([[0, 1, 2], [0, 2, 3]]),
                      np.array([[115, 45, 120], [115, 45, 120]], np.float32))
    camera = np.array([[300., 0, 64.], [0, 300., 64.], [0, 0, 1.]])
    image, mask = render_shaded(mesh, np.zeros(3), [0, 0, .6], camera,
                                np.zeros(5), (0, 0, 128, 128), lighting=False)
    assert mask[64, 64] == 255
    assert np.array_equal(image[64, 64], [115, 45, 120])
