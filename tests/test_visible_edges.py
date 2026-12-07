import numpy as np

from tracker.model import box_mesh
from tracker.visible_edges import edge_mesh, visible_edge_segments
from tracker.edge_template_bank import build_bank, EdgeTemplateBank
from tracker.edge_template_bank import draw_segments
from tracker.visible_edge_match import directional_distance_maps, fit_visible_edges


def test_box_discards_coplanar_triangulation_edges():
    vertices, faces = box_mesh()
    mesh = edge_mesh(vertices, faces)
    assert len(mesh.edges) == 18
    assert np.count_nonzero(mesh.dihedral_deg >= 25) == 12


def test_back_edges_are_hidden_from_front_view():
    vertices, faces = box_mesh()
    mesh = edge_mesh(vertices, faces)
    camera = np.array([[500., 0, 160], [0, 500., 160], [0, 0, 1]])
    segments = visible_edge_segments(mesh, np.eye(3), camera, np.zeros(5))
    assert len(segments) >= 4
    assert len(segments) < 12
    # The surface nearest the camera has negative model Z.
    assert np.any(np.all(segments[:, :, 2] < 0, axis=1))


def test_bank_selects_view_and_edge_match_recovers_synthetic_position(tmp_path):
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation
    import cv2
    vertices, faces = box_mesh()
    mesh = SimpleNamespace(vertices=vertices.astype(np.float32), faces=faces)
    camera = np.array([[500., 0, 160], [0, 500., 160], [0, 0, 1]])
    distortion = np.zeros(5)
    bank = build_bank(mesh, camera, distortion, subdivisions=1)
    path = tmp_path / "box_edges.npz"
    bank.save(path)
    bank = EdgeTemplateBank.load(path, mesh)
    rotation = Rotation.from_euler("x", 180, degrees=True).as_matrix()
    template_id, angle = bank.nearest(rotation, 1)[0]
    assert angle < 25 and len(bank.edges(template_id)) > 0
    pose = np.r_[Rotation.from_matrix(rotation).as_rotvec(), [0., 0., .7]]
    image = np.zeros((320, 320, 3), np.uint8)
    from tracker.edge_template_bank import draw_segments
    draw_segments(image, bank.edges(template_id), pose[:3], pose[3:],
                  camera, distortion, (255, 255, 255))
    contour = np.array([[[139, 120]], [[181, 120]], [[181, 200]], [[139, 200]]], np.int32)
    assert directional_distance_maps(image, (90, 90, 140, 140)).shape == (8, 140, 140)
    fit = fit_visible_edges(contour, bank, rotation, camera, distortion,
                            image, (90, 90, 140, 140))
    assert fit is not None and np.isfinite(fit[2])
    assert np.linalg.norm(fit[0][3:5]) < .05
    assert abs(fit[0][5] - .7) < .2
    angular_error = (Rotation.from_rotvec(fit[0][:3]) *
                     Rotation.from_matrix(rotation).inv()).magnitude()
    assert np.rad2deg(angular_error) <= 5.01

    # A hand may hide nearly all shell color; the visible color ROI must not
    # clip the CAD edges used for matching.
    small_color = np.array([[[145, 145]], [[175, 145]],
                            [[175, 165]], [[145, 165]]], np.int32)
    partial_fit = fit_visible_edges(small_color, bank, rotation, camera,
                                    distortion, image, (145, 145, 30, 20),
                                    previous=pose)
    assert partial_fit is not None and np.isfinite(partial_fit[2])


def test_batched_edge_drawing_keeps_disconnected_segments_separate():
    segments = np.array([[[-.03, 0, 0], [-.02, 0, 0]],
                         [[.02, 0, 0], [.03, 0, 0]]], np.float32)
    camera = np.array([[500., 0, 160], [0, 500., 160], [0, 0, 1]])
    image = np.zeros((320, 320, 3), np.uint8)
    draw_segments(image, segments, np.zeros(3), np.array([0, 0, .7]),
                  camera, np.zeros(5), (255, 255, 255))
    assert np.count_nonzero(image) > 0
    assert np.count_nonzero(image[160, 155:166]) == 0
