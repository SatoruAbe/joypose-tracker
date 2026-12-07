"""Extract CAD creases and generate view-dependent hidden-line templates."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class EdgeMesh:
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    edges: np.ndarray
    adjacent: np.ndarray
    dihedral_deg: np.ndarray


def edge_mesh(vertices, faces):
    """Keep the complete mesh; index each physical triangle edge once."""
    vertices = np.asarray(vertices, np.float32)
    faces = np.asarray(faces, np.int32)
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1]-triangles[:, 0],
                       triangles[:, 2]-triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    pairs = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    unique, inverse, counts = np.unique(pairs, axis=0, return_inverse=True,
                                        return_counts=True)
    order = np.argsort(inverse, kind="stable")
    offsets = np.r_[0, np.cumsum(counts)]
    first = order[offsets[:-1]] // 3
    second = np.full(len(unique), -1, np.int32)
    paired = counts >= 2
    second[paired] = order[offsets[:-1][paired]+1] // 3
    angle = np.full(len(unique), 180., np.float32)
    angle[paired] = np.rad2deg(np.arccos(np.clip(
        np.sum(normals[first[paired]] * normals[second[paired]], axis=1), -1, 1)))
    return EdgeMesh(vertices, faces, normals, unique,
                    np.column_stack((first, second)), angle)


def visible_edge_segments(mesh, rotation, camera, distortion,
                          crease_deg=25., depth_m=.7, raster_size=320,
                          depth_tolerance_m=.003):
    """Return visible 3D segments after face and depth tests at this view."""
    rotation = np.asarray(rotation, float)
    camera = np.asarray(camera, float)
    normals = mesh.normals @ rotation.T
    front = normals[:, 2] < -1e-5
    first, second = mesh.adjacent.T
    boundary = second < 0
    candidate = np.where(boundary, front[first],
                         (front[first] != front[np.maximum(second, 0)]) |
                         ((mesh.dihedral_deg >= crease_deg) &
                          (front[first] | front[np.maximum(second, 0)])))
    selected = mesh.edges[candidate]
    if len(selected) == 0:
        return np.empty((0, 2, 3), np.float32)

    # Canonical camera projection; internal CAD triangles are kept intact.
    rvec = Rotation.from_matrix(rotation).as_rotvec()
    tvec = np.array([0., 0., depth_m])
    projected = cv2.projectPoints(mesh.vertices, rvec, tvec, camera,
                                  distortion)[0].reshape(-1, 2)
    z = (mesh.vertices @ rotation.T)[:, 2] + depth_m
    centre = camera[:2, 2]
    scale = raster_size / max(camera[0, 0]*.16/depth_m,
                              camera[1, 1]*.16/depth_m)
    pixels = np.round((projected-centre)*scale + raster_size/2).astype(np.int32)
    depth = np.full((raster_size, raster_size), np.inf, np.float32)
    face_z = z[mesh.faces]
    face_pixels = pixels[mesh.faces]
    order = np.argsort(face_z.mean(axis=1))[::-1]
    for face_index in order:
        if np.min(face_z[face_index]) <= .01:
            continue
        polygon = face_pixels[face_index]
        if ((polygon[:, 0].max() < 0 or polygon[:, 0].min() >= raster_size or
             polygon[:, 1].max() < 0 or polygon[:, 1].min() >= raster_size)):
            continue
        cv2.fillConvexPoly(depth, polygon, float(face_z[face_index].mean()))

    # Check three points per edge so a partly occluded segment may survive.
    ends = mesh.vertices[selected]
    samples = (ends[:, :1] * np.array([.25, .5, .75])[None, :, None]
               + ends[:, 1:] * (1-np.array([.25, .5, .75]))[None, :, None])
    sample_camera = samples @ rotation.T
    sample_z = sample_camera[:, :, 2] + depth_m
    screen = cv2.projectPoints(samples.reshape(-1, 3), rvec, tvec, camera,
                               distortion)[0].reshape(-1, 3, 2)
    screen = np.round((screen-centre)*scale+raster_size/2).astype(np.int32)
    px, py = screen[:, :, 0], screen[:, :, 1]
    inside = (px >= 0) & (px < raster_size) & (py >= 0) & (py < raster_size)
    px = np.clip(px, 0, raster_size-1)
    py = np.clip(py, 0, raster_size-1)
    visible = inside & (sample_z <= depth[py, px] + depth_tolerance_m)
    return ends[visible.any(axis=1)]
