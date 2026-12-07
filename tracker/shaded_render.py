"""CPU CAD renderer for offline shaded template experiments.

Projects real exterior mesh faces, applies material albedo and a directional
Lambert term, then paints far to near. This is an approximate visibility model;
the renderer is intentionally separate from the real-time tracker.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import trimesh


EXTERIOR_PREFIXES = (
    "Front", "Rear", "Bumper", "Trigger", "RailTongue", "RailBack",
    "FaceButton", "StickCap", "StickBoot", "StickCollar", "GimbalRing",
    "SL", "SR", "Sync", "Release", "Seam",
)


@dataclass
class ShadedMesh:
    vertices: np.ndarray
    faces: np.ndarray
    albedo_bgr: np.ndarray


def load_shaded_mesh(glb_path, side):
    scene = trimesh.load(glb_path, force="scene")
    letter = "L" if side == "left" else "R"
    offset = -.103 if side == "left" else .103
    body_bgr = np.array([115, 45, 120] if side == "left" else [45, 180, 230], float)
    vertices, faces, colors = [], [], []
    vertex_offset = 0
    for node in sorted(scene.graph.nodes):
        if not node.startswith("Joy" + letter):
            continue
        part = node[4:]
        if not part.startswith(EXTERIOR_PREFIXES):
            continue
        transform, geometry_name = scene.graph[node]
        if geometry_name not in scene.geometry:
            continue
        mesh = scene.geometry[geometry_name].copy()
        mesh.apply_transform(transform)
        mesh.apply_translation((-offset, 0, -.007))
        material = getattr(mesh.visual, "material", None)
        rgba = getattr(material, "baseColorFactor", None)
        rgb = np.asarray(rgba[:3] if rgba is not None else [90, 90, 90], float)
        if rgb.max() - rgb.min() > 50 and rgb.max() > 120:
            albedo = body_bgr
        else:
            # Keep dark controls visible under the brighter shell color.
            albedo = np.clip(rgb[::-1], 22, 210)
        vertices.append(np.asarray(mesh.vertices, np.float32))
        faces.append(np.asarray(mesh.faces, np.int32) + vertex_offset)
        colors.append(np.tile(albedo, (len(mesh.faces), 1)))
        vertex_offset += len(mesh.vertices)
    return ShadedMesh(np.concatenate(vertices), np.concatenate(faces),
                      np.concatenate(colors).astype(np.float32))


def render_shaded(mesh, rvec, tvec, camera_matrix, distortion, region,
                  lighting=True):
    """Render a BGR CAD template and coverage mask into (x,y,w,h)."""
    x0, y0, width, height = region
    image = np.zeros((height, width, 3), np.uint8)
    mask = np.zeros((height, width), np.uint8)
    rotation = cv2.Rodrigues(np.asarray(rvec, float))[0]
    camera_points = mesh.vertices @ rotation.T + np.asarray(tvec, float)
    projected = cv2.projectPoints(mesh.vertices, np.asarray(rvec, float),
                                  np.asarray(tvec, float), camera_matrix,
                                  distortion)[0].reshape(-1, 2)
    projected -= np.array([x0, y0])
    triangles = projected[mesh.faces]
    z = camera_points[mesh.faces, 2]
    edge_a = triangles[:, 1] - triangles[:, 0]
    edge_b = triangles[:, 2] - triangles[:, 0]
    area = .5 * np.abs(edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0])
    x_min = triangles[:, :, 0].min(axis=1)
    x_max = triangles[:, :, 0].max(axis=1)
    y_min = triangles[:, :, 1].min(axis=1)
    y_max = triangles[:, :, 1].max(axis=1)
    valid = ((z > .01).all(axis=1) & (area > .12) &
             (x_max >= 0) & (x_min < width) & (y_max >= 0) & (y_min < height))
    indices = np.flatnonzero(valid)
    indices = indices[np.argsort(z[indices].mean(axis=1))[::-1]]
    if lighting:
        light = np.array([-.35, -.5, -1.], float)
        light /= np.linalg.norm(light)
        visible_points = camera_points[mesh.faces[indices]]
        normals = np.cross(visible_points[:, 1] - visible_points[:, 0],
                           visible_points[:, 2] - visible_points[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        shade = .32 + .68 * np.maximum(0., normals @ light)
        colors = np.clip(mesh.albedo_bgr[indices] * shade[:, None], 0, 255).astype(np.uint8)
    else:
        colors = np.clip(mesh.albedo_bgr[indices], 0, 255).astype(np.uint8)
    for local_index, index in enumerate(indices):
        color = tuple(int(v) for v in colors[local_index])
        polygon = np.round(triangles[index]).astype(np.int32)
        cv2.fillConvexPoly(image, polygon, color)
        cv2.fillConvexPoly(mask, polygon, 255)
    return image, mask
