"""Load complete exterior Joy-Con triangles without material or shading data."""

from dataclasses import dataclass

import numpy as np
import trimesh


EXTERIOR_PREFIXES = (
    "Front", "Rear", "Bumper", "Trigger", "RailTongue", "RailBack",
    "FaceButton", "StickCap", "StickBoot", "StickCollar", "GimbalRing",
    "SL", "SR", "Sync", "Release", "Seam",
)


@dataclass
class CadMesh:
    vertices: np.ndarray
    faces: np.ndarray


def load_exterior_mesh(glb_path, side):
    scene = trimesh.load(glb_path, force="scene")
    letter = "L" if side == "left" else "R"
    offset = -.103 if side == "left" else .103
    vertices, faces = [], []
    vertex_offset = 0
    for node in sorted(scene.graph.nodes):
        if not node.startswith("Joy" + letter):
            continue
        if not node[4:].startswith(EXTERIOR_PREFIXES):
            continue
        transform, geometry_name = scene.graph[node]
        if geometry_name not in scene.geometry:
            continue
        mesh = scene.geometry[geometry_name].copy()
        mesh.apply_transform(transform)
        mesh.apply_translation((-offset, 0, -.007))
        vertices.append(np.asarray(mesh.vertices, np.float32))
        faces.append(np.asarray(mesh.faces, np.int32) + vertex_offset)
        vertex_offset += len(mesh.vertices)
    if not vertices:
        raise ValueError(f"No exterior CAD components found for {side}")
    return CadMesh(np.concatenate(vertices), np.concatenate(faces))
