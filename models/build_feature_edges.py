"""Cache CAD component boundaries; omit invisible triangulation edges."""

from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError
import trimesh


ROOT = Path(__file__).resolve().parent
PART_PREFIXES = (
    "Bumper", "Trigger", "RailTongue", "RailBack", "FaceButton",
    "StickCap", "StickBoot", "StickCollar", "GimbalRing", "SL", "SR",
    "Sync", "Release", "Seam",
)


def farthest_samples(vertices, limit=128):
    if len(vertices) <= limit:
        return vertices
    selected = np.empty(limit, np.int32)
    selected[0] = np.argmin(vertices[:, 0])
    distance = np.full(len(vertices), np.inf)
    for index in range(1, limit):
        current = vertices[selected[index - 1]]
        distance = np.minimum(distance, np.sum((vertices - current)**2, axis=1))
        selected[index] = np.argmax(distance)
    return vertices[selected]


def build():
    scene = trimesh.load(ROOT / "switch.glb", force="scene")
    for letter, offset, side in (("L", -.103, "left"), ("R", .103, "right")):
        arrays = {}
        names = []
        for node in sorted(scene.graph.nodes):
            if not node.startswith("Joy" + letter):
                continue
            part = node[4:]
            if not part.startswith(PART_PREFIXES):
                continue
            transform, geometry_name = scene.graph[node]
            if geometry_name not in scene.geometry:
                continue
            mesh = scene.geometry[geometry_name].copy()
            mesh.apply_transform(transform)
            mesh.apply_translation((-offset, 0, -.007))
            vertices = np.unique(np.asarray(mesh.vertices, np.float64), axis=0)
            if len(vertices) < 4:
                continue
            try:
                boundary_vertices = vertices[ConvexHull(vertices, qhull_options="QJ").vertices]
            except QhullError:
                boundary_vertices = vertices
            # The projected hull of each physical component is a stable
            # approximation to its visible boundary at arbitrary pose.
            arrays[f"part_{len(names)}"] = farthest_samples(boundary_vertices)
            names.append(part)
        arrays["names"] = np.asarray(names, dtype="U48")
        output = ROOT / f"{side}_features.npz"
        np.savez_compressed(output, **arrays)
        print(side, len(names), sum(len(arrays[f"part_{i}"]) for i in range(len(names))), output)


if __name__ == "__main__":
    build()
