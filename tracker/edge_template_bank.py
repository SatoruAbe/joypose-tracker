"""Orientation-indexed visible CAD edge segments, independent of shell color."""

from dataclasses import dataclass
import hashlib

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from .visible_edges import edge_mesh, visible_edge_segments


@dataclass
class EdgeTemplateBank:
    directions: np.ndarray
    offsets: np.ndarray
    segments: np.ndarray
    mesh_sha256: str
    crease_deg: float

    def nearest(self, rotation, count=3):
        view = np.asarray(rotation, float).T @ np.array([0., 0., -1.])
        dots = self.directions @ view
        indices = np.argsort(dots)[-count:][::-1]
        return [(int(i), float(np.rad2deg(np.arccos(np.clip(dots[i], -1, 1)))))
                for i in indices]

    def edges(self, index):
        return self.segments[self.offsets[index]:self.offsets[index+1]]

    def save(self, path):
        np.savez_compressed(path, directions=self.directions, offsets=self.offsets,
                            segments=self.segments, mesh_sha256=self.mesh_sha256,
                            crease_deg=self.crease_deg)

    @classmethod
    def load(cls, path, mesh=None):
        with np.load(path, allow_pickle=False) as data:
            bank = cls(data["directions"], data["offsets"], data["segments"],
                       str(data["mesh_sha256"]), float(data["crease_deg"]))
        if mesh is not None and bank.mesh_sha256 != mesh_digest(mesh):
            raise ValueError("Visible edge templates do not match the current CAD")
        return bank


def mesh_digest(mesh):
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(mesh.vertices).tobytes())
    digest.update(np.ascontiguousarray(mesh.faces).tobytes())
    return digest.hexdigest()


def build_bank(mesh, camera, distortion, subdivisions=2, crease_deg=25.,
               progress=None):
    topology = edge_mesh(mesh.vertices, mesh.faces)
    directions = trimesh.creation.icosphere(subdivisions=subdivisions).vertices
    chunks = []
    offsets = [0]
    for index, direction in enumerate(directions):
        rotation, _ = Rotation.align_vectors([[0., 0., -1.]], [direction])
        segments = visible_edge_segments(topology, rotation.as_matrix(),
                                         camera, distortion, crease_deg=crease_deg)
        chunks.append(segments.astype(np.float32))
        offsets.append(offsets[-1] + len(segments))
        if progress:
            progress(index+1, len(directions), len(segments))
    return EdgeTemplateBank(np.asarray(directions, np.float32),
                            np.asarray(offsets, np.int32),
                            np.concatenate(chunks), mesh_digest(mesh),
                            float(crease_deg))


def project_segments(segments, rvec, tvec, camera, distortion):
    if len(segments) == 0:
        return np.empty((0, 2, 2), np.float32)
    projected = cv2.projectPoints(segments.reshape(-1, 3), rvec, tvec,
                                  camera, distortion)[0]
    return projected.reshape(-1, 2, 2)


def scoring_segments(segments, limit=1600):
    """Use the same deterministic edge subset for scoring and display."""
    if len(segments) <= limit:
        return segments
    return segments[np.linspace(0, len(segments)-1, limit).astype(np.int32)]


def draw_segments(image, segments, rvec, tvec, camera, distortion,
                  color=(255, 255, 0), thickness=1):
    lines = project_segments(segments, rvec, tvec, camera, distortion)
    for line in lines.astype(np.int32):
        cv2.line(image, tuple(line[0]), tuple(line[1]), color, thickness)
    return lines
