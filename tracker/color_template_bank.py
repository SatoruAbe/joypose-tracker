"""Full CAD color templates pre-rendered for all-around view directions.

The templates use material colors without directional lighting. Camera-axis
roll is applied as a 2D rotation when matching, so one image per view
direction covers every roll angle without rendering extra CAD frames.
"""

from dataclasses import dataclass
import hashlib

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from .shaded_render import render_shaded


@dataclass
class ColorTemplateBank:
    directions: np.ndarray
    rotations: np.ndarray
    images: np.ndarray
    masks: np.ndarray
    focal: np.ndarray
    reference_depth: float
    mesh_sha256: str

    def nearest(self, rotation, count=2):
        view = np.asarray(rotation, float).T @ np.array([0., 0., -1.])
        dots = self.directions @ view
        indices = np.argsort(dots)[-count:][::-1]
        result = []
        for index in indices:
            base = Rotation.from_rotvec(self.rotations[index]).as_matrix()
            delta = np.asarray(rotation, float) @ base.T
            roll_deg = float(np.rad2deg(np.arctan2(delta[1, 0], delta[0, 0])))
            view_error = float(np.rad2deg(np.arccos(np.clip(dots[index], -1., 1.))))
            result.append((int(index), roll_deg, view_error))
        return result

    def save(self, path):
        np.savez_compressed(path, directions=self.directions,
                            rotations=self.rotations, images=self.images,
                            masks=self.masks, focal=self.focal,
                            reference_depth=self.reference_depth,
                            mesh_sha256=self.mesh_sha256, format_version=1)

    @classmethod
    def load(cls, path, mesh=None):
        with np.load(path, allow_pickle=False) as data:
            if int(data["format_version"]) != 1:
                raise ValueError("Unsupported color template format")
            bank = cls(data["directions"], data["rotations"], data["images"],
                       data["masks"], data["focal"],
                       float(data["reference_depth"]), str(data["mesh_sha256"]))
        if mesh is not None and bank.mesh_sha256 != mesh_digest(mesh):
            raise ValueError("Color templates do not match the CAD mesh")
        return bank


def mesh_digest(mesh):
    digest = hashlib.sha256()
    for values in (mesh.vertices, mesh.faces, mesh.albedo_bgr):
        digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


def build_bank(mesh, camera, subdivisions=2, size=224,
               reference_depth=.65, progress=None):
    if size < 64 or size % 2 or reference_depth <= 0:
        raise ValueError("Use an even template size >= 64 and positive depth")
    directions = trimesh.creation.icosphere(subdivisions=subdivisions).vertices
    focal = np.array([camera[0, 0], camera[1, 1]], np.float64)
    canonical = np.array([[focal[0], 0., size/2],
                          [0., focal[1], size/2], [0., 0., 1.]])
    images, masks, rotations = [], [], []
    for index, direction in enumerate(directions):
        rotation, _ = Rotation.align_vectors([[0., 0., -1.]], [direction])
        rvec = rotation.as_rotvec()
        image, mask = render_shaded(mesh, rvec, [0., 0., reference_depth],
                                    canonical, np.zeros(5), (0, 0, size, size),
                                    lighting=False)
        images.append(image)
        masks.append(mask)
        rotations.append(rvec)
        if progress:
            progress(index+1, len(directions))
    return ColorTemplateBank(np.asarray(directions, np.float32),
                             np.asarray(rotations, np.float32),
                             np.asarray(images, np.uint8),
                             np.asarray(masks, np.uint8), focal,
                             float(reference_depth), mesh_digest(mesh))
