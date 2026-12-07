"""Local CAD pose fitting with perspective projection and a geodesic IMU bound.

Visible 3D edge samples are recovered from an actual mesh render at the seed.
Visibility is fixed during local optimization, then the complete mesh is
rendered again to validate the result. No nearest-view image is used as pose.
"""
import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .depth_render import render_depth
from .two_tone import template_two_tone
from .color_constraint import (color_support, color_outside_distances,
                               align_pose_xy_to_color)


def render_pose(mesh, pose, camera, distortion, shape, faces=False):
    points = cv2.projectPoints(mesh.vertices, pose[:3], pose[3:], camera,
                               distortion)[0].reshape(-1, 2)
    height, width = shape[:2]
    lo = np.maximum(np.floor(points.min(0)-3), [0, 0]).astype(int)
    hi = np.minimum(np.ceil(points.max(0)+4), [width, height]).astype(int)
    if np.any(hi <= lo) or pose[5] <= .1:
        return None
    region = (*lo, *(hi-lo))
    result = render_depth(mesh, pose, camera, distortion, region, faces=faces)
    return region, result


def pose_hull(mesh, pose, camera, distortion):
    if not hasattr(mesh, '_hull_vertices'):
        mesh._hull_vertices = mesh.vertices[ConvexHull(mesh.vertices).vertices]
    points = cv2.projectPoints(mesh._hull_vertices, pose[:3], pose[3:], camera,
                               distortion)[0].reshape(-1, 2)
    return cv2.convexHull(points.astype(np.float32)).reshape(-1, 2)


def align_exact_pose_xy_to_color(mesh, pose, contour, camera, distortion):
    """Contain a visible patch using perspective geometry, keeping R and Z.

    A bounding-box translation alone fails far from the optical axis because
    perspective and lens distortion change the projected silhouette.
    """
    pose = np.asarray(pose, float)
    initial, _ = align_pose_xy_to_color(
        pose, pose_hull(mesh, pose, camera, distortion), contour, camera, distortion)
    origin = cv2.projectPoints(np.zeros((1, 3)), pose[:3], pose[3:],
                               camera, distortion)[0].ravel()
    seed = cv2.projectPoints(np.zeros((1, 3)), initial[:3], initial[3:],
                             camera, distortion)[0].ravel() - origin
    points = contour.reshape(-1, 2)[::max(1, len(contour)//80)]
    def decode(shift):
        ray = cv2.undistortPoints((origin+shift).reshape(1, 1, 2),
                                  camera, distortion).ravel()
        return np.r_[pose[:3], ray*pose[5], pose[5]]
    def cost(shift):
        outside = color_outside_distances(
            pose_hull(mesh, decode(shift), camera, distortion), points)
        return np.mean(np.maximum(outside-6., 0.)**2) + .002*np.dot(shift, shift)
    result = minimize(cost, seed, method='Powell',
                      options={'maxiter': 20, 'xtol': .2, 'ftol': .001})
    aligned = decode(result.x)
    support = color_support(pose_hull(mesh, aligned, camera, distortion), contour)
    if not np.isfinite(aligned).all() or support < .8:
        return None
    return aligned, float(np.linalg.norm(result.x))


def sample_surface_edges(mesh, pose, camera, distortion, rendered, mode):
    (x, y, w, h), (image, mask, face_map) = rendered
    signal = template_two_tone(image, mask) if mode == 'two_tone' else image
    edges = cv2.Canny(signal, 50, 150)
    # Canny may place an edge just outside a silhouette. Use the adjacent
    # foreground pixel so every unprojected point belongs to a CAD face.
    near = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    py, px = np.where((near > 0) & (face_map >= 0))
    if len(px) > 700:
        take = np.linspace(0, len(px)-1, 700).astype(int)
        px, py = px[take], py[take]
    if len(px) < 20:
        return np.empty((0, 3))
    pixels = np.column_stack((px+x, py+y)).astype(float) + .5
    rays = cv2.undistortPoints(pixels.reshape(-1, 1, 2), camera,
                               distortion).reshape(-1, 2)
    rays = np.column_stack((rays, np.ones(len(rays))))
    rotation = Rotation.from_rotvec(pose[:3]).as_matrix()
    triangles = mesh.vertices[mesh.faces[face_map[py, px]]] @ rotation.T + pose[3:]
    normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    denominator = np.sum(normals*rays, axis=1)
    valid = np.abs(denominator) > 1e-12
    distance = np.sum(normals[valid]*triangles[valid, 0], axis=1)/denominator[valid]
    points = (rays[valid]*distance[:, None]-pose[3:]) @ rotation
    return points[np.isfinite(points).all(axis=1)]


def edge_cost(points, distance):
    values = cv2.remap(distance, points[:, 0].astype(np.float32).reshape(1, -1),
                       points[:, 1].astype(np.float32).reshape(1, -1),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                       borderValue=12).ravel()
    values = np.minimum(values, 12.)
    keep = max(1, int(.7*len(values)))
    return float(np.partition(values, keep-1)[:keep].mean() + .15*values.mean())


def fit_exact_pose(contour, mesh, imu_rotation, camera, distortion, frame,
                   edge_distance, previous=None, match_mode='two_tone'):
    x, y, w, h = cv2.boundingRect(contour)
    center = np.array([x+w/2, y+h/2], float)
    z = float(np.clip(previous[5] if previous is not None else
                      camera[1, 1]*.102/max(w, h), .3, 1.5))
    base = Rotation.from_matrix(imu_rotation)
    def decode(parameters):
        rotation = Rotation.from_rotvec(np.deg2rad(parameters[:3])) * base
        uv, depth = parameters[3:5], parameters[5]
        ray = cv2.undistortPoints(uv.reshape(1, 1, 2), camera, distortion).ravel()
        return np.r_[rotation.as_rotvec(), ray*depth, depth]
    initial = np.r_[np.zeros(3), center, z]
    seed = decode(initial)
    rendered = render_pose(mesh, seed, camera, distortion, frame.shape, faces=True)
    if rendered is None:
        return None
    samples = sample_surface_edges(mesh, seed, camera, distortion, rendered, match_mode)
    if len(samples) < 20:
        return None
    color_points = contour.reshape(-1, 2)[::max(1, len(contour)//100)]
    def objective(parameters):
        pose = decode(parameters)
        projected = cv2.projectPoints(samples, pose[:3], pose[3:], camera,
                                      distortion)[0].reshape(-1, 2)
        outside = color_outside_distances(pose_hull(mesh, pose, camera, distortion), color_points)
        return (edge_cost(projected, edge_distance) + .3*np.minimum(outside, 40).mean()
                + .01*np.linalg.norm(parameters[3:5]-center)
                + .004*abs(parameters[5]-z)*1000 + .015*np.sum(parameters[:3]**2))
    radius = min(180., max(64., camera[0, 0]*.06/z))
    bounds = [(-5., 5.)]*3 + [(center[0]-radius, center[0]+radius),
                              (center[1]-radius, center[1]+radius),
                              (max(.3, z-.14), min(1.5, z+.14))]
    starts = [initial]
    if previous is not None:
        uv = cv2.projectPoints(np.zeros((1, 3)), previous[:3], previous[3:],
                               camera, distortion)[0].ravel()
        starts.append(np.r_[np.zeros(3), np.clip(uv, center-radius, center+radius), z])
    solutions = []
    for start in starts:
        result = minimize(objective, start, method='SLSQP', bounds=bounds,
                          constraints={'type': 'ineq', 'fun': lambda p: 25.-np.dot(p[:3], p[:3])},
                          options={'maxiter': 24, 'ftol': .005,
                                   'eps': np.array([.15, .15, .15, .4, .4, .001])})
        p = result.x
        if not np.isfinite(p).all() or np.linalg.norm(p[:3]) > 5.00001:
            continue
        pose = decode(p)
        final = render_pose(mesh, pose, camera, distortion, frame.shape)
        if final is None:
            continue
        (rx, ry, rw, rh), (im, mask) = final
        signal = template_two_tone(im, mask) if match_mode == 'two_tone' else im
        yy, xx = np.where(cv2.Canny(signal, 50, 150) > 0)
        if len(xx) < 20:
            continue
        score = edge_cost(np.column_stack((xx+rx, yy+ry)), edge_distance)
        support = color_support(pose_hull(mesh, pose, camera, distortion), contour, margin_px=12)
        if support < .8:
            continue
        tone = template_two_tone(im, mask)
        coverage = min(1., cv2.contourArea(contour)/max(1, np.count_nonzero(tone == 255)))
        angle = float(np.rad2deg((Rotation.from_rotvec(pose[:3])*base.inv()).magnitude()))
        solutions.append((pose, -1, score, support, angle, 0., coverage))
    return min(solutions, key=lambda item: item[2]) if solutions else None


def draw_exact_pose(frame, mesh, pose, camera, distortion, opacity=.6, mode='two_tone'):
    rendered = render_pose(mesh, pose, camera, distortion, frame.shape)
    full_mask = np.zeros(frame.shape[:2], bool)
    if rendered is None:
        return full_mask
    (x, y, w, h), (image, mask) = rendered
    if mode == 'two_tone':
        image = cv2.cvtColor(template_two_tone(image, mask), cv2.COLOR_GRAY2BGR)
    selected = mask > 0
    patch = frame[y:y+h, x:x+w]
    if selected.any():
        patch[selected] = cv2.addWeighted(patch[selected], 1-opacity, image[selected], opacity, 0)
    full_mask[y:y+h, x:x+w] = selected
    return full_mask
