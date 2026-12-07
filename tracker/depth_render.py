"""Full-mesh rasterization with per-pixel, perspective-correct depth."""
import cv2
import numpy as np
from numba import njit


@njit(cache=True)
def rasterize(points, depth, faces, colors, width, height):
    image = np.zeros((height, width, 3), np.uint8)
    mask = np.zeros((height, width), np.uint8)
    face_map = np.full((height, width), -1, np.int32)
    buffer = np.full((height, width), np.inf)
    for index in range(len(faces)):
        a, b, c = faces[index]
        if min(depth[a], depth[b], depth[c]) <= .01:
            continue
        ax, ay = points[a]; bx, by = points[b]; cx, cy = points[c]
        denominator = (by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
        if abs(denominator) < 1e-8:
            continue
        x0 = max(0, int(np.floor(min(ax, bx, cx))))
        x1 = min(width-1, int(np.ceil(max(ax, bx, cx))))
        y0 = max(0, int(np.floor(min(ay, by, cy))))
        y1 = min(height-1, int(np.ceil(max(ay, by, cy))))
        for y in range(y0, y1+1):
            for x in range(x0, x1+1):
                u = ((by-cy)*(x+.5-cx)+(cx-bx)*(y+.5-cy))/denominator
                v = ((cy-ay)*(x+.5-cx)+(ax-cx)*(y+.5-cy))/denominator
                w = 1-u-v
                if min(u, v, w) < -1e-8:
                    continue
                z = 1/(u/depth[a]+v/depth[b]+w/depth[c])
                if z < buffer[y, x]:
                    buffer[y, x] = z
                    face_map[y, x] = index
                    mask[y, x] = 255
                    image[y, x] = colors[index]
    return image, mask, face_map


def render_depth(mesh, pose, camera, distortion, region, faces=False):
    x, y, width, height = region
    rotation = cv2.Rodrigues(pose[:3])[0]
    camera_points = mesh.vertices @ rotation.T + pose[3:]
    points = cv2.projectPoints(mesh.vertices, pose[:3], pose[3:], camera,
                               distortion)[0].reshape(-1, 2).astype(np.float64)
    points -= np.array([x, y])
    result = rasterize(points, camera_points[:, 2], mesh.faces,
                       np.clip(mesh.albedo_bgr, 0, 255).astype(np.uint8),
                       int(width), int(height))
    return result if faces else result[:2]
