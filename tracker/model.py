from pathlib import Path
import numpy as np


def load_mesh(path, scale=1.0):
    """Load triangular OBJ or binary/ASCII STL; coordinates are converted to metres by scale."""
    path = Path(path)
    if path.suffix.lower() == '.obj':
        vertices, faces = [], []
        for line in path.read_text(encoding='utf-8').splitlines():
            parts = line.strip().split()
            if parts and parts[0] == 'v':
                vertices.append([float(v) for v in parts[1:4]])
            elif parts and parts[0] == 'f':
                ids = [int(p.split('/')[0]) for p in parts[1:]]
                ids = [i-1 if i > 0 else len(vertices)+i for i in ids]
                faces.extend((ids[0], ids[j], ids[j+1]) for j in range(1, len(ids)-1))
        vertices, faces = np.asarray(vertices, float), np.asarray(faces, np.int32)
    elif path.suffix.lower() == '.stl':
        import struct
        raw = path.read_bytes()
        if len(raw) >= 84 and len(raw) == 84 + 50 * struct.unpack_from('<I', raw, 80)[0]:
            triangles = np.array([[struct.unpack_from('<3f', raw, 84+i*50+12+j*12) for j in range(3)]
                                  for i in range((len(raw)-84)//50)], float)
        else:
            values = []
            for line in raw.decode('utf-8').splitlines():
                p = line.strip().split()
                if len(p) == 4 and p[0] == 'vertex':
                    values.append([float(v) for v in p[1:]])
            triangles = np.asarray(values, float).reshape(-1, 3, 3)
        vertices = triangles.reshape(-1, 3)
        faces = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
    else:
        raise ValueError('Supported meshes: .obj, .stl')
    if vertices.size == 0 or faces.size == 0 or not np.isfinite(vertices).all():
        raise ValueError('Mesh has no valid triangles')
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError('Mesh face index outside vertex range')
    return vertices * scale, faces


def box_mesh(size=(0.035, 0.105, 0.025)):
    x, y, z = np.asarray(size)/2
    v = np.array([[-x,-y,-z],[x,-y,-z],[x,y,-z],[-x,y,-z],[-x,-y,z],[x,-y,z],[x,y,z],[-x,y,z]])
    f = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                  [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
    return v, f
