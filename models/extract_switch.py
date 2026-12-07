"""Extract visible Joy-Con CAD components from open-console-cad Switch GLB."""
from pathlib import Path
import numpy as np
import trimesh

ROOT = Path(__file__).parent
SCENE = trimesh.load(ROOT / 'switch.glb', force='scene')
PARTS = ('Front', 'Rear', 'Bumper', 'Trigger', 'RailTongue', 'RailBack',
         'FaceButton', 'StickCap', 'StickBoot', 'StickCollar', 'GimbalRing',
         'SL', 'SR', 'Sync', 'Release', 'Seam')

for side, offset in [('L', -0.103), ('R', 0.103)]:
    meshes = []
    names = []
    for node in SCENE.graph.nodes:
        if not node.startswith('Joy' + side):
            continue
        part = node[4:]
        if not part.startswith(PARTS):
            continue
        transform, geometry_name = SCENE.graph[node]
        if geometry_name not in SCENE.geometry:
            continue
        mesh = SCENE.geometry[geometry_name].copy()
        mesh.apply_transform(transform)
        mesh.apply_translation((-offset, 0, -0.007))
        meshes.append(mesh)
        names.append(node)
    if not {'Joy' + side + 'Front', 'Joy' + side + 'Rear'} <= set(names):
        raise RuntimeError(f'Missing primary shell for Joy-Con {side}')
    full = trimesh.util.concatenate(meshes)
    dimensions = full.extents
    if not (0.025 < dimensions[0] < 0.07 and 0.09 < dimensions[1] < 0.13
            and 0.01 < dimensions[2] < 0.05):
        raise RuntimeError(f'Unexpected Joy-Con {side} dimensions {dimensions} metres')
    destination = ROOT / ('left' if side == 'L' else 'right')
    (destination.with_suffix('.obj')).write_text(full.export(file_type='obj'), encoding='utf-8')
    print(side, len(meshes), len(full.vertices), dimensions, destination.with_suffix('.obj'))
