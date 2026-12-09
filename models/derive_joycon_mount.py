"""Derive nominal shell-centre offsets from fixture STEP and Joy-Con rail geometry.

Optional development tools: gmsh and trimesh. Neither is used for live matching.
The STEP entity references are tied to its verified hash, not arbitrary STEP files.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def derive(step, glb):
    import gmsh
    import trimesh
    expected='43c06c18e85fdada64e7e7d0972cabb8deaf934a26f365968bddc21c7909f8e3'
    if hashlib.sha256(step.read_bytes()).hexdigest()!=expected:
        raise ValueError('Fixture STEP changed; review the rail datum references')
    gmsh.initialize()
    try:
        gmsh.option.setNumber('General.Terminal',0)
        gmsh.option.setString('Geometry.OCCTargetUnit','MM')
        gmsh.model.occ.importShapes(str(step));gmsh.model.occ.synchronize()
        solids=gmsh.model.getEntities(3)
        if len(solids)!=1:raise ValueError('Expected the corrected single-solid STEP')
        bb=np.array(gmsh.model.getBoundingBox(*solids[0]))*.1
        cube=np.array([(bb[0]+bb[3])/2,bb[1]+20,bb[2]+20])
        walls=[np.array(gmsh.model.getBoundingBox(2,t))*.1 for t in (24,34)]
        holes=[np.array(gmsh.model.occ.getCenterOfMass(2,t))*.1 for t in (6,7)]
        rail=np.array([(walls[0][0]+walls[1][0])/2,(walls[0][1]+walls[0][4])/2,
                       (holes[0][2]+holes[1][2])/2])
    finally:gmsh.finalize()
    scene=trimesh.load(glb,force='scene')
    def bounds(node):
        transform,name=scene.graph[node];mesh=scene.geometry[name].copy();mesh.apply_transform(transform)
        return mesh.bounds*1000
    result=dict(step_sha256=expected,glb_sha256=hashlib.sha256(glb.read_bytes()).hexdigest(),
                method='rail cavity mid-plane, SL/SR opening midpoint, tongue centre; nominal fit, not assembly metrology',
                cube_centre_step_mm=cube.tolist(),rail_datum_step_mm=rail.tolist(),sides={})
    for side,letter,sign in [('left','L',1),('right','R',-1)]:
        shell=np.array([bounds('Joy'+letter+'Front'),bounds('Joy'+letter+'Rear')])
        centre=(shell[:,0].min(axis=0)+shell[:,1].max(axis=0))/2
        tongue=bounds('Joy'+letter+'RailTongue').mean(axis=0)
        # Both controllers face buttons outwards, shoulder towards cube (-body Y).
        body_from_model=np.diag([-1.,-1.,1.])
        rail_body=np.array([sign*(rail[1]-cube[1]),rail[2]-cube[2],rail[0]-cube[0]])
        offset=rail_body+body_from_model@(centre-tongue)
        result['sides'][side]=dict(shell_centre_model_mm=centre.tolist(),tongue_centre_model_mm=tongue.tolist(),
                                  rail_datum_body_mm=rail_body.tolist(),joycon_offset_m=(offset/1000).tolist(),
                                  model_to_body_rotation=body_from_model.tolist())
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--step',type=Path,required=True)
    p.add_argument('--glb',type=Path,default=Path(__file__).parent/'switch.glb')
    p.add_argument('--output',type=Path,default=Path(__file__).parents[1]/'configs/joycon_mount_cad.json')
    args=p.parse_args();result=derive(args.step,args.glb)
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))
