import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tracker.markers import square_points
from tracker.marker_imu import BodyFusion, PacketClock, calibrate_axes, translation_from_points, GYRO_SCALE


CONFIG=json.loads((Path(__file__).resolve().parents[1]/'configs/cube_imu.json').read_text())
K=np.array([[1400.,0,640],[0,1400.,360],[0,0,1]])


def body():
    cfg=dict(CONFIG['sides']['left'],gyro_to_body=np.eye(3).tolist(),visual_orientation=False)
    b=BodyFusion(cfg)
    b.imu(0,0,np.zeros(3),np.zeros(3));b.reference()
    return b


@pytest.mark.parametrize('tilt',[(0,0,0),(15,35,-20),(-40,70,0)])
def test_joint_translation_with_known_imu_rotation(tilt):
    R=(Rotation.from_euler('xyz',tilt,degrees=True)*Rotation.from_euler('x',180,degrees=True)).as_matrix()
    truth=np.array([.02,-.03,.65]);points=[]
    for spec in CONFIG['sides']['left']['markers'][:2]:
        points.extend(square_points(.025)@np.array(spec['rotation']).T+spec['offset_m'])
    points=np.array(points);dist=np.array([-.05,.01,.001,0,0])
    corners=cv2.projectPoints(points,Rotation.from_matrix(R).as_rotvec(),truth,K,dist)[0]
    estimated,error=translation_from_points(corners,points,R,K,dist)
    assert np.linalg.norm(estimated-truth)<1e-6
    assert error<1e-5


def test_images_never_change_orientation_even_on_rejection():
    b=body();R=b.R.copy();spec=b.config['markers'][0]
    points=square_points(.025)+spec['offset_m']
    corners=cv2.projectPoints(points,Rotation.from_matrix(R).as_rotvec(),np.array([.02,0,.5]),K,np.zeros(5))[0].reshape(4,2)
    assert b.observe({spec['id']:corners},0,K,np.zeros(5))
    assert np.array_equal(b.R,R)
    corrupt=corners.copy();corrupt[0]+=[50,30]
    assert not b.observe({spec['id']:corrupt},0,K,np.zeros(5))
    assert np.array_equal(b.R,R)


def test_gyro_propagates_without_images_and_position_expires():
    b=body();initial=b.R.copy()
    b.position=np.array([0.,0.,.5]);b.velocity=np.array([.1,0,0]);b.visual_time=0
    for t in np.arange(.005,1.001,.005):
        b.imu(t,t,[0,np.pi/2/GYRO_SCALE,0],[0,0,0])
    angle=(Rotation.from_matrix(initial).inv()*Rotation.from_matrix(b.R)).magnitude()
    assert np.isclose(angle,np.pi/2,atol=1e-6)
    out=b.output(1.)
    assert out['state']=='POSITION_HELD' and not out['position_valid']
    assert out['rotation_valid']
    assert np.allclose(out['position'],[.015,0,.5])


@pytest.mark.parametrize('angles',[(10,25,40),(-90,0,180)])
def test_axis_calibration_handles_different_left_right_mounts(angles):
    G=Rotation.from_euler('xyz',angles,degrees=True).as_matrix()
    raw_x=G.T@np.array([np.pi/2,0,0]);raw_y=G.T@np.array([0,np.pi/2,0])
    assert np.allclose(calibrate_axes(raw_x,raw_y),G)
    with pytest.raises(ValueError):calibrate_axes(raw_x,raw_x)
    with pytest.raises(ValueError):calibrate_axes(raw_x*.1,raw_y)


def packet(timer, arrival):
    return [(arrival-(2-i)*.005,arrival,'left',timer,i,0,0,4096,10,20,30) for i in range(3)]


def test_causal_clock_preserves_burst_samples_and_wrap():
    c=PacketClock()
    samples,reset=c.push(packet(253,10)+packet(0,10))
    assert reset and len(samples)==6
    times=np.array([s[0] for s in samples])
    assert np.allclose(np.diff(times),.005)
    later,reset=c.push(packet(3,10.015))
    assert not reset and np.isclose(later[0][0]-times[-1],.005)
    assert c.push(packet(3,10.016))[0]==[]
    assert c.push(packet(100,11))[1]


def test_initial_orientation_cannot_be_bootstrapped_from_image():
    b=BodyFusion(dict(CONFIG['sides']['left'],gyro_to_body=None))
    assert not b.observe({11:np.array([[1,1],[40,1],[40,40],[1,40]])},0,K,np.zeros(5))
    assert b.R is None
    with pytest.raises(ValueError):b.reference()


def test_mirror_matrices_rejected_and_mount_rotations_are_proper():
    with pytest.raises(ValueError):BodyFusion(dict(CONFIG['sides']['right'],gyro_to_body=np.diag([-1,1,1]).tolist()))
    for side in CONFIG['sides'].values():
        for spec in side['markers']:
            R=np.array(spec['rotation']);n=np.array(spec['offset_m'])
            assert np.allclose(R.T@R,np.eye(3)) and np.isclose(np.linalg.det(R),1)
            assert np.allclose(n,.0198*R[:,2])


def test_state_roundtrip_preserves_replay_and_stale_imu():
    b=body();b.imu(.005,.005,[100,0,0],[0,0,0])
    restored=BodyFusion.restore(json.loads(json.dumps(b.dump())))
    b.imu(.01,.01,[200,0,0],[0,0,0]);restored.imu(.01,.01,[200,0,0],[0,0,0])
    assert np.allclose(b.R,restored.R)
    assert not b.output(1.)['rotation_valid']


def observations(R, t):
    result={}
    for spec in CONFIG['sides']['left']['markers'][:2]:
        points=square_points(.025)@np.array(spec['rotation']).T+spec['offset_m']
        result[spec['id']]=cv2.projectPoints(points,Rotation.from_matrix(R).as_rotvec(),t,K,np.zeros(5))[0].reshape(4,2)
    return result


def test_visual_pose_corrects_gyro_drift_when_enabled():
    b=body();b.config['visual_orientation']=True
    truth=(Rotation.from_euler('y',12,degrees=True)*Rotation.from_euler('x',180,degrees=True)).as_matrix()
    b.R=(Rotation.from_euler('y',3,degrees=True).as_matrix()@truth)
    b.history.clear();b.history.append((0,b.R.copy()))
    before=Rotation.from_matrix(truth.T@b.R).magnitude()
    assert b.observe(observations(truth,np.array([0.,0.,.5])),0,K,np.zeros(5))
    assert Rotation.from_matrix(truth.T@b.R).magnitude()<before
    assert np.linalg.norm(b.position-[0,0,.5])<1e-5


def test_single_face_without_prior_does_not_initialize_orientation():
    from tracker.marker_imu import cube_pose
    R=Rotation.from_euler('x',180,degrees=True).as_matrix()
    obs=observations(R,np.array([0.,0.,.5]))
    assert cube_pose({14:obs[14]},CONFIG['sides']['left'],K,np.zeros(5),None) is None


def test_synthetic_recording_and_raw_video_redetection(tmp_path):
    import subprocess
    import sys
    root=Path(__file__).resolve().parents[1]
    app=root/'marker_imu_tracker.py'
    run=subprocess.run([sys.executable,str(app),'--demo','--headless','--seconds','1',
                        '--output-dir',str(tmp_path)],cwd=root,capture_output=True,text=True,timeout=30)
    assert run.returncode==0,run.stdout+run.stderr
    session=next(tmp_path.glob('cube-imu-*'))
    meta=json.loads((session/'recording.json').read_text())
    assert meta['frames']>=5 and meta['imu_samples']['left']>=100
    for flag in ([],['--redetect']):
        replay=subprocess.run([sys.executable,str(app),'--replay',str(session),*flag],
                              cwd=root,capture_output=True,text=True,timeout=30)
        assert replay.returncode==0,replay.stdout+replay.stderr
        report=json.loads((session/('replay-redetected.json' if flag else 'replay.json')).read_text())
        assert report['frames']==meta['frames']
        for states in report['states'].values():
            assert states.get('TRACKED',0)/meta['frames']>.7


@pytest.mark.parametrize('photo',json.loads((Path(__file__).parent/'fixtures/cube_assembled_corners.json').read_text()))
def test_assembled_photo_faces_fit_one_rigid_cube(photo):
    """Real detected corners: catches swapped faces and 90-degree artwork errors.

    Phone intrinsics unknown. Fit only focal length with centred principal point;
    this checks layout consistency, not physical translation accuracy.
    """
    from scipy.optimize import least_squares
    obs={int(k):np.array(v) for k,v in photo['corners'].items()}
    side='right' if min(obs)>20 else 'left'
    specs={m['id']:m for m in CONFIG['sides'][side]['markers']}
    points=[];pixels=[]
    for marker_id,corners in obs.items():
        spec=specs[marker_id]
        points.extend(square_points(.025)@np.array(spec['rotation']).T+spec['offset_m'])
        pixels.extend(corners)
    points=np.array(points);pixels=np.array(pixels)
    camera=np.array([[1200.,0,640],[0,1200.,480],[0,0,1]])
    ok,r,t=cv2.solvePnP(points,pixels,camera,np.zeros(5),flags=cv2.SOLVEPNP_EPNP)
    assert ok
    def residual(x):
        camera=np.array([[x[6],0,640],[0,x[6],480],[0,0,1]])
        return (cv2.projectPoints(points,x[:3],x[3:6],camera,np.zeros(5))[0].reshape(-1,2)-pixels).ravel()
    fit=least_squares(residual,np.r_[r.ravel(),t.ravel(),1200.],
                      bounds=([-np.inf]*5+[.04,500],[np.inf]*6+[3000]),max_nfev=400)
    assert np.sqrt(np.mean(np.sum(residual(fit.x).reshape(-1,2)**2,axis=1)))<3
    assert np.all((points@Rotation.from_rotvec(fit.x[:3]).as_matrix().T+fit.x[3:6])[:,2]>0)



def auto_scene():
    from tracker.marker_imu import StillReference
    bodies={s:BodyFusion(dict(c,gyro_to_body=np.eye(3).tolist())) for s,c in CONFIG['sides'].items()}
    pixels={};truth={}
    for side,marker_id,x in [('left',11,-.06),('right',21,.06)]:
        spec=next(m for m in bodies[side].config['markers'] if m['id']==marker_id)
        Rm=Rotation.from_euler('x',180,degrees=True).as_matrix()
        R=Rm@np.array(spec['rotation']).T;p=np.array([x,0,.5])
        pixels[marker_id]=cv2.projectPoints(square_points(.025),Rotation.from_matrix(Rm).as_rotvec(),p,K,np.zeros(5))[0].reshape(4,2)
        truth[side]=(R,p-R@np.array(spec['offset_m']))
    return StillReference(),bodies,pixels,truth


def tick_reference(gate,bodies,pixels,t):
    for b in bodies.values():b.imu(t,t,[0,0,0],[0,0,0])
    return gate.update(bodies,pixels,t,K,np.zeros(5))


def test_auto_reference_waits_one_second_and_uses_bottom_face_transform():
    gate,bodies,pixels,truth=auto_scene()
    for t in np.arange(0,1,.05):assert tick_reference(gate,bodies,pixels,float(t)) is None
    result=tick_reference(gate,bodies,pixels,1.)
    assert result is not None
    for side,(R,p,e) in result.items():
        assert np.allclose(R,truth[side][0],atol=1e-5)
        assert np.allclose(p,truth[side][1],atol=1e-5)
        bodies[side].image_reference(R,p,e,1.)
        assert bodies[side].output(1.)['state']=='TRACKED'


@pytest.mark.parametrize('fault',['missing','translation','gyro','stale','uncalibrated','gap'])
def test_auto_reference_rejects_motion_loss_and_unready_imu(fault):
    gate,bodies,pixels,_=auto_scene()
    for t in np.arange(0,.8,.05):tick_reference(gate,bodies,pixels,float(t))
    for b in bodies.values():b.imu(.8,.8,[0,0,0],[0,0,0])
    if fault=='missing':pixels.pop(21)
    if fault=='translation':pixels[21]=pixels[21]+[30,0]
    if fault=='gyro':bodies['right'].omega=np.array([.5,0,0])
    if fault=='stale':bodies['right'].last_received=.1
    if fault=='uncalibrated':bodies['right'].G=None
    stamp=1. if fault=='gap' else .8
    assert gate.update(bodies,pixels,stamp,K,np.zeros(5)) is None
    assert gate.progress==0



def test_auto_reference_accepts_moderate_hand_tremor():
    gate,bodies,pixels,_=auto_scene()
    result=None
    for t in np.arange(0,1.01,.05):
        for b in bodies.values():b.imu(float(t),float(t),[0,0,0],[0,0,0]);b.omega=np.array([.2,0,0])
        jitter={i:p+np.array([5*np.sin(t*10),2*np.cos(t*10)]) for i,p in pixels.items()}
        result=gate.update(bodies,jitter,float(t),K,np.zeros(5))
    assert result is not None


def test_auto_reference_reports_uncalibrated_axes():
    gate,bodies,pixels,_=auto_scene()
    bodies['left'].G=None
    assert tick_reference(gate,bodies,pixels,0.) is None
    assert gate.reason=='LEFT: COMPLETE B/X/Y AXIS CALIBRATION'



def test_b_only_calibration_unlocks_raw_recording_without_axes(tmp_path):
    from argparse import Namespace
    from marker_imu_tracker import Engine
    args=Namespace(demo=False,position_only=False,
                   config=Path(__file__).resolve().parents[1]/'configs/cube_imu.json',
                   calibration=tmp_path/'calibration.json')
    config=json.loads(args.config.read_text())
    for side in config['sides'].values():side['gyro_to_body']=None
    args.config=tmp_path/'uncalibrated.json'
    args.config.write_text(json.dumps(config))
    engine=Engine(args)
    for b in engine.bodies.values():b.imu(0,0,[0,0,0],[0,0,4096])
    engine.command(' ',0)
    assert engine.countdown is None
    engine.command('b',0)
    engine.calibration_samples={side:[(i*.005,np.array([2.,3.,4.]),np.array([0.,0.,4096.])) for i in range(601)] for side in engine.bodies}
    engine.finish_calibration()
    assert engine.bias_calibrated
    assert all(b.G is None and b.R is None for b in engine.bodies.values())
    for b in engine.bodies.values():b.imu(3,3,[2,3,4],[0,0,4096])
    engine.command(' ',3)
    assert engine.countdown==6
    assert engine.reference_pending  # Recording no longer requires pose initialization.
    restored=Engine(args)
    assert restored.bias_calibrated and all(b.G is None for b in restored.bodies.values())
    restored.command(' ',10)
    assert restored.countdown is None and 'LIVE' in restored.message


def test_failed_b_calibration_does_not_unlock_recording(tmp_path):
    from argparse import Namespace
    from marker_imu_tracker import Engine
    engine=Engine(Namespace(demo=False,position_only=False,
                           config=Path(__file__).resolve().parents[1]/'configs/cube_imu.json',
                           calibration=tmp_path/'calibration.json'))
    engine.command('b',0)
    engine.finish_calibration()
    assert not engine.bias_calibrated
    engine.command(' ',3)
    assert engine.countdown is None
