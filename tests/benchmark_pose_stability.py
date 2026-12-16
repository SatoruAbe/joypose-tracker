"""Reproducible noise and stationary/motion check for JoyPose trackers."""
import inspect
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from tracker.headset import HeadsetTracker
from tracker.marker_imu import GYRO_SCALE
from tracker.marker_joycon import MarkerJoyConFusion
from tracker.markers import square_points
from tracker.steamvr import RoomAlignment

K=np.array([[1400.,0,640],[0,1400.,360],[0,0,1]])
D=np.zeros(5)
ROOT=Path.cwd()
CFG=json.loads((ROOT/'configs/cube_imu.json').read_text())

def project(side_len, R, t):
    return cv2.projectPoints(square_points(side_len),Rotation.from_matrix(R).as_rotvec(),t,K,D)[0].reshape(4,2)

def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x)**2)))

def angle_steps(rotations):
    return np.rad2deg(Rotation.from_matrix(np.array(rotations[:-1]).transpose(0,2,1)@np.array(rotations[1:])).magnitude())

def joycon(motion):
    rng=np.random.default_rng(41)
    b=MarkerJoyConFusion(dict(CFG['sides']['left'],gyro_to_body=np.eye(3).tolist(),gyro_bias_raw=[0,0,0]))
    spec=next(s for s in b.config['markers'] if s['face']=='bottom')
    mount=np.asarray(spec['rotation'])
    R0=Rotation.from_euler('xy',[160,27],degrees=True).as_matrix()@mount.T
    centre=np.array([.02,0,.68])
    imu_i=0
    out=[]
    truth=[]
    truth_position=[]
    speed=np.deg2rad(90.)
    axis=mount @ np.array([0.,0.,1.])
    for n in range(180 if not motion else 55):
        t=.12+n/30
        T=t+.022
        while imu_i*.005 <= T:
            ti=imu_i*.005
            drift=np.deg2rad(.32)  # steady gyro bias
            w=axis*((speed if motion and .35<=ti<.85 else 0.)+drift)
            b.imu(ti,ti,w/GYRO_SCALE,np.zeros(3))
            imu_i+=1
        def rot(t):
            angle=speed*np.clip(t-.35,0,.50) if motion else 0.
            return R0@Rotation.from_rotvec(axis*angle).as_matrix()
        def pos(t):
            return centre+np.array([.26*np.clip(t-.35,0,.50),0.,0.]) if motion else centre
        R=rot(t)
        uv=project(.025,R@mount,pos(t)+R@spec['offset_m'])
        if n:
            uv+=rng.normal(0,.20,uv.shape)
        ok=b.observe({spec['id']:uv},t,K,D)
        if n<6 and b.R is None:
            continue
        item=b.output(T)
        assert item['joycon_position_valid'], (n,ok)
        out.append(item)
        truth.append(rot(T))
        truth_position.append(pos(T)+truth[-1]@b.config['joycon_offset_m'])
    if motion:
        error=Rotation.from_matrix(np.asarray(truth).transpose(0,2,1)@np.array([p['R'] for p in out])).magnitude()
        position_error = np.asarray(truth_position)-np.asarray([p['joycon_position'] for p in out])
        return {'rotating_error_rms_deg':rms(np.rad2deg(error)),
                'moving_position_error_rms_mm':rms(np.linalg.norm(position_error,axis=1))*1000}
    R=[p['R'] for p in out[30:]]
    xyz=np.array([p['joycon_position'] for p in out[30:]])*1000
    return {'angular_step_rms_deg':rms(angle_steps(R)),
            'position_step_rms_mm':rms(np.linalg.norm(np.diff(xyz,axis=0),axis=1))}

def headset(motion):
    rng=np.random.default_rng(8)
    h=HeadsetTracker(ROOT/'configs/headset_marker_layout.json')
    kwargs=len(inspect.signature(h.smooth_display).parameters)>4
    out=[]
    truth=[]
    for n in range(165):
        t=n/30
        true=(18*np.sin(2.6*(t-1.)) if motion and t>=1 else 0.)
        R=Rotation.from_euler('y',true,degrees=True).as_matrix()
        raw=R@Rotation.from_rotvec(np.deg2rad(rng.normal(0,4.5,3))).as_matrix()
        xyz=np.array([.0,0,.70])+rng.normal(0,[.002,.002,.008])
        if kwargs:
            filtered,p=h.smooth_display(t,raw,xyz,(1,),False,.65)
        else:
            filtered,p=h.smooth_display(t,raw,xyz,False)
        out.append(filtered)
        truth.append(R)
    if motion:
        err=Rotation.from_matrix(np.array(truth[41:]).transpose(0,2,1)@np.array(out[41:])).magnitude()
        return {'moving_error_rms_deg':rms(np.rad2deg(err))}
    return {'angular_step_rms_deg':rms(angle_steps(out[25:]))}

def anchor():
    a=RoomAlignment()
    a.transform=(np.eye(3),np.zeros(3))
    rng=np.random.default_rng(2)
    eye=np.zeros((3,4));eye[:3,:3]=np.eye(3)
    offsets=[]
    for n in range(200):
        noise=np.r_[rng.normal(0,.003,2),rng.normal(0,.009)]
        a.update_anchor({'position':np.array([0.,0.,.075])+noise,'R':np.eye(3),'ids':[2],'multi':False},eye,n/30)
        offsets.append(a.transform[1])
    return {'both_hands_origin_step_rms_mm':rms(np.linalg.norm(np.diff(offsets[25:],axis=0),axis=1))*1000}

if __name__=='__main__':
    print(json.dumps(dict(joycon_stationary=joycon(False),joycon_motion=joycon(True),
                          headset_stationary=headset(False),headset_motion=headset(True),anchor=anchor()),indent=2))
