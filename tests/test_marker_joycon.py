import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from tracker.marker_imu import GYRO_SCALE
from tracker.marker_joycon import AutoAxes, MarkerJoyConFusion, restore_fusion
from tracker.markers import square_points

CONFIG=json.loads((Path(__file__).parents[1]/'configs/cube_imu.json').read_text())
K=np.array([[1400.,0,640],[0,1400.,360],[0,0,1]])


def scene(side='left'):
    b=MarkerJoyConFusion(dict(CONFIG['sides'][side], gyro_to_body=None))
    spec=next(s for s in b.config['markers'] if s['face']=='bottom')
    Rm=Rotation.from_euler('x',180,degrees=True).as_matrix()
    R=Rm@np.array(spec['rotation']).T
    p=np.array([.02,0,.6]);point=p+R@np.array(spec['offset_m'])
    corners=cv2.projectPoints(square_points(.025),Rotation.from_matrix(Rm).as_rotvec(),point,K,np.zeros(5))[0].reshape(4,2)
    return b,{spec['id']:corners},R,p


def test_image_initialization_without_xy_and_cad_offset():
    for side in ('left','right'):
        b,c,R,p=scene(side)
        b.imu(0,0,[0,0,0],[0,0,0])
        assert b.observe(c,0,K,np.zeros(5))
        out=b.output(0)
        assert out['state']=='VISION_ONLY' and out['joycon_position_valid']
        assert b.G is None
        assert np.allclose(out['joycon_position'],p+R@b.config['joycon_offset_m'],atol=1e-5)
        assert not b.output(1)['joycon_position_valid']


def test_gyro_moves_lever_arm_during_visual_gap_when_axes_known():
    b,c,R,p=scene();b.G=np.eye(3)
    b.imu(0,0,[0,0,0],[0,0,0]);assert b.observe(c,0,K,np.zeros(5))
    for t in np.arange(.005,.101,.005):b.imu(t,t,[0,1/GYRO_SCALE,0],[0,0,0])
    out=b.output(.1)
    expected=p+R@Rotation.from_rotvec([0,.1,0]).apply(b.config['joycon_offset_m'])
    assert out['imu_role']=='FUSED'
    assert np.allclose(out['joycon_position'],expected,atol=1e-5)


def test_automatic_axes_and_reject_single_axis():
    G=Rotation.from_euler('xyz',[90,-10,45],degrees=True).as_matrix()
    for single in (False,True):
        axes=AutoAxes();R=np.eye(3);estimated=None
        for i in range(2001):
            t=i*.005
            raw=np.array([1.2*np.sin(t*1.8),0 if single else .9*np.cos(t*2.3),0])
            axes.imu(t,raw)
            if i:R=R@Rotation.from_rotvec(G@raw*.005).as_matrix()
            if i%20==0:
                value=axes.observe(t,R)
                if value is not None:estimated=value;break
        if single:assert estimated is None
        else:
            assert estimated is not None
            assert Rotation.from_matrix(G.T@estimated).magnitude()<np.deg2rad(3)


def test_state_restores_alignment_history_and_optical_pose():
    b,c,R,p=scene();b.imu(0,0,[1,2,3],[0,0,0]);b.observe(c,0,K,np.zeros(5))
    restored=restore_fusion(json.loads(json.dumps(b.dump())))
    assert isinstance(restored,MarkerJoyConFusion)
    assert np.allclose(restored.output(0)['joycon_position'],b.output(0)['joycon_position'])
    assert len(restored.axes.samples)==len(b.axes.samples)
    assert np.allclose(restored.axes.anchor[1],b.axes.anchor[1])


def test_cad_offsets_match_saved_derivation_and_mirror():
    mount=json.loads((Path(__file__).parents[1]/'configs/joycon_mount_cad.json').read_text())
    for side in ('left','right'):
        assert np.allclose(CONFIG['sides'][side]['joycon_offset_m'],mount['sides'][side]['joycon_offset_m'])
    l=np.array(CONFIG['sides']['left']['joycon_offset_m']);r=np.array(CONFIG['sides']['right']['joycon_offset_m'])
    assert np.allclose(l*[-1,1,1],r)

def test_calibrated_gyro_prediction_resists_single_face_jitter():
    b, corners, initial, _ = scene()
    b.G = np.eye(3)
    b.imu(0, 0, [0,0,0], [0,0,0])
    assert b.observe(corners, 0, K, np.zeros(5))
    for i in range(1,7):
        t = i * .005
        b.imu(t, t, [0,1/GYRO_SCALE,0], [0,0,0])
    predicted = b.R.copy()
    noisy = predicted @ Rotation.from_euler('x', 12, degrees=True).as_matrix()
    corrected = b.corrected_orientation(noisy, t, False)
    error = Rotation.from_matrix(predicted.T @ corrected).magnitude()
    assert 0 < np.rad2deg(error) < 1
    assert np.isclose(Rotation.from_matrix(initial.T @ predicted).magnitude(), .03)

def test_shipped_mount_has_proper_imu_rotations_for_both_hands():
    for side in ('left', 'right'):
        body = MarkerJoyConFusion(CONFIG['sides'][side])
        assert np.allclose(body.G.T @ body.G, np.eye(3))
        assert np.isclose(np.linalg.det(body.G), 1)
    assert not np.allclose(CONFIG['sides']['left']['gyro_to_body'], CONFIG['sides']['right']['gyro_to_body'])
