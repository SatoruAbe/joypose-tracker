import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from tracker.shaded_render import ShadedMesh
from tracker.exact_pose_match import render_pose, fit_exact_pose, draw_exact_pose
from tracker.two_tone import template_two_tone


def test_exact_fit_projection_and_geodesic_bound():
    vertices = np.array([[-.02,-.05,0],[.02,-.05,0],[.02,.05,0],[-.02,.05,0],
                         [-.012,-.02,-.003],[.005,-.02,-.003],
                         [.005,-.005,-.003],[-.012,-.005,-.003]],np.float32)
    mesh = ShadedMesh(vertices, np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7]]),
                      np.array([[115,45,120]]*2+[[25,25,25]]*2,np.float32))
    k = np.array([[700.,0,320],[0,700.,240],[0,0,1.]])
    d = np.zeros(5)
    imu = Rotation.identity()
    truth = np.r_[Rotation.from_euler('z',3,degrees=True).as_rotvec(), [.01,.005,.65]]
    frame = np.zeros((480,640,3),np.uint8)
    (x,y,w,h),(im,mask) = render_pose(mesh,truth,k,d,frame.shape)
    frame[y:y+h,x:x+w] = im
    whole_mask = np.zeros(frame.shape[:2],np.uint8)
    whole_mask[y:y+h,x:x+w] = mask
    contour = max(cv2.findContours(whole_mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea)
    tone = template_two_tone(frame,whole_mask)
    distance = cv2.distanceTransform(255-cv2.Canny(tone,50,150),cv2.DIST_L2,3)
    fit = fit_exact_pose(contour,mesh,imu.as_matrix(),k,d,frame,distance,
                         previous=np.r_[np.zeros(3),[.012,.007,.66]])
    assert fit is not None
    pose = fit[0]
    assert np.rad2deg((Rotation.from_rotvec(pose[:3])*imu.inv()).magnitude()) <= 5.00001
    assert np.rad2deg((Rotation.from_rotvec(pose[:3]) *
                      Rotation.from_rotvec(truth[:3]).inv()).magnitude()) < 2.
    assert np.linalg.norm(pose[3:]-truth[3:]) < .008
    canvas = np.zeros_like(frame)
    rendered_mask = draw_exact_pose(canvas,mesh,pose,k,d)
    (x,y,w,h),(_,expected) = render_pose(mesh,pose,k,d,frame.shape)
    full = np.zeros(frame.shape[:2],bool); full[y:y+h,x:x+w] = expected>0
    np.testing.assert_array_equal(rendered_mask,full)
    assert (rendered_mask & (whole_mask>0)).sum()/(rendered_mask | (whole_mask>0)).sum() > .85


def test_carried_visual_correction_stays_inside_imu_bound():
    from tracker.orientation_anchor import VisualOrientationAnchor
    anchor = VisualOrientationAnchor()
    imu = Rotation.identity().as_matrix()
    visual = Rotation.from_euler('z', 9, degrees=True).as_matrix()
    for tick in range(30):
        anchor.update(tick/30, imu, visual)
        angle = Rotation.from_matrix(anchor.predict(imu)).magnitude()
        assert np.rad2deg(angle) <= 5.000001


def test_depth_is_resolved_per_pixel_not_per_triangle_average():
    from tracker.depth_render import rasterize
    points = np.array([[0.,0.],[20.,0.],[0.,20.]]*2)
    depths = np.array([1.,3.,3.,2.,2.,2.])
    faces = np.array([[0,1,2],[3,4,5]])
    colors = np.array([[0,0,255],[255,0,0]],np.uint8)
    image,mask,ids = rasterize(points,depths,faces,colors,24,24)
    assert ids[1,1] == 0
    assert ids[1,16] == 1
    assert ids[23,23] == -1 and mask[23,23] == 0


def test_color_recovery_far_from_optical_axis_preserves_depth_and_rotation():
    from tracker.exact_pose_match import pose_hull, align_exact_pose_xy_to_color
    from tracker.color_constraint import color_support
    vertices = np.array([[x,y,z] for x in (-.02,.02) for y in (-.05,.05)
                          for z in (-.01,.01)],np.float32)
    mesh = ShadedMesh(vertices,np.array([[0,1,2]]),np.array([[100,100,100]]))
    k=np.array([[700.,0,320],[0,700.,240],[0,0,1.]])
    d=np.array([-.15,.03,0.,0.,0.])
    truth=np.r_[Rotation.from_euler('xyz',[30,25,10],degrees=True).as_rotvec(),[.13,.02,.7]]
    projected=pose_hull(mesh,truth,k,d)
    # Only a small visible patch is required to fit inside the model.
    center=projected.mean(0)
    contour=np.rint(center+.35*(projected-center)).astype(np.int32).reshape(-1,1,2)
    lost=truth.copy();lost[3:5]+=[-.4,-.1]
    result=align_exact_pose_xy_to_color(mesh,lost,contour,k,d)
    assert result is not None
    aligned,shift=result
    assert shift>100
    np.testing.assert_array_equal(aligned[:3],lost[:3])
    assert aligned[5]==lost[5]
    assert color_support(pose_hull(mesh,aligned,k,d),contour)>=.8
