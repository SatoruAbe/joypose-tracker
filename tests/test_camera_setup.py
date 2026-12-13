import cv2
import numpy as np
from tracker.camera import fit_chessboard
from tracker.camera_setup import calibration_path, selected_camera, atomic_write
from tracker.markers import Calibration


def test_separate_camera_profiles(tmp_path, monkeypatch):
    from tracker.devices import CameraDevice
    import pytest
    a,b = CameraDevice("aaa", "USB", 0), CameraDevice("bbb", "USB", 1)
    devices = [a,b]
    monkeypatch.setattr("tracker.camera_setup.cameras", lambda:devices)
    path = calibration_path(tmp_path, 1)
    atomic_write(path, lambda f: np.savez(f, K=np.eye(3), dist=np.zeros(5), image_size=(1280,720)))
    atomic_write(tmp_path/'settings/camera.json', lambda f: f.write(b'{"id":"bbb"}'))
    devices[:] = [CameraDevice("bbb","USB",0), CameraDevice("aaa","USB",1)]
    assert selected_camera(tmp_path) == 0
    assert calibration_path(tmp_path,0) == path
    assert Calibration.load(path).image_size == (1280,720)
    assert calibration_path(tmp_path,1) != path
    devices.pop(0)
    with pytest.raises(ValueError): selected_camera(tmp_path)


def test_known_intrinsics():
    K = np.array([[950.,0,620],[0,940.,355],[0,0,1.]])
    grid = np.zeros((54,3), np.float32)
    grid[:,:2] = np.mgrid[:9,:6].T.reshape(-1,2)*.02
    corners = [cv2.projectPoints(grid, np.array([.11*i-.32,.15*np.sin(i),.05*i]),
               np.array([-.11+.01*i,-.05,.48+.025*i]), K, None)[0] for i in range(9)]
    rms, recovered, _ = fit_chessboard(corners,(1280,720),(9,6),.02)
    assert rms < .001
    np.testing.assert_allclose(recovered, K, atol=.05)

def test_charuco_plate_rotation_and_occlusion():
    from tracker.charuco_plate import CharucoPlate
    plate = CharucoPlate()
    image = plate.board.generateImage((480, 640))
    image[:160] = 255
    observed = plate.observe(cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE))
    assert observed is not None
    objects, pixels = observed
    assert 6 <= len(objects) == len(pixels) < 35
