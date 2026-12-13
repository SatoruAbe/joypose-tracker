import json, shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from tracker.layout_editor import Layout
from tracker.headset import HeadsetTracker

def test_marker_layout_roundtrip(tmp_path):
    configs = Path(__file__).resolve().parents[1] / "configs"
    for name in ("headset_marker_layout.json","cube_imu.json"):
        shutil.copy(configs/name,tmp_path/name)
    r = Rotation.from_euler("xyz",[10.,-20.,35.],degrees=True).as_matrix()
    xyz = np.array([12.,-30.,4.])
    for side in ("head","left","right"):
        model = Layout(tmp_path,side)
        original = {i:model.pose(i) for i in model.ids}
        target = model.ids[0]
        model.save(target,xyz,r)
        updated = Layout(tmp_path,side)
        for i in model.ids:
            p,rot = updated.pose(i)
            ep,er = (xyz,r) if i==target else original[i]
            np.testing.assert_allclose(p,ep)
            np.testing.assert_allclose(rot,er)
    first = HeadsetTracker(tmp_path/"headset_marker_layout.json").config["markers"][0]
    np.testing.assert_allclose(first["offset_m"],xyz/1000)
    np.testing.assert_allclose(first["rotation"],r)
