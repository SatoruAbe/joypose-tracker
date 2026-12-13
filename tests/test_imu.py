import csv
import json
import struct
from tracker.imu import Recorder, decode
from tracker.imu_orientation import orientation_at_frames
import numpy as np


def test_sync(tmp_path,monkeypatch):
    monkeypatch.setattr('tracker.imu.hid.enumerate',lambda *args: [])
    r=Recorder()
    packet=bytes([48,255])+bytes(11)+struct.pack('<18h',*range(-9,9))
    for side in r.samples:
        r.samples[side].extend(decode(packet,side,10.015))
    path=tmp_path/'clip.avi'
    r.finish(path,[10.,10.033])
    rows=list(csv.DictReader(path.with_suffix('.imu.csv').open()))
    assert len(rows)==6 and {x['side'] for x in rows}=={'left','right'}
    assert abs(float(rows[0]['estimated_s'])-.005)<1e-6
    assert rows[0]['ax_raw']=='-9' and rows[-1]['gz_raw']=='8'
    assert len(path.with_suffix('.frames.csv').read_text().splitlines())==3


def test_space_reset_keeps_three_second_imu_preroll(tmp_path, monkeypatch):
    monkeypatch.setattr('tracker.imu.hid.enumerate', lambda *args: [])
    recorder = Recorder()
    packet = bytes([48, 255])+bytes(11)+struct.pack('<18h', *range(-9, 9))
    for side in recorder.samples:
        recorder.samples[side].extend(decode(packet, side, 9.015))
    recorder.reset_reference(10.)
    for side in recorder.samples:
        recorder.samples[side].extend(decode(packet, side, 10.515))
    recorder.complete_reset(13.)
    for side in recorder.samples:
        recorder.samples[side].extend(decode(packet, side, 14.515))
        recorder.samples[side].extend(decode(packet, side, 16.015))
    path = tmp_path/'new-clip.avi'
    recorder.finish(path, [16., 16.033])
    rows = list(csv.DictReader(path.with_suffix('.imu.csv').open()))
    assert len(rows) == 18
    assert min(float(row['estimated_s']) for row in rows) < -5.4
    assert max(float(row['estimated_s']) for row in rows) > 0
    metadata = json.loads(path.with_suffix('.recording.json').read_text())
    assert metadata['reset_before_video_s'] == 6.
    assert metadata['calibration_completed_before_video_s'] == 3.
    assert metadata['imu_preroll_samples'] == {'left': 6, 'right': 6}
    assert metadata['imu_calibration_samples'] == {'left': 3, 'right': 3}


def test_orientation_prefers_stationary_preroll_for_gyro_bias(tmp_path):
    path = tmp_path/'preroll.imu.csv'
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['estimated_s', 'side', 'ax_raw', 'ay_raw', 'az_raw',
                         'gx_raw', 'gy_raw', 'gz_raw'])
        for timestamp in np.linspace(-6., -3.02, 60):
            writer.writerow([timestamp, 'left', 4096, 0, 0, 20, 0, 0])
        for timestamp in np.linspace(-2.99, -.02, 100):
            writer.writerow([timestamp, 'left', 4096, 0, 0, 100, 0, 0])
        for timestamp in np.linspace(0, 1., 101):
            writer.writerow([timestamp, 'left', 4096, 0, 0, 100, 0, 0])
    path.with_name('preroll.recording.json').write_text(json.dumps({
        'calibration_completed_before_video_s': 3.}))
    rotations = orientation_at_frames(path, np.array([0., .5, 1.]),
                                      'left', np.eye(3))
    from scipy.spatial.transform import Rotation
    angle = Rotation.from_matrix(rotations[-1]).magnitude()
    assert np.rad2deg(angle) > 3

def test_system_buttons_minus_and_plus_only():
    from tracker.imu import touch_input
    for side, expected in [('left', 1), ('right', 2)]:
        packet = bytearray(49)
        for shared in (0, 1, 2, 16):
            packet[4] = shared
            assert bool(touch_input(packet, side)[0] & 32) == (shared == expected)
