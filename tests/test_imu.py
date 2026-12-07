import csv
import struct
from tracker.imu import Recorder, decode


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
