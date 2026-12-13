import threading
from types import SimpleNamespace

from tracker.devices import identity, joycon_profile
from tracker.imu import Recorder


def test_selected_hand_reconnects_only_to_its_device(monkeypatch):
    target = identity(b"second")
    reader = Recorder.__new__(Recorder)
    reader.selected = {"left": target}
    reader.stop = threading.Event()
    calls = []
    def enumerate_pair(pid):
        calls.append("enumerated")
        first = {identity(b"first"): {"path": b"first"}}
        if len(calls) > 1:
            first[target] = {"path": b"second"}
        return first
    def open_path(path):
        assert path == b"second"
        reader.stop.set()
        raise OSError("end of test")
    monkeypatch.setattr("tracker.devices.joycon_list", enumerate_pair)
    monkeypatch.setattr("tracker.imu.hid.device",lambda:SimpleNamespace(open_path=open_path,close=lambda:None))
    reader.read(0x2006,"left")
    assert len(calls)==2


def test_individual_bias_profiles(tmp_path):
    assert joycon_profile(tmp_path,"left",identity(b"a")) != joycon_profile(tmp_path,"left",identity(b"b"))
