from tracker.user_data import initialize_user_data


def test_user_settings_migrate_without_replacing_changes(tmp_path):
    install = tmp_path / "Program Files" / "JoyConTracker"
    data = tmp_path / "LocalAppData"
    for name in ("configs/cube_imu.json", "configs/headset_marker_layout.json",
                 "calibration.npz", "settings/cameras/example.image.json"):
        source = install / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"original")
    root = initialize_user_data(install,data)
    profile = root / "settings/cameras/example.image.json"
    assert profile.read_bytes() == b"original"
    profile.write_bytes(b"new")
    initialize_user_data(install,data)
    assert profile.read_bytes() == b"new"
    assert (install / profile.relative_to(root)).read_bytes() == b"original"
