from types import SimpleNamespace

import cv2

from tracker.image_controls import apply_controls, profile_path


def test_controls_report_driver_rounding_and_rejection(tmp_path):
    class Camera:
        def set(self, prop, value):
            return prop == cv2.CAP_PROP_GAIN and value == 12.5

        def get(self, prop):
            assert prop == cv2.CAP_PROP_GAIN
            return 12

    actual, rejected = apply_controls(Camera(), {"gain":12.5, "exposure":-7})
    assert actual == {"gain":12}
    assert rejected == ["露光"]
    assert profile_path(tmp_path, SimpleNamespace(key="a")) != profile_path(tmp_path, SimpleNamespace(key="b"))
