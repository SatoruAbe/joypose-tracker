"""Manual image controls for the selected MSMF camera."""
import math

import cv2

from .devices import read_settings

CONTROLS = {
    "gain": ("ゲイン", cv2.CAP_PROP_GAIN),
    "exposure": ("露光", cv2.CAP_PROP_EXPOSURE),
    "brightness": ("明るさ", cv2.CAP_PROP_BRIGHTNESS),
    "contrast": ("コントラスト", cv2.CAP_PROP_CONTRAST),
}


def profile_path(root, device):
    return root / "settings/cameras" / f"{device.key}.image.json"


def load_controls(root, device):
    return read_settings(profile_path(root, device))


def apply_controls(camera, values):
    accepted, rejected = {}, []
    for key, (label, prop) in CONTROLS.items():
        if key not in values:
            continue
        value = float(values[key])
        if not math.isfinite(value):
            raise ValueError(f"{label}は有限の数値で指定してください")
        if camera.set(prop, value):
            actual = camera.get(prop)
            if math.isfinite(actual):
                accepted[key] = actual
                continue
        rejected.append(label)
    return accepted, rejected
