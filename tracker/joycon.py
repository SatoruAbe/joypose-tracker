"""Read-only HID discovery. Enumeration is not proof of a live IMU stream."""
from dataclasses import dataclass

NINTENDO_VID = 0x057E
JOYCON_PRODUCTS = {0x2006: 'left', 0x2007: 'right'}


@dataclass(frozen=True)
class DeviceStatus:
    side: str
    name: str
    path: bytes
    openable: bool
    detail: str


def discover(hid_module=None):
    if hid_module is None:
        import hid as hid_module
    found = {}
    for info in hid_module.enumerate(NINTENDO_VID):
        side = JOYCON_PRODUCTS.get(info.get('product_id'))
        if not side or side in found:
            continue
        path = info.get('path', b'')
        name = info.get('product_string') or f'Joy-Con ({side})'
        try:
            device = hid_module.device()
            device.open_path(path)
            device.close()
            openable, detail = True, 'HID open OK; IMU not started'
        except (OSError, IOError, ValueError) as exc:
            openable, detail = False, f'HID detected; open failed: {type(exc).__name__}'
        found[side] = DeviceStatus(side, name, path, openable, detail)
    return found
