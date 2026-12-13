"""Initialize the per-user data directory used by the Windows executable."""
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile


def copy_missing(source, target):
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        staging = Path(temp.name)
    try:
        shutil.copyfile(source, staging)
        try:
            # On Windows rename publishes the complete file without replacing an existing one.
            staging.rename(target)
        except FileExistsError:
            pass
    finally:
        staging.unlink(missing_ok=True)


def initialize_user_data(install, local_app_data):
    root = Path(local_app_data) / "JoyPoseTracker"
    for rel in ("configs/cube_imu.json", "configs/headset_marker_layout.json", "calibration.npz"):
        copy_missing(install / rel, root / rel)
    settings = install / "settings"
    for pattern in ("*.json", "cameras/*.json", "cameras/*.npz", "joycons/*.json"):
        for source in settings.glob(pattern):
            copy_missing(source, root / source.relative_to(install))
    return root
