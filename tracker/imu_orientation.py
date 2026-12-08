"""Offline Joy-Con gyro orientation aligned to camera frame at a visual anchor."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


FRONT_CAD_FRAME_CHANGE = Rotation.from_euler("y", np.pi).as_matrix()


def cad_front_anchor(visual_rotation):
    """Face the CAD front and bumper toward their observed image sides.

    The source model has the controls on +Z and bumper at +Y. OpenCV camera
    coordinates use +Z away from the camera and +Y downward. A half-turn
    about X sends the controls toward the camera and the bumper upward.
    """
    image_flip = Rotation.from_euler("z", np.pi).as_matrix()
    return image_flip @ np.asarray(visual_rotation, float) @ FRONT_CAD_FRAME_CHANGE


def orientation_at_frames(imu_path, frame_times, side, anchor_rotation, anchor_frame=0,
                          body_frame_rotation=None, clock='arrival'):
    """Return CAD-to-camera rotations. The first visual pose fixes global yaw.

    Gyro scale/axis conventions follow the experimental recorder profile. This
    is a relative orientation estimate, not a factory IMU extrinsic calibration.
    """
    with open(imu_path, newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["side"] == side]
    if len(rows) < 2:
        raise ValueError(f"Insufficient IMU samples for {side}")
    times = np.asarray([float(r["estimated_s"]) for r in rows])
    if clock == 'packet':
        from .imu_timing import reconstruct_packet_clock
        rows, times, _ = reconstruct_packet_clock(rows)
    elif clock != 'arrival':
        raise ValueError('Unknown IMU clock')
    if np.any(np.diff(times) < 0):
        raise ValueError(f"IMU timestamps out of order for {side}")
    gyro = np.asarray([[float(r["g" + axis + "_raw"]) for axis in "xyz"]
                       for r in rows])
    acceleration = np.asarray([[float(r["a" + axis + "_raw"]) for axis in "xyz"]
                               for r in rows])
    quiet = np.linalg.norm(gyro, axis=1) < 150
    metadata_path = Path(str(imu_path).removesuffix('.imu.csv') + '.recording.json')
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        calibration_end_s = -float(metadata.get('calibration_completed_before_video_s', 0.))
    else:
        calibration_end_s = 0.
    preroll_quiet = quiet & (times < calibration_end_s)
    bias_window = preroll_quiet if preroll_quiet.sum() > 50 else quiet
    bias = np.median(gyro[bias_window], axis=0) if bias_window.sum() > 50 else np.zeros(3)
    gyro -= bias
    sign = 1 if side == "left" else -1
    gyro = np.column_stack((-sign * gyro[:, 1], -gyro[:, 0], -sign * gyro[:, 2]))
    acceleration = np.column_stack((-sign * acceleration[:, 1],
                                    -acceleration[:, 0], -sign * acceleration[:, 2]))

    # First integration estimates the gravity direction in the starting frame.
    matrix = np.eye(3)
    history = []
    for index, angular_velocity in enumerate(gyro):
        dt = np.clip(times[index] - times[index - 1], 0, .05) if index else 0
        matrix = matrix @ Rotation.from_rotvec(
            np.deg2rad(angular_velocity * .070 * dt)).as_matrix()
        history.append(matrix.copy())
    anchor_time = frame_times[anchor_frame]
    reference_samples = [history[k] @ acceleration[k] for k in range(len(times))
                         if abs(times[k] - anchor_time) < .2]
    if not reference_samples:
        raise ValueError(f"No IMU samples near visual anchor for {side}")
    gravity_reference = np.median(reference_samples, axis=0)
    gravity_reference /= np.linalg.norm(gravity_reference)

    matrix = np.eye(3)
    history = []
    for index, angular_velocity in enumerate(gyro):
        dt = np.clip(times[index] - times[index - 1], 0, .05) if index else 0
        matrix = matrix @ Rotation.from_rotvec(
            np.deg2rad(angular_velocity * .070 * dt)).as_matrix()
        norm = np.linalg.norm(acceleration[index])
        if 3400 < norm < 4800 and np.linalg.norm(angular_velocity) < 600:
            measured = matrix @ acceleration[index] / norm
            error = np.cross(measured, gravity_reference)
            matrix = Rotation.from_rotvec(np.clip(dt * 1.2, 0, .02) * error).as_matrix() @ matrix
        history.append(matrix.copy())

    indices = np.searchsorted(times, frame_times).clip(0, len(times) - 1)
    relative = np.asarray(history)[indices]
    origin = relative[anchor_frame].T
    change = (np.eye(3) if body_frame_rotation is None else
              np.asarray(body_frame_rotation, float))
    return np.asarray([anchor_rotation @ change.T @ origin @ current @ change
                       for current in relative])


def acceleration_at_frames(imu_path, frame_times, side, orientations,
                           body_frame_rotation=None, gravity_frame=0, clock='arrival'):
    """Approximate gravity-subtracted acceleration in the camera frame (m/s²)."""
    with open(imu_path, newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["side"] == side]
    times = np.asarray([float(r["estimated_s"]) for r in rows])
    if clock == 'packet':
        from .imu_timing import reconstruct_packet_clock
        rows, times, _ = reconstruct_packet_clock(rows)
    elif clock != 'arrival':
        raise ValueError('Unknown IMU clock')
    raw = np.asarray([[float(r["a" + axis + "_raw"]) for axis in "xyz"]
                      for r in rows])
    sign = 1 if side == "left" else -1
    body = np.column_stack((-sign * raw[:, 1], -raw[:, 0], -sign * raw[:, 2]))
    if body_frame_rotation is not None:
        body = body @ np.asarray(body_frame_rotation, float)
    indices = np.searchsorted(times, frame_times).clip(0, len(times) - 1)
    camera = np.einsum("nij,nj->ni", orientations, body[indices]) * (9.80665 / 4096)
    gravity = np.median(camera[gravity_frame:min(gravity_frame+30, len(camera))], axis=0)
    return camera - gravity
