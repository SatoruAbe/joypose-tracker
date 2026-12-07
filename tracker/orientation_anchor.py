"""A bounded camera correction carried forward on top of IMU orientation."""

import numpy as np
from scipy.spatial.transform import Rotation


class VisualOrientationAnchor:
    def __init__(self, gain=.35, max_innovation_deg=10., max_step_deg=3.):
        self.gain = float(gain)
        self.max_innovation_deg = float(max_innovation_deg)
        self.max_step_deg = float(max_step_deg)
        self.correction = Rotation.identity()
        self.last_update_s = None

    def predict(self, imu_rotation):
        """Apply the last accepted camera correction to a camera-frame IMU pose."""
        return (self.correction * Rotation.from_matrix(imu_rotation)).as_matrix()

    def update(self, time_s, imu_rotation, visual_rotation):
        """Softly reanchor when the camera/IMU angular disagreement is plausible."""
        predicted = self.correction * Rotation.from_matrix(imu_rotation)
        error = Rotation.from_matrix(visual_rotation) * predicted.inv()
        residual = error.as_rotvec()
        angle_deg = float(np.rad2deg(np.linalg.norm(residual)))
        if not np.isfinite(angle_deg) or angle_deg > self.max_innovation_deg:
            return False, angle_deg
        step = residual * self.gain
        step_deg = float(np.rad2deg(np.linalg.norm(step)))
        if step_deg > self.max_step_deg:
            step *= self.max_step_deg / step_deg
        self.correction = Rotation.from_rotvec(step) * self.correction
        correction = self.correction.as_rotvec()
        norm = np.linalg.norm(correction)
        if norm > np.deg2rad(5.):
            self.correction = Rotation.from_rotvec(correction*np.deg2rad(5.)/norm)
        self.last_update_s = time_s
        return True, angle_deg
