"""Short horizon IMU assisted candidate gate, with automatic uncertainty growth."""
import numpy as np


class MotionGate:
    def __init__(self, max_age=0.35, min_radius_m=None, max_radius_m=None,
                 accel_radius_gain_s2=0., center_accel_scale=1.):
        self.max_age = max_age
        self.min_radius_m = min_radius_m
        self.max_radius_m = max_radius_m
        self.accel_radius_gain_s2 = accel_radius_gain_s2
        self.center_accel_scale = center_accel_scale
        self.time = None
        self.center = None
        self.velocity = np.zeros(2)

    def update(self, time_s, center):
        center = np.asarray(center, float)
        if self.time is not None:
            dt = time_s - self.time
            if 0.005 < dt < 0.2:
                measured = (center - self.center) / dt
                self.velocity = 0.6 * self.velocity + 0.4 * measured
            elif dt >= self.max_age:
                self.velocity[:] = 0
        self.time, self.center = time_s, center

    def predict(self, time_s, acceleration_xy, pixels_per_m):
        if self.time is None:
            return None
        dt = time_s - self.time
        if dt < 0 or dt > self.max_age:
            return None
        acceleration = np.clip(np.asarray(acceleration_xy, float), -30, 30)
        center = (self.center + self.velocity * dt
                  + 0.5 * self.center_accel_scale * acceleration[:2]
                  * pixels_per_m * dt * dt)
        # Unmodelled hand acceleration, IMU bias, and camera/IMU alignment dominate quickly.
        if self.min_radius_m is not None and self.max_radius_m is not None:
            uncertainty_m = (self.min_radius_m + .5 * 4 * dt * dt + .04 * dt
                             + self.accel_radius_gain_s2 * np.linalg.norm(acceleration))
            radius = np.clip(uncertainty_m, self.min_radius_m,
                             self.max_radius_m) * pixels_per_m
        else:
            radius = min(220, 55 + 0.5 * 8 * pixels_per_m * dt * dt + 35 * dt)
        return center, radius
