"""Short horizon 3D translation filter with IMU prediction and visual updates."""

import numpy as np


class TranslationFilter:
    def __init__(self, max_prediction_age=.25, min_radius_m=.01, max_radius_m=.05,
                 accel_radius_gain_s2=0., center_accel_scale=1., max_depth_innovation_m=.05,
                 full_3d_radius_gate=False, continuous_output=False):
        self.max_prediction_age = max_prediction_age
        self.min_radius_m = min_radius_m
        self.max_radius_m = max_radius_m
        self.accel_radius_gain_s2 = accel_radius_gain_s2
        self.center_accel_scale = center_accel_scale
        self.max_depth_innovation_m = max_depth_innovation_m
        self.full_3d_radius_gate = full_3d_radius_gate
        self.continuous_output = continuous_output
        self.position = None
        self.velocity = np.zeros(3)
        self.time = None
        self.last_visual_time = None
        self.last_depth_time = None
        self.reacquire_xy = None
        self.reacquire_count = 0

    def radius(self, age, acceleration_magnitude=0.):
        return float(np.clip(self.min_radius_m + .5 * 4 * age**2 + .04 * age
                             + self.accel_radius_gain_s2 * acceleration_magnitude,
                             self.min_radius_m, self.max_radius_m))

    def correct_xy_from_color(self, time_s, xy):
        """Apply an image-plane-only shell observation without changing depth."""
        if self.position is None:
            return None
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("Color correction requires finite XY")
        if np.linalg.norm(xy - self.position[:2]) > .03:
            self.velocity[:2] = 0
        self.position[:2] = xy
        self.last_visual_time = time_s
        self.reacquire_xy = None
        self.reacquire_count = 0
        return self.position.copy()

    def step(self, time_s, acceleration, measurement=None, reacquire_allowed=True,
             depth_allowed=True):
        """Return position and source status; IMU_LOST can continue after vision.

        Continuous output remains explicitly low confidence after visual expiry.
        """
        measurement = None if measurement is None else np.asarray(measurement, float)
        if self.position is None:
            if measurement is None:
                return None, "LOST"
            self.position = measurement.copy()
            self.time = self.last_visual_time = time_s
            self.last_depth_time = time_s
            self.reacquire_xy = None
            self.reacquire_count = 0
            return self.position.copy(), "VISION"

        dt = float(time_s - self.time)
        if dt < 0 or (dt > .2 and not self.continuous_output):
            self.position = None
            self.velocity[:] = 0
            return self.step(time_s, acceleration, measurement)
        if dt > .2:
            # A long sample gap cannot safely be integrated at full duration.
            dt = .2
        a = np.array(acceleration, float, copy=True)
        a *= min(1., 6. / max(np.linalg.norm(a), 1e-9))
        predicted_position = self.position + self.velocity * dt + .5 * self.center_accel_scale * a * dt**2
        predicted_velocity = .98 * self.velocity + self.center_accel_scale * a * dt
        age = time_s - self.last_visual_time

        accepted = False
        depth_accepted = False
        if measurement is not None and age <= self.max_prediction_age:
            radius = self.radius(age, np.linalg.norm(a))
            if self.full_3d_radius_gate:
                depth_accepted = (depth_allowed and
                                  np.linalg.norm(measurement - predicted_position) <= radius)
            else:
                depth_accepted = (depth_allowed and
                                  abs(measurement[2] - predicted_position[2]) <= self.max_depth_innovation_m)
            adjusted = measurement.copy()
            if not depth_accepted and measurement[2] > .1:
                # Preserve the observed image ray while holding the last
                # credible depth; raw camera X/Y scale with the bad depth.
                adjusted[:2] *= predicted_position[2] / measurement[2]
            innovation = adjusted - predicted_position
            # Update image-plane translation even if monocular depth is bad.
            if np.linalg.norm(innovation[:2]) <= radius:
                gain = np.array([.45, .45, .12 if depth_accepted else 0.])
                self.position = predicted_position + gain * innovation
                if dt > .005:
                    velocity_gain = np.array([.09, .09, .025 if depth_accepted else 0.])
                    self.velocity = predicted_velocity + velocity_gain * innovation / dt
                else:
                    self.velocity = predicted_velocity
                if not depth_accepted:
                    self.velocity[2] = 0
                else:
                    self.last_depth_time = time_s
                self.last_visual_time = time_s
                accepted = True
        if not accepted:
            self.position = predicted_position
            self.velocity = predicted_velocity
        self.time = time_s
        if accepted:
            self.reacquire_xy = None
            self.reacquire_count = 0
            return self.position.copy(), "VISION" if depth_accepted else "XY_ONLY"
        if age <= self.max_prediction_age:
            return self.position.copy(), "PRED"
        # Reacquire image-plane position near the last reliable position. A
        # remote CAD depth after a loss does not become a new 3D origin.
        if not self.continuous_output:
            self.velocity[:] = 0
        if measurement is not None:
            reacquire_radius = self.radius(age, np.linalg.norm(a))
            if self.full_3d_radius_gate:
                depth_accepted = (depth_allowed and
                                  np.linalg.norm(measurement - self.position) < reacquire_radius)
            else:
                depth_accepted = (depth_allowed and
                                  abs(measurement[2] - self.position[2]) < self.max_depth_innovation_m)
            adjusted_xy = measurement[:2] if depth_accepted else measurement[:2] * self.position[2] / max(measurement[2], .1)
        if (measurement is not None
                and np.linalg.norm(adjusted_xy - self.position[:2]) < self.radius(age, np.linalg.norm(a))):
            self.position[:2] = adjusted_xy
            if depth_accepted:
                self.position[2] = measurement[2]
                self.last_depth_time = time_s
            self.velocity[:] = 0
            self.last_visual_time = time_s
            self.reacquire_xy = None
            self.reacquire_count = 0
            return self.position.copy(), "VISION" if depth_accepted else "XY_ONLY"
        if measurement is not None and reacquire_allowed:
            if (self.reacquire_xy is not None and
                    np.linalg.norm(adjusted_xy - self.reacquire_xy) < .08):
                self.reacquire_count += 1
            else:
                self.reacquire_count = 1
            self.reacquire_xy = adjusted_xy.copy()
            if self.reacquire_count >= 3:
                # Reanchor only the image-plane ray. The old depth remains
                # unverified; this is not a full 3D visual update.
                self.position[:2] = adjusted_xy
                self.last_visual_time = time_s
                self.reacquire_xy = None
                self.reacquire_count = 0
                return self.position.copy(), "REINIT_2D"
        else:
            self.reacquire_xy = None
            self.reacquire_count = 0
        if self.continuous_output:
            return self.position.copy(), "IMU_LOST"
        return None, "LOST"
