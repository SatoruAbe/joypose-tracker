"""Causal output smoothing that does not feed back into pose matching."""

import numpy as np


class AdaptivePositionSmoother:
    """Follow predicted motion quickly while damping isolated position jumps.

    This is an alpha-beta style display/output filter. The velocity estimate
    comes only from previous smoothed positions, so a single noisy visual
    correction cannot immediately force a high-gain update.
    """

    def __init__(self, base_gain=.25, velocity_gain=1.5, max_gain=.8,
                 max_lag_m=.012):
        self.base_gain = float(base_gain)
        self.velocity_gain = float(velocity_gain)
        self.max_gain = float(max_gain)
        self.max_lag_m = float(max_lag_m)
        self.position = None
        self.last_raw = None
        self.velocity = np.zeros(3)
        self.time = None

    def step(self, time_s, measurement):
        if measurement is None:
            return None
        measurement = np.asarray(measurement, float)
        if measurement.shape != (3,) or not np.isfinite(measurement).all():
            raise ValueError("Position smoothing requires finite XYZ")
        if self.position is None or self.time is None or not 0 < time_s-self.time <= .2:
            self.position = measurement.copy()
            self.last_raw = measurement.copy()
            self.velocity[:] = 0
            self.time = float(time_s)
            return self.position.copy()
        dt = float(time_s-self.time)
        predicted = self.position + self.velocity*dt
        gain = np.clip(self.base_gain + self.velocity_gain*np.linalg.norm(self.velocity),
                       self.base_gain, self.max_gain)
        updated = predicted + gain*(measurement-predicted)
        # The prediction must not create a larger one-frame jump than the
        # upstream tracker itself produced (apart from a 5 mm settling step).
        step = updated-self.position
        max_step = max(.005, float(np.linalg.norm(measurement-self.last_raw)))
        if np.linalg.norm(step) > max_step:
            updated = self.position + step*(max_step/np.linalg.norm(step))
        lag = measurement-updated
        if np.linalg.norm(lag) > self.max_lag_m:
            updated = measurement - lag*(self.max_lag_m/np.linalg.norm(lag))
        instant_velocity = (updated-self.position)/dt
        self.velocity = .65*self.velocity + .35*instant_velocity
        self.position = updated
        self.last_raw = measurement.copy()
        self.time = float(time_s)
        return updated.copy()
