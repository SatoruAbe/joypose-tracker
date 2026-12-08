"""Causal camera-frame translation EKF for an IMU attitude plus visual rays.

The recorded gyro attitude is supplied separately. This filter estimates
position, velocity, and residual camera-frame accelerometer bias. It does not
claim to estimate attitude or gyro bias from the current image matcher.
"""

import numpy as np


class VisualInertialEKF:
    def __init__(self, position, time_s=0., visual_timeout_s=.25,
                 acceleration_noise=2.5, bias_walk=0.15):
        self.state = np.zeros(9, dtype=float)
        self.state[:3] = np.asarray(position, dtype=float)
        self.initial_position = self.state[:3].copy()
        self.covariance = np.diag([.008**2]*3 + [.10**2]*3 + [.5**2]*3)
        self.time_s = float(time_s)
        self.last_visual_s = float(time_s)
        self.last_depth_s = float(time_s)
        self.visual_timeout_s = float(visual_timeout_s)
        self.acceleration_noise = float(acceleration_noise)
        self.bias_walk = float(bias_walk)
        self.last_nis = None
        self.last_rejection = None
        self._reacquire_ray = None
        self._reacquire_count = 0
        self._reacquire_time_s = None

    @property
    def position(self):
        return self.state[:3].copy()

    @property
    def position_std_mm(self):
        return np.sqrt(np.maximum(np.diag(self.covariance)[:3], 0.))*1000

    def predict(self, time_s, acceleration):
        self.last_nis = None
        self.last_rejection = None
        dt = float(time_s - self.time_s)
        if dt < -1e-7:
            raise ValueError("IMU/camera timestamps moved backwards")
        if dt <= 0:
            return self.position
        acceleration = np.asarray(acceleration, dtype=float)
        if acceleration.shape != (3,) or not np.isfinite(acceleration).all():
            raise ValueError("Acceleration must be a finite 3-vector")
        # A packet gap has unknown motion. Integrate at most 0.2 s, but grow
        # uncertainty over the entire gap rather than pretending it was short.
        integration_dt = min(dt, .2)
        old_depth = self.state[2]
        hold_depth = time_s-self.last_depth_s > self.visual_timeout_s
        a = (acceleration - self.state[6:9])*.3
        a *= min(1., 6./max(np.linalg.norm(a), 1e-12))
        self.state[:3] += self.state[3:6]*integration_dt + .5*a*integration_dt**2
        self.state[3:6] = (self.state[3:6] + a*integration_dt)*np.exp(-integration_dt/.45)
        speed = np.linalg.norm(self.state[3:6])
        if speed > .6:
            self.state[3:6] *= .6/speed
        # A monocular observation cannot restore metric depth after arbitrary
        # IMU drift. Bound the unverified working range around the anchor.
        self.state[:2] = np.clip(self.state[:2], self.initial_position[:2]-.5,
                                 self.initial_position[:2]+.5)
        self.state[2] = np.clip(self.state[2],
                                max(.2, self.initial_position[2]-.35),
                                self.initial_position[2]+.35)
        if hold_depth:
            self.state[2] = old_depth
            self.state[5] = 0.
        f = np.eye(9)
        f[:3, 3:6] = np.eye(3)*integration_dt
        f[:3, 6:9] = -np.eye(3)*.15*integration_dt**2
        f[3:6, 3:6] = np.eye(3)*np.exp(-integration_dt/.45)
        f[3:6, 6:9] = -np.eye(3)*.3*integration_dt*np.exp(-integration_dt/.45)
        if hold_depth:
            f[2, :] = 0.; f[2, 2] = 1.
            f[5, :] = 0.
        g = np.zeros((9, 6))
        g[:3, :3] = np.eye(3)*.5*integration_dt**2
        g[3:6, :3] = np.eye(3)*integration_dt
        g[6:9, 3:6] = np.eye(3)*np.sqrt(dt)
        q = np.diag([self.acceleration_noise**2]*3 + [self.bias_walk**2]*3)
        self.covariance = f @ self.covariance @ f.T + g @ q @ g.T
        if hold_depth:
            # Held output is not evidence that the real depth stayed fixed.
            self.covariance[2, 2] += .2**2*dt
        if dt > integration_dt:
            self.covariance[:6, :6] += np.eye(6)*(dt-integration_dt)*.05
        self.covariance = (self.covariance+self.covariance.T)*.5
        self.time_s = float(time_s)
        return self.position

    def _update(self, observation, expected, jacobian, variance, gate, frozen=(), ray_ratio=None):
        residual = np.asarray(observation, float)-np.asarray(expected, float)
        r = np.eye(len(residual))*variance
        s = jacobian @ self.covariance @ jacobian.T + r
        nis = float(residual @ np.linalg.solve(s, residual))
        self.last_nis = nis
        if not np.isfinite(nis) or nis > gate:
            self.last_rejection = "innovation"
            return False
        gain = np.linalg.solve(s, jacobian @ self.covariance).T
        if ray_ratio is not None:
            # Constrain the correction in (x/z, y/z, z), then map it back.
            # Merely zeroing K_z can reverse the image-plane correction when
            # position and depth are correlated. This preserves H @ K while
            # moving the depth contribution into the X/Y correction.
            gain[:2, :] -= np.asarray(ray_ratio)[:, None]*gain[2:3, :]
        # Schmidt-style update: retain unobserved depth-related state while
        # propagating its uncertainty through the Joseph covariance update.
        if frozen:
            gain[list(frozen), :] = 0.
        self.state += gain @ residual
        identity_minus = np.eye(9)-gain @ jacobian
        self.covariance = (identity_minus @ self.covariance @ identity_minus.T
                           + gain @ r @ gain.T)
        self.covariance = (self.covariance+self.covariance.T)*.5
        self.last_rejection = None
        return True

    def update_ray(self, time_s, ray, sigma_px=8., focal_px=900.):
        """Update x/z,y/z; retain uncertain monocular depth."""
        ray = np.asarray(ray, float)
        if ray.shape != (2,) or not np.isfinite(ray).all():
            return False
        x, y, z = self.state[:3]
        if z <= .1:
            return False
        jacobian = np.zeros((2, 9))
        jacobian[0, :3] = [1/z, 0, -x/z**2]
        jacobian[1, :3] = [0, 1/z, -y/z**2]
        accepted = self._update(ray, [x/z, y/z], jacobian,
                                (sigma_px/focal_px)**2, 9.21, frozen=(2, 5, 8),
                                ray_ratio=(x/z, y/z))
        if accepted:
            self.last_visual_s = float(time_s)
            self._reacquire_ray = None
            self._reacquire_count = 0
            self._reacquire_time_s = None
        return accepted

    def reacquire_ray(self, time_s, ray):
        """Reanchor a consistently seen image ray after an innovation failure."""
        ray = np.asarray(ray, float)
        if ray.shape != (2,) or not np.isfinite(ray).all():
            return False
        # Multiple fallback paths can propose a ray in the same frame. These
        # are one observation, not independent evidence for reacquisition.
        if self._reacquire_time_s is not None and time_s <= self._reacquire_time_s:
            return False
        if self._reacquire_time_s is not None and time_s-self._reacquire_time_s > .5:
            self._reacquire_count = 0
            self._reacquire_ray = None
        self._reacquire_time_s = float(time_s)
        if (self._reacquire_ray is not None and
                np.linalg.norm(ray-self._reacquire_ray) < .08):
            self._reacquire_count += 1
        else:
            self._reacquire_count = 1
        self._reacquire_ray = ray.copy()
        if self._reacquire_count < 3:
            return False
        self.state[:2] = ray*self.state[2]
        self.state[3:5] = 0.
        self.covariance[:2, :] = 0.
        self.covariance[:, :2] = 0.
        self.covariance[0, 0] = self.covariance[1, 1] = .025**2
        self.last_visual_s = float(time_s)
        self._reacquire_ray = None
        self._reacquire_count = 0
        return True

    def update_depth(self, time_s, depth_m, sigma_m=.08):
        if not np.isfinite(depth_m) or not .1 < depth_m < 3.:
            return False
        jacobian = np.zeros((1, 9))
        jacobian[0, 2] = 1.
        # A single monocular scale choice can be wrong under occlusion. Raise
        # measurement variance enough to limit its one-frame correction while
        # still allowing sustained evidence to move the depth estimate.
        residual = abs(depth_m-self.state[2])
        if residual > .005:
            target_gain = min(.99, .005/residual)
            sigma_m = max(sigma_m, np.sqrt(max(0.,
                self.covariance[2, 2]*(1/target_gain-1))))
        accepted = self._update([depth_m], [self.state[2]], jacobian,
                                sigma_m**2, 6.63)
        if accepted:
            self.last_depth_s = float(time_s)
        return accepted

    def status(self, time_s, ray_accepted=False, depth_accepted=False):
        if depth_accepted:
            return "VISION"
        if ray_accepted:
            return "XY_ONLY"
        return ("PRED" if time_s-self.last_visual_s <= self.visual_timeout_s
                else "IMU_LOST")
