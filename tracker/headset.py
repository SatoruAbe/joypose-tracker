"""Track the front-marker frame using a measured rigid headset layout."""
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .marker_imu import cube_pose
from .markers import pose_candidates


class MotionFilter:
    """Constant velocity Kalman update shared by three independent axes."""
    def __init__(self, position_std, velocity_std):
        self.velocity = np.zeros(3)
        self.covariance = np.diag([position_std**2, velocity_std**2])

    def correct(self, residual, dt, measurement_std, acceleration_std):
        transition = np.array([[1., dt], [0., 1.]])
        drive = np.array([.5 * dt**2, dt])
        cov = (transition @ self.covariance @ transition.T
               + acceleration_std**2 * np.outer(drive, drive))
        gain = cov[:, 0] / (cov[0, 0] + measurement_std**2)
        self.velocity += gain[1] * residual
        update = np.eye(2)
        update[:, 0] -= gain
        self.covariance = update @ cov @ update.T + measurement_std**2 * np.outer(gain, gain)
        return gain[0] * residual


class HeadsetTracker:
    def __init__(self, path):
        layout = json.loads(path.read_text(encoding='utf-8'))
        if layout['reference_id'] != 1:
            raise ValueError('Headset layout must use ID 1 as reference')
        sizes = layout['black_edge_mm']
        size = float(sizes['1']) / 1000
        if not np.isfinite(size) or size <= 0:
            raise ValueError('Invalid headset marker size')
        markers = []
        for marker_id in (1, 2, 3):
            marker = (layout['markers'].get('1', dict(rotation_matrix=np.eye(3), translation_mm=np.zeros(3)))
                      if marker_id == 1 else layout['markers'][str(marker_id)])
            if not np.isclose(float(sizes[str(marker_id)])/1000, size):
                raise ValueError('Headset tracking requires equal black-square edge lengths')
            R = np.asarray(marker['rotation_matrix'], dtype=float)
            t = np.asarray(marker['translation_mm'], dtype=float) / 1000
            if (R.shape != (3, 3) or not np.allclose(R.T @ R, np.eye(3), atol=1e-5)
                    or not np.isclose(np.linalg.det(R), 1) or t.shape != (3,)
                    or not np.isfinite(t).all()):
                raise ValueError(f'Invalid headset transform for marker {marker_id}')
            markers.append(dict(id=marker_id, rotation=R, offset_m=t))
        self.config = dict(marker_side_m=size, markers=markers)
        self.previous = None
        self.display = None
        self.display_ids = ()
        self.reset_filters()

    def reset_filters(self):
        # Position in metres, orientation in radians. Don't start with an
        # unbounded velocity on the second observation.
        self.translation_filter = MotionFilter(.006,.13)
        self.depth_filter = MotionFilter(.015,.20)
        self.rotation_filter = MotionFilter(np.deg2rad(2.5),np.deg2rad(45.))

    def single_pose(self, marker_id, corners, K, dist, recent):
        spec = self.config['markers'][marker_id - 1]
        candidates = []
        for candidate in pose_candidates(corners, self.config['marker_side_m'], K, dist):
            if candidate.error_px > 3:
                continue
            R = Rotation.from_rotvec(candidate.rvec).as_matrix() @ spec['rotation'].T
            position = candidate.tvec - R @ spec['offset_m']
            if position[2] > .01:
                candidates.append((R, position, candidate.error_px))
        if not candidates:
            return None
        best = candidates[0]
        if recent is None:
            # At startup or after a gap there is no motion history to resolve a flip.
            for R, _, error in candidates[1:]:
                angle = Rotation.from_matrix(best[0].T @ R).magnitude()
                if angle > np.deg2rad(15) and error - best[2] < .8:
                    return None
            return best
        previous_R, previous_position, dt = recent
        angular_limit = np.deg2rad(min(65, 18 + 300 * dt))
        linear_limit = .045 + 1.6 * dt
        ranked = []
        for R, position, error in candidates:
            angle = Rotation.from_matrix(previous_R.T @ R).magnitude()
            displacement = np.linalg.norm(position - previous_position)
            if angle <= angular_limit and displacement <= linear_limit:
                score = error + .65 * angle / angular_limit + .5 * displacement / linear_limit
                ranked.append((score, R, position, error))
        return min(ranked, key=lambda p: p[0])[1:] if ranked else None

    def smooth_display(self, timestamp, R, position, ids, multi, error):
        """Predict position and rotation, then correct using marker visibility."""
        if self.display is not None:
            previous_time, previous_R, previous_position = self.display
            dt = timestamp - previous_time
            if 0 < dt < .2:
                linear = self.translation_filter
                depth = self.depth_filter
                angular = self.rotation_filter
                velocity = np.r_[linear.velocity[:2], depth.velocity[2]]
                predicted_position = previous_position + dt * velocity
                predicted_R = Rotation.from_rotvec(dt * angular.velocity).as_matrix() @ previous_R
                delta = Rotation.from_matrix(R @ predicted_R.T).as_rotvec()
                residual = position - predicted_position
                if multi:
                    xy_std, z_std, angle_std = .004, .009, 1.75
                elif ids == (1,):
                    xy_std, z_std, angle_std = .006, .016, 4.5
                else:
                    xy_std, z_std, angle_std = .009, .025, 7.0
                quality = 1.+.35*max(error-.6,0.)
                if not multi and self.display_ids and not set(ids).intersection(self.display_ids):
                    # Don't turn a calibration difference into a one-frame flick.
                    quality *= 1.65
                xy = linear.correct(residual,dt,xy_std*quality,1.25)
                z = depth.correct(residual,dt,z_std*quality,1.45)
                position = predicted_position + np.r_[xy[:2],z[2]]
                if not multi:
                    angle = np.linalg.norm(delta)
                    delta *= min(1.,np.deg2rad(13.)/max(angle,1e-9))
                # Reduce process noise when still; turn it back up when the
                # filtered angular velocity indicates a sustained turn.
                motion = np.clip((np.linalg.norm(angular.velocity)-.45)/1.0,0.,1.)
                acceleration_std = 3.6 + 9.0*motion
                correction = angular.correct(delta,dt,np.deg2rad(angle_std*quality),acceleration_std)
                R = Rotation.from_rotvec(correction).as_matrix() @ predicted_R
            else:
                self.reset_filters()
        self.display = (timestamp,R,position)
        self.display_ids = ids
        return R, position

    def observe(self, detections, timestamp, K, dist):
        visible = {i: points for i, points in detections.items() if i in (1, 2, 3)}
        recent = None
        if self.previous and 0 < timestamp-self.previous[0] < .2:
            before, R, position = self.previous
            recent = (R, position, timestamp-before)
        multi = False
        if len(visible) == 1:
            marker_id, corners = next(iter(visible.items()))
            result = self.single_pose(marker_id, corners, K, dist, recent)
        else:
            joint = cube_pose(visible, self.config, K, dist, recent[0] if recent else None)
            result = joint[:3] if joint is not None else None
            multi = bool(joint and joint[3])
        if result is None:
            return None
        R, position, error = result
        if position[2] <= .01:
            return None
        self.previous = (timestamp, R, position)
        ids = tuple(sorted(visible))
        R, position = self.smooth_display(timestamp,R,position,ids,multi,error)
        return dict(R=R,position=position,error_px=error,ids=list(ids),multi=multi)
