"""Joy-Con gyro prediction with rigid ArUco cube pose corrections; no CAD matching."""
from collections import deque
import copy

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .markers import square_points, pose_candidates


GYRO_SCALE = np.deg2rad(.070)  # nominal; not factory gain calibration


def calibrate_axes(x_turn, y_turn):
    """Positive rotations around physical rig X and Y, integrated in raw IMU axes."""
    x, y = np.asarray(x_turn, float), np.asarray(y_turn, float)
    angles = np.linalg.norm([x, y], axis=1)
    if np.any(angles < np.deg2rad(40)) or np.any(angles > np.deg2rad(140)):
        raise ValueError('Turn each axis by about +90 degrees (allowed 40..140)')
    x, y = x / angles[0], y / angles[1]
    if abs(x @ y) > .35:
        raise ValueError('X and Y calibration rotations are not perpendicular')
    u, _, vt = np.linalg.svd(np.column_stack((x, y, np.cross(x, y))))
    raw_from_body = u @ vt
    if np.linalg.det(raw_from_body) < .99:
        raise ValueError('Invalid rotation calibration')
    return raw_from_body.T


class PacketClock:
    """Causal batch clock, nominal counter period. Reconnects invalidate integration.

    Only samples already received are used. This is not exposure/transport calibration.
    """
    def __init__(self):
        self.timer = self.end = self.arrival = None

    def push(self, rows):
        packets = [rows[i:i+3] for i in range(0, len(rows), 3)]
        accepted = []
        reset = False
        for packet in packets:
            if len(packet) != 3 or [r[4] for r in packet] != [0, 1, 2]:
                continue
            arrival, timer = float(packet[0][1]), int(packet[0][3])
            delta = None if self.timer is None else (timer-self.timer) % 256
            if delta == 0:
                continue
            broken = (delta is None or delta >= 128 or delta > 12 or
                      self.arrival is not None and arrival-self.arrival > .3)
            if broken:
                accepted = []
                reset = True
                end = 0.
            else:
                end = self.end + delta*.005
            accepted.append((end, arrival, packet))
            self.timer, self.end, self.arrival = timer, end, arrival
        if not accepted:
            return [], False
        # Align the newest received batch, not the first packet in a burst.
        shift = accepted[-1][1] - accepted[-1][0]
        if not reset:
            shift = float(np.clip(shift, -.0005, .0005))
        samples = []
        for end, arrival, packet in accepted:
            for row in packet:
                samples.append((end+shift-(2-row[4])*.005, arrival,
                                np.array(row[8:11], float), np.array(row[5:8], float)))
        self.end += shift
        return samples, reset


def translation_only(corners, R, offset, K, dist, side_m=.025, max_error_px=3.):
    """Optimize THREE translation parameters. R is supplied by IMU and is immutable."""
    body_points = square_points(side_m) + np.asarray(offset)
    return translation_from_points(corners, body_points, R, K, dist, max_error_px)


def translation_from_points(corners, body_points, R, K, dist, max_error_px=3.):
    corners = np.asarray(corners, float).reshape(-1, 2)
    body_points = np.asarray(body_points, float).reshape(-1, 3)
    oriented = body_points @ R.T
    uv = cv2.undistortPoints(corners.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    A, b = [], []
    for (u, v), (x, y, z) in zip(uv, oriented):
        A.extend(([1, 0, -u], [0, 1, -v]))
        b.extend((u*z-x, v*z-y))
    A = np.array(A)
    if np.linalg.cond(A) > 1e5:
        return None
    t = np.linalg.lstsq(A, b, rcond=None)[0]
    if np.any(oriented[:, 2]+t[2] <= .01):
        return None
    rvec = Rotation.from_matrix(R).as_rotvec()

    def residual(position):
        points = cv2.projectPoints(body_points, rvec, position, K, dist)[0].reshape(-1, 2)
        return (points-corners).ravel()

    fit = least_squares(residual, t, loss='huber', f_scale=1., max_nfev=15)
    error = float(np.sqrt(np.mean(np.sum(residual(fit.x).reshape(-1, 2)**2, axis=1))))
    if error > max_error_px or np.any(oriented[:, 2]+fit.x[2] <= .01):
        return None
    return fit.x, error


def cube_pose(detections, config, K, dist, prior=None, allow_single=False, max_single_angle=25,
              independent_multi=False):
    """Joint visible corners; gyro prior disambiguates single-plane solutions."""
    specs=[s for s in config['markers'] if s['id'] in detections]
    if not specs:return None
    points=np.vstack([square_points(config['marker_side_m'])@np.array(s['rotation']).T+s['offset_m'] for s in specs])
    image=np.vstack([detections[s['id']] for s in specs]).astype(float)
    normals=np.array([np.array(s['rotation'])[:,2] for s in specs])
    multi=any(abs(a@b)<.5 for a in normals for b in normals)
    if multi and independent_multi:
        prior = None  # A recovery observation must not be chosen by the drifted gyro.
    if prior is None and not multi and not allow_single:return None
    candidates=[]
    for s in specs:
        for c in pose_candidates(detections[s['id']],config['marker_side_m'],K,dist):
            R=Rotation.from_rotvec(c.rvec).as_matrix()@np.array(s['rotation']).T
            candidates.append((R,c.tvec-R@np.array(s['offset_m'])))
    if multi:
        ok,r,t,inliers=cv2.solvePnPRansac(points,image,K,dist,flags=cv2.SOLVEPNP_EPNP,
                                         iterationsCount=100,reprojectionError=2.5,confidence=.99)
        if ok and inliers is not None and len(inliers)>=6:
            selected=inliers.ravel()
            r,t=cv2.solvePnPRefineLM(points[selected],image[selected],K,dist,r,t)
            candidates.append((Rotation.from_rotvec(r.ravel()).as_matrix(),t.ravel()))
    ranked=[]
    for R,t in candidates:
        if np.any((points@R.T+t)[:,2]<=.01):continue
        if any((R@np.array(s['rotation'])[:,2])@(t+R@np.array(s['offset_m']))>=0 for s in specs):continue
        rv=Rotation.from_matrix(R).as_rotvec()
        projected=cv2.projectPoints(points,rv,t,K,dist)[0].reshape(-1,2)
        error=float(np.sqrt(np.mean(np.sum((projected-image)**2,axis=1))))
        if error>3:continue
        angle=0. if prior is None else float(np.degrees(Rotation.from_matrix(prior.T@R).magnitude()))
        if not multi and angle>max_single_angle:continue
        ranked.append((error+angle*.03,R,t,error,angle))
    if not ranked:return None
    ranked.sort(key=lambda r:r[0])
    best=ranked[0]
    if prior is None:
        # Two noncoplanar faces alone are not proof: reject similarly scoring distinct solutions.
        for other in ranked[1:]:
            if other[3]-best[3]<.25 and np.degrees(Rotation.from_matrix(best[1].T@other[1]).magnitude())>10:
                return None
    return best[1],best[2],best[3],multi,best[4]


class StillReference:
    """Both bottom markers, fresh calibrated IMUs, continuous stationary hold."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.started = self.last = None
        self.anchor = {}
        self.count = 0
        self.progress = 0.
        self.reason = 'SHOW 11 + 21'

    def reject(self, reason):
        self.reset()
        self.reason = reason
        return None

    def update(self, bodies, corners, timestamp, K, dist):
        poses = {}
        if self.last is not None and not 0 < timestamp-self.last <= .25:
            self.reset()
        for side, marker_id in (('left',11),('right',21)):
            b = bodies[side]
            label = side.upper()
            if b.G is None:
                return self.reject(f'{label}: COMPLETE B/X/Y AXIS CALIBRATION')
            if b.last_received is None or abs(timestamp-b.last_received) > .15:
                return self.reject(f'{label}: WAIT FOR FRESH IMU')
            if np.linalg.norm(b.omega) > np.deg2rad(20):
                return self.reject(f'{label}: ROTATING TOO FAST (>20 deg/s)')
            if marker_id not in corners:
                return self.reject(f'{label}: SHOW MARKER {marker_id}')
            pixels = np.asarray(corners[marker_id],float)
            size = np.min(np.linalg.norm(np.roll(pixels,-1,axis=0)-pixels,axis=1))
            candidates = pose_candidates(pixels,b.config['marker_side_m'],K,dist)
            if size < 30:
                return self.reject(f'{label}: MOVE MARKER CLOSER (>=30px)')
            if not candidates or candidates[0].error_px > 3:
                return self.reject(f'{label}: MARKER CORNERS UNCLEAR')
            c = candidates[0]
            Rm = Rotation.from_rotvec(c.rvec).as_matrix()
            if -Rm[2,2] < np.cos(np.deg2rad(35)):
                return self.reject(f'{label}: FACE MARKER TOWARDS CAMERA')
            if any(other.error_px-c.error_px < .25 and
                   Rotation.from_matrix(Rm.T@Rotation.from_rotvec(other.rvec).as_matrix()).magnitude()>np.deg2rad(10)
                   for other in candidates[1:]):
                return self.reject(f'{label}: POSE AMBIGUOUS; FACE CAMERA')
            spec = next(s for s in b.config['markers'] if s['id']==marker_id)
            R = Rm @ np.asarray(spec['rotation']).T
            poses[side] = (R,c.tvec-R@np.asarray(spec['offset_m']),c.error_px)
            if side in self.anchor and np.max(np.linalg.norm(pixels-self.anchor[side],axis=1)) > max(8.,size*.15):
                return self.reject(f'{label}: HOLD POSITION MORE STEADILY')
        if self.started is None:
            self.started = timestamp
            self.anchor = {s:np.asarray(corners[i]).copy() for s,i in (('left',11),('right',21))}
        self.last = timestamp
        self.count += 1
        self.progress = min(1.,timestamp-self.started)
        self.reason = 'HOLD 11 + 21 STILL'
        return poses if self.progress >= 1. and self.count >= 10 else None


class BodyFusion:
    def __init__(self, config):
        self.config = copy.deepcopy(config)
        matrix = config.get('gyro_to_body')
        self.G = None if matrix is None else np.asarray(matrix, float)
        if self.G is not None and (self.G.shape != (3,3) or not np.allclose(self.G.T@self.G,np.eye(3),atol=1e-5)
                                   or not np.isclose(np.linalg.det(self.G),1)):
            raise ValueError('gyro_to_body must be a proper rotation; mirror matrices are invalid')
        self.bias = np.array(config.get('gyro_bias_raw', [0,0,0]), float)
        self.R = None
        self.last_imu = self.last_received = self.visual_time = None
        self.gravity = None
        self.omega = np.zeros(3)
        self.history = deque(maxlen=400)
        self.position = None
        self.velocity = np.zeros(3)
        self.error = None
        self.visual_rotation_deg = None
        self.reason = 'CALIBRATE_IMU_AXES' if self.G is None else 'HOLD_11_21_STILL'

    def reference(self):
        if self.G is None:
            raise ValueError('Calibrate IMU axes with B, X, Y first')
        self.R = Rotation.from_euler('x', 180, degrees=True).as_matrix()
        self.gravity = None
        self.position = None
        self.velocity[:] = 0
        self.visual_time = None
        self.history.clear()
        if self.last_imu is not None:
            self.history.append((self.last_imu, self.R.copy()))
        self.reason = 'WAIT_MARKER'

    def image_reference(self, R, position, error, timestamp):
        """Initialize at observation time, then bridge the short IMU time offset."""
        self.R = R.copy()
        self.history.clear()
        self.history.append((timestamp,R.copy()))
        if self.last_imu is not None and self.last_imu > timestamp:
            self.R = R @ Rotation.from_rotvec(self.omega*min(.15,self.last_imu-timestamp)).as_matrix()
            self.history.append((self.last_imu,self.R.copy()))
        self.gravity = None
        self.position = position.copy()
        self.velocity[:] = 0
        self.error = error
        self.visual_time = timestamp
        self.reason = 'TRACKED'

    def discontinuity(self):
        self.R = None
        self.history.clear()
        self.last_imu = None
        self.reason = 'IMU_GAP_HOLD_11_21'

    def imu(self, timestamp, received, gyro_raw, accel_raw):
        dt = 0 if self.last_imu is None else timestamp-self.last_imu
        if dt < 0:
            return
        if dt > .03:
            self.discontinuity()
        self.last_imu, self.last_received = timestamp, received
        if self.G is None:
            return
        self.omega = self.G @ (np.asarray(gyro_raw)-self.bias)*GYRO_SCALE
        if self.R is None:
            return
        self.R = self.R @ Rotation.from_rotvec(self.omega * min(dt,.03)).as_matrix()
        accel = self.G @ np.asarray(accel_raw)
        norm = np.linalg.norm(accel)
        if 3300 < norm < 4900 and np.linalg.norm(self.omega) < 1:
            direction = self.R @ accel / norm
            if self.gravity is None:
                self.gravity = direction
            # IMU gravity correction only; images never enter the rotation update.
            correction = np.cross(direction, self.gravity)*min(dt,.03)*.3
            self.R = Rotation.from_rotvec(correction).as_matrix() @ self.R
        self.history.append((timestamp, self.R.copy()))

    def rotation_at(self, timestamp, *, require_bracket=False):
        # Exposure usually falls between two IMU samples already in memory.
        # Interpolate on SO(3); do not wait for a future packet or bridge a gap.
        later = None
        for t, R in reversed(self.history):
            if t <= timestamp:
                if timestamp-t > .1:
                    return None
                if t < timestamp and later is not None and later[0]-t <= .03:
                    fraction = (timestamp-t) / (later[0]-t)
                    increment = Rotation.from_matrix(R.T @ later[1]).as_rotvec()
                    return R @ Rotation.from_rotvec(fraction*increment).as_matrix()
                return None if require_bracket and t != timestamp else R
            later = t, R
        return None

    def observe(self, corners, timestamp, K, dist):
        rotation = self.rotation_at(timestamp)
        use_rotation=self.config.get('visual_orientation',True) and isinstance(corners,dict)
        if use_rotation:
            if self.G is None or self.last_received is None or abs(timestamp-self.last_received)>.2:
                self.reason='CALIBRATE_OR_CONNECT_IMU'
                return False
            result=cube_pose(corners,self.config,K,dist,rotation)
            if result is None:
                self.reason='POSE_REJECTED_OR_AMBIGUOUS'
                return False
            measured_R,measured,error,multi,innovation=result
            self.visual_rotation_deg=innovation
            if rotation is None:
                self.R=measured_R.copy()
                self.history.clear()
                self.history.append((timestamp,measured_R.copy()))
                self.gravity=None
            else:
                correction=Rotation.from_matrix(measured_R@rotation.T).as_rotvec()
                dt=.033 if self.visual_time is None else np.clip(timestamp-self.visual_time,.005,.1)
                gain=1-np.exp(-dt/.2)
                correction*=gain
                norm=np.linalg.norm(correction)
                if norm>np.deg2rad(5):correction*=np.deg2rad(5)/norm
                delta=Rotation.from_rotvec(correction).as_matrix()
                self.R=delta@self.R
                if self.gravity is not None:self.gravity=delta@self.gravity
                self.history=deque(((t,delta@r if t>=timestamp else r) for t,r in self.history),maxlen=400)
                # Preserve the corrected observation-time orientation in history.
                corrected=delta@rotation
                entries=list(self.history)+[(timestamp,corrected)]
                self.history=deque(sorted(entries,key=lambda x:x[0])[-400:],maxlen=400)
            result=(measured,error)
        elif rotation is None:
            self.reason = 'NO_TIMED_IMU'
            return False
        elif isinstance(corners, dict):
            image_points, object_points = [], []
            for spec in self.config['markers']:
                if spec['id'] in corners:
                    image_points.extend(corners[spec['id']])
                    object_points.extend(square_points(self.config['marker_side_m']) @
                                         np.array(spec['rotation']).T + spec['offset_m'])
            if not image_points:
                return False
            result = translation_from_points(image_points, object_points, rotation, K, dist)
        else:
            result = translation_only(corners, rotation, self.config['marker_offset_m'], K, dist,
                                      self.config['marker_side_m'])
        if result is None:
            self.reason = 'POSITION_REJECTED'
            return False
        measured, self.error = result
        dt = None if self.visual_time is None else timestamp-self.visual_time
        if self.position is None or dt is None or dt > .3:
            self.position, self.velocity = measured.copy(), np.zeros(3)
        elif dt > 0:
            # Causal alpha-beta position filter, not accelerometer double integration.
            predicted = self.position + self.velocity*dt
            innovation = measured-predicted
            self.position = predicted + .8*innovation
            self.velocity = np.clip(self.velocity + .08*innovation/dt, -3, 3)
        self.visual_time = timestamp
        self.reason = 'TRACKED'
        return True

    def output(self, now):
        age = None if self.visual_time is None else max(0., now-self.visual_time)
        imu_live = self.last_received is not None and 0 <= now-self.last_received < .15
        R = None if self.R is None else self.R.copy()
        if R is not None and imu_live and self.last_imu is not None:
            R = R @ Rotation.from_rotvec(self.omega*np.clip(now-self.last_imu,0,.03)).as_matrix()
        position = None if self.position is None else self.position + self.velocity*min(age,.15)
        state = (self.reason if R is None else 'IMU_STALE' if not imu_live else
                 'WAIT_MARKER' if position is None else 'TRACKED' if age < .1 else
                 'IMU_PREDICTED' if age < .3 else 'POSITION_HELD')
        return dict(R=R, position=position, state=state, visual_age_s=age,visual_rotation_deg=self.visual_rotation_deg,
                    imu_live=imu_live, position_valid=position is not None and age < .3,
                    rotation_valid=R is not None and imu_live, error_px=self.error)

    def dump(self):
        def encode(x):
            return x.tolist() if isinstance(x,np.ndarray) else x
        return dict(config=self.config, R=encode(self.R), bias=self.bias.tolist(),
                    last_imu=self.last_imu,last_received=self.last_received,visual_time=self.visual_time,
                    gravity=encode(self.gravity),omega=self.omega.tolist(),position=encode(self.position),
                    velocity=self.velocity.tolist(),error=self.error,reason=self.reason,
                    history=[(t,r.tolist()) for t,r in self.history])

    @classmethod
    def restore(cls, data):
        obj=cls(data['config'])
        for name in ('R','bias','gravity','omega','position','velocity'):
            value=data[name];setattr(obj,name,None if value is None else np.array(value))
        for name in ('last_imu','last_received','visual_time','error','reason'):
            setattr(obj,name,data[name])
        obj.history=deque(((t,np.array(r)) for t,r in data['history']),maxlen=400)
        return obj
