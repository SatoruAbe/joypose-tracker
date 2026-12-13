"""Image-first Joy-Con pose, with observed gyro-to-rig alignment (no CAD matching)."""
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation

from .marker_imu import BodyFusion, GYRO_SCALE, cube_pose


class AutoAxes:
    """Fit gyro axes to short visual rotations; reject unexcited/inconsistent data.

    Only already received samples are used. Lag is a search parameter, not a
    calibrated camera exposure timestamp. Small interval rotation vectors are
    integrated approximately; validation limits the accepted fitting error.
    """
    def __init__(self):
        self.samples = deque(maxlen=8000)
        self.pairs = deque(maxlen=160)
        self.anchor = None
        self.attempt = -np.inf
        self.status = 'MOVE SLOWLY IN TWO ROTATION DIRECTIONS'
        self.report = None

    def imu(self, t, gyro):
        if self.samples and t <= self.samples[-1][0]:
            return
        self.samples.append((t,np.array(gyro)))

    def observe(self, t, R):
        previous = self.anchor
        if previous is None or t-previous[0] > .25:
            self.anchor = (t,R.copy()); return None
        if t-previous[0] < .08:
            return None
        self.anchor = (t,R.copy())
        vector = Rotation.from_matrix(previous[1].T@R).as_rotvec()
        if np.deg2rad(3) < np.linalg.norm(vector) < np.deg2rad(30):
            self.pairs.append((previous[0],t,vector))
        if len(self.pairs)<18 or t-self.attempt<.75:
            return None
        self.attempt=t
        samples=list(self.samples)
        if len(samples)<100:return None
        times=np.array([s[0] for s in samples]);gyro=np.array([s[1] for s in samples])
        best=None
        for lag in np.arange(-.12,.031,.01):
            source=[];target=[]
            for start,end,visual in self.pairs:
                start+=lag;end+=lag
                if start<times[0] or end>times[-1]:continue
                indices=np.flatnonzero((times>start)&(times<end))
                tt=np.r_[start,times[indices],end]
                if np.max(np.diff(tt))>.035:continue
                values=np.column_stack([np.interp(tt,times,gyro[:,k]) for k in range(3)])
                raw=np.sum((values[1:]+values[:-1])*.5*np.diff(tt)[:,None],axis=0)
                if np.linalg.norm(raw)<np.deg2rad(2):continue
                source.append(raw);target.append(visual)
            if len(source)<18:continue
            source=np.array(source);target=np.array(target)
            split=int(len(source)*.75)
            train_s,train_t=source[:split],target[:split]
            spectrum=np.linalg.svd(train_s,compute_uv=False)
            if spectrum[1]<spectrum[0]*.15 or np.sum(np.linalg.norm(train_s,axis=1))<1.5:continue
            fit,_=Rotation.align_vectors(train_t,train_s)
            errors=np.linalg.norm(fit.apply(train_s)-train_t,axis=1)
            keep=errors<max(np.deg2rad(3),np.median(errors)*2)
            if keep.mean()<.75 or keep.sum()<10:continue
            kept_spectrum=np.linalg.svd(train_s[keep],compute_uv=False)
            if kept_spectrum[1]<kept_spectrum[0]*.15:continue
            fit,_=Rotation.align_vectors(train_t[keep],train_s[keep])
            # Hold out later observations; fitting noise alone must not enable IMU.
            test_error=np.linalg.norm(fit.apply(source[split:])-target[split:],axis=1)
            rms=float(np.sqrt(np.mean(test_error**2)))
            relative=rms/float(np.sqrt(np.mean(np.sum(target[split:]**2,axis=1))))
            train_rms=float(np.sqrt(np.mean(np.sum((fit.apply(train_s[keep])-train_t[keep])**2,axis=1))))
            if rms>np.deg2rad(3) or train_rms>np.deg2rad(3) or relative>.3:continue
            score=rms+train_rms
            if best is None or score<best[0]:
                best=(score,fit.as_matrix(),dict(lag_s=float(lag),held_out_rms_deg=float(np.rad2deg(rms)),
                       train_rms_deg=float(np.rad2deg(train_rms)),pairs=len(source),relative_error=relative))
        if best is None:
            self.status='AXES LEARNING: NEED CLEAR MULTI-AXIS MOTION'
            return None
        self.report=best[2]
        self.status='AUTO AXES VALIDATED'
        return best[1]


class MarkerJoyConFusion(BodyFusion):
    def __init__(self, config):
        super().__init__(config)
        self.axes = AutoAxes()
        self.raw_omega = np.zeros(3)
        self.last_optical = None
        self.last_optical_time = None
        self.alignment_report = config.get('alignment_report')

    def discontinuity(self):
        # A transport gap invalidates IMU history, not the last optical pose.
        super().discontinuity()
        if self.last_optical is not None:
            self.R=self.last_optical.copy()
        self.reason='WAIT_MARKER_AFTER_IMU_GAP'

    def imu(self, timestamp, received, gyro_raw, accel_raw):
        self.raw_omega=(np.asarray(gyro_raw)-self.bias)*GYRO_SCALE
        self.axes.imu(timestamp,self.raw_omega)
        super().imu(timestamp,received,gyro_raw,accel_raw)

    def corrected_orientation(self, measured, timestamp, multi):
        if self.R is None or self.visual_time is None:
            return measured
        dt = timestamp - self.visual_time
        live = (self.G is not None and self.last_imu is not None
                and abs(timestamp - self.last_imu) < .1)
        predicted = self.rotation_at(timestamp) if live else None
        if predicted is None:
            if dt <= 0 or dt > .15:
                return measured
            predicted = self.R
            tau = .045  # Shorter visual-only smoothing while learning axes.
        else:
            tau = .30 if multi else .65
        residual = Rotation.from_matrix(predicted.T @ measured).as_rotvec()
        gain = -np.expm1(-min(max(dt, 0.), .1) / tau)
        return predicted @ Rotation.from_rotvec(gain * residual).as_matrix()

    def observe(self, corners, timestamp, K, dist):
        prior=None
        if self.last_optical_time is not None and 0<=timestamp-self.last_optical_time<.3:
            prior=self.rotation_at(timestamp) if self.G is not None else self.last_optical
            if prior is None:prior=self.last_optical
        result=cube_pose(corners,self.config,K,dist,prior,allow_single=True,max_single_angle=60)
        if result is None:
            self.reason='WAIT_CLEAR_MARKER'
            return False
        measured_R,measured,error,multi,_=result
        if self.G is None:
            aligned=self.axes.observe(timestamp,measured_R)
            if aligned is not None:
                self.G=aligned
                self.config['gyro_to_body']=aligned.tolist()
                self.alignment_report=self.axes.report
                self.config['alignment_report']=self.alignment_report
                self.omega=aligned@self.raw_omega
        # Images give absolute pose; IMU supplies the motion between observations.
        self.last_optical=measured_R.copy();self.last_optical_time=timestamp
        dt=None if self.visual_time is None else timestamp-self.visual_time
        if self.position is None or dt is None or dt>.3:
            position=measured;velocity=np.zeros(3)
        elif dt>0:
            prediction=self.position+self.velocity*dt
            innovation=measured-prediction
            position=prediction+.8*innovation
            velocity=np.clip(self.velocity+.06*innovation/dt,-2,2)
        else:
            position=measured;velocity=self.velocity.copy()
        self.image_reference(self.corrected_orientation(measured_R, timestamp, multi), position, error, timestamp)
        self.velocity=velocity
        return True

    def output(self, now):
        out=super().output(now)
        age=out['visual_age_s']
        image_fresh=age is not None and age<.3
        if self.G is None:
            out['rotation_valid']=out['R'] is not None and image_fresh
            out['state']=('VISION_ONLY' if age is not None and age<.1 else
                          'VISION_PREDICTED' if image_fresh else 'VISION_LOST')
            out['imu_role']='AXES_LEARNING'
        else:
            out['imu_role']='FUSED'
            if image_fresh and not out['imu_live']:
                out['rotation_valid']=True
                out['state']='VISION_ONLY_IMU_STALE'
        offset=np.asarray(self.config.get('joycon_offset_m',[0,0,0]),float)
        out['joycon_position']=None if out['position'] is None or out['R'] is None else out['position']+out['R']@offset
        out['joycon_position_valid']=out['position_valid'] and out['rotation_valid']
        out['alignment_report']=self.alignment_report
        out['axes_status']=self.axes.status
        return out

    def dump(self):
        data=super().dump()
        data.update(filter_type='marker_joycon',last_optical=None if self.last_optical is None else self.last_optical.tolist(),
                    last_optical_time=self.last_optical_time,alignment_report=self.alignment_report,
                    raw_omega=self.raw_omega.tolist(),
                    axes=dict(samples=[(t,g.tolist()) for t,g in self.axes.samples],
                              pairs=[(a,b,r.tolist()) for a,b,r in self.axes.pairs],
                              anchor=None if self.axes.anchor is None else (self.axes.anchor[0],self.axes.anchor[1].tolist()),
                              attempt=None if not np.isfinite(self.axes.attempt) else self.axes.attempt,
                              status=self.axes.status,report=self.axes.report))
        return data

    @classmethod
    def restore(cls,data):
        obj=super().restore(data)
        obj.last_optical=None if data.get('last_optical') is None else np.array(data['last_optical'])
        obj.last_optical_time=data.get('last_optical_time')
        obj.alignment_report=data.get('alignment_report')
        obj.raw_omega=np.array(data.get('raw_omega',[0,0,0]))
        a=data.get('axes',{})
        obj.axes.samples=deque(((t,np.array(g)) for t,g in a.get('samples',[])),maxlen=8000)
        obj.axes.pairs=deque(((t,u,np.array(r)) for t,u,r in a.get('pairs',[])),maxlen=160)
        if a.get('anchor') is not None:obj.axes.anchor=(a['anchor'][0],np.array(a['anchor'][1]))
        obj.axes.attempt=a.get('attempt') if a.get('attempt') is not None else -np.inf
        obj.axes.status=a.get('status',obj.axes.status);obj.axes.report=a.get('report')
        return obj


def restore_fusion(data):
    return (MarkerJoyConFusion if data.get('filter_type')=='marker_joycon' else BodyFusion).restore(data)
