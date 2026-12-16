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
    RESYNC_ENTER_DEG = 20.
    RESYNC_EXIT_DEG = 15.
    RESYNC_AGREEMENT_DEG = 5.
    RESYNC_MAX_ERROR_PX = 1.0
    RESYNC_MAX_GAP_S = .12
    RESYNC_CONFIRM_S = .10
    RESYNC_MIN_FRAMES = 4

    def __init__(self, config):
        super().__init__(config)
        self.axes = AutoAxes()
        self.raw_omega = np.zeros(3)
        self.last_optical = None
        self.last_optical_time = None
        self.alignment_report = config.get('alignment_report')
        self.resync_candidate = None
        self.resync_blend = None
        self.resync_count = 0
        self.resync_last_deg = None

    def reference(self):
        super().reference()
        self.resync_candidate = self.resync_blend = None
        self.visual_rotation_deg = None

    def discontinuity(self):
        # A transport gap invalidates IMU history, not the last optical pose.
        super().discontinuity()
        if self.last_optical is not None:
            self.R=self.last_optical.copy()
        self.reason='WAIT_MARKER_AFTER_IMU_GAP'
        self.resync_candidate = None
        self.visual_rotation_deg = None

    def imu(self, timestamp, received, gyro_raw, accel_raw):
        self.raw_omega=(np.asarray(gyro_raw)-self.bias)*GYRO_SCALE
        self.axes.imu(timestamp,self.raw_omega)
        super().imu(timestamp,received,gyro_raw,accel_raw)

    def timed_gyro(self, timestamp, *, require_bracket=False):
        if (self.G is None or self.last_imu is None or self.last_received is None
                or abs(timestamp-self.last_received) > .15
                or abs(timestamp-self.last_imu) > .1):
            return None
        return self.rotation_at(timestamp, require_bracket=require_bracket)

    def corrected_orientation(self, measured, timestamp, multi, error=0.):
        if self.R is None or self.visual_time is None:
            return measured
        dt = timestamp-self.visual_time
        predicted = self.timed_gyro(timestamp)
        gyro = predicted is not None
        if not gyro:
            if dt <= 0 or dt > .2:
                return measured
            predicted = self.R
        # The live gyro carries fast motion. Slow, bounded visual updates
        # correct drift; a single planar marker is less reliable than two faces.
        tau = (.34 if multi else .95) if gyro else (.065 if multi else .13)
        quality = 1./(1.+.35*max(0.,error-.65)**2)
        residual = Rotation.from_matrix(predicted.T @ measured).as_rotvec()
        step = -np.expm1(-min(max(dt,0.),.1)/tau)*quality*residual
        if gyro:
            limit = np.deg2rad(65. if multi else 16.)*min(max(dt,0.),.1)
            step *= min(1.,limit/max(np.linalg.norm(step),1e-9))
        elif not multi:
            # In visual-only mode, don't immediately snap to a near-ambiguous
            # pose, but allow legitimate fast motion and repeated observations.
            step *= min(1.,np.deg2rad(370.)*min(dt,.1)/max(np.linalg.norm(step),1e-9))
        return predicted @ Rotation.from_rotvec(step).as_matrix()

    def keep_imu_history(self, predicted, corrected, timestamp):
        # Apply the exposure-time correction to the gyro trajectory already
        # integrated after exposure instead of re-building it from the last gyro.
        delta = Rotation.from_matrix(corrected @ predicted.T).as_matrix()
        self.R = delta @ self.R
        if self.gravity is not None:
            self.gravity = delta @ self.gravity
        if self.last_imu is not None and timestamp > self.last_imu:
            # A camera frame can arrive before the next HID packet. Do not
            # insert a future sample ahead of that packet in the gyro history.
            self.history = deque(((t, delta @ r if t >= self.last_imu else r)
                                  for t, r in self.history if t <= self.last_imu), maxlen=400)
            return
        before = [(t,r) for t,r in self.history if t < timestamp]
        after = [(t,delta @ r) for t,r in self.history if t > timestamp]
        self.history = deque(before+[(timestamp,corrected)]+after,maxlen=400)

    def recovery_prediction(self, predicted, timestamp):
        bracketed = self.timed_gyro(timestamp, require_bracket=True)
        if bracketed is not None:
            return bracketed
        # At rest a very short prediction is safe even if HID lags the frame.
        # During quick turns require real samples on both sides instead.
        if (predicted is None or self.last_imu is None or not 0 < timestamp-self.last_imu <= .020
                or np.linalg.norm(self.omega) > np.deg2rad(35)):
            return None
        return predicted @ Rotation.from_rotvec(self.omega*(timestamp-self.last_imu)).as_matrix()

    def compare_vision(self, predicted, comparable, measured, multi, error, timestamp):
        """Confirm a sustained common world-frame correction before re-anchoring."""
        self.visual_rotation_deg = None
        if predicted is None:
            self.resync_candidate = None
            return False, False
        delta = Rotation.from_matrix(measured @ predicted.T)
        angle = np.rad2deg(delta.magnitude())
        pending = self.resync_candidate
        # Never turn a large, unconfirmed discrepancy into visible camera twitch.
        large = angle >= (self.RESYNC_EXIT_DEG if pending else self.RESYNC_ENTER_DEG)
        if comparable:
            self.visual_rotation_deg = float(angle)
        good_image = multi and error <= self.RESYNC_MAX_ERROR_PX
        if (large and not comparable and good_image and pending
                and 0 < timestamp-pending[1] <= self.RESYNC_MAX_GAP_S):
            # A missing timing sample is not confirmation, nor a contradictory image.
            return True, False
        if not (large and comparable and good_image):
            self.resync_candidate = None
            return large, False
        # Compare residuals, not absolute poses: genuine movement can continue
        # during confirmation if both sensors still agree on that movement.
        if (pending is None or not 0 < timestamp-pending[1] <= self.RESYNC_MAX_GAP_S
                or np.rad2deg((pending[3].inv() * delta).magnitude()) > self.RESYNC_AGREEMENT_DEG):
            self.resync_candidate = (timestamp, timestamp, 1, delta)
            return True, False
        started, _, count, initial = pending
        if timestamp-started >= self.RESYNC_CONFIRM_S-1e-9 and count+1 >= self.RESYNC_MIN_FRAMES:
            self.resync_candidate = None
            return True, True
        self.resync_candidate = (started, timestamp, count+1, initial)
        return True, False

    def output_correction(self, now):
        if self.resync_blend is None:
            return Rotation.identity()
        start, duration, residual = self.resync_blend
        phase = np.clip((now-start)/duration, 0, 1)
        eased = phase*phase*(3-2*phase)
        return Rotation.from_rotvec((1-eased)*residual)

    def start_resync_blend(self, predicted, corrected, timestamp):
        # Re-anchor internal history immediately. Hide the step at the output
        # by fading an inverse world correction, without smoothing live gyro motion.
        start = max(timestamp, self.last_imu, self.last_received)
        delta_inverse = Rotation.from_matrix(predicted @ corrected.T)
        offset = (self.output_correction(start) * delta_inverse).as_rotvec()
        self.resync_blend = (start, max(.35, np.rad2deg(np.linalg.norm(offset))/120), offset)
        self.resync_count += 1
        self.resync_last_deg = float(np.rad2deg(delta_inverse.magnitude()))

    def observe(self, corners, timestamp, K, dist):
        if self.visual_time is not None and timestamp <= self.visual_time:
            return False
        prior = None
        if self.last_optical_time is not None and 0 <= timestamp-self.last_optical_time < .3:
            prior = self.timed_gyro(timestamp)
            if prior is None:
                prior = self.R if self.R is not None else self.last_optical
        result = cube_pose(corners,self.config,K,dist,prior,allow_single=True,max_single_angle=60,
                           independent_multi=True)
        independent = result is not None
        if result is None and prior is not None and corners:
            # Keep the normal gyro-assisted tracking fallback, but do not
            # let it provide its own evidence for a gyro reset.
            result = cube_pose(corners,self.config,K,dist,prior,allow_single=True,max_single_angle=60)
        if result is None:
            self.resync_candidate = None
            self.visual_rotation_deg = None
            self.reason = 'WAIT_CLEAR_MARKER'
            return False
        measured_R,measured,error,multi,_ = result
        if self.G is None:
            # Keep the axis learner's absolute input independent of its own gyro.
            aligned = self.axes.observe(timestamp,measured_R)
            if aligned is not None:
                self.G = aligned
                self.config['gyro_to_body'] = aligned.tolist()
                self.alignment_report = self.axes.report
                self.config['alignment_report'] = self.alignment_report
                self.omega = aligned @ self.raw_omega
        dt = None if self.visual_time is None else timestamp-self.visual_time
        if self.position is None or dt is None or dt > .25:
            position = measured.copy()
            velocity = np.zeros(3)
        else:
            prediction = self.position + self.velocity*dt
            innovation = measured-prediction
            speed = np.linalg.norm(self.velocity)
            # Depth from a single marker is noisier than translation in the
            # image plane. Use more gain once sustained motion is detected.
            tau = np.array([.052,.052,.083] if multi else [.090,.090,.155])
            tau /= 1. + min(1.8,3.8*speed)
            gain = -np.expm1(-dt/tau)
            position = prediction + gain*innovation
            vel_gain = -np.expm1(-dt/(.27 if multi else .31))
            velocity = np.clip(self.velocity + vel_gain*gain*innovation/max(dt,.008),-2,2)
            # A nearly still hand will not keep drifting after a noisy frame.
            velocity *= np.exp(-dt/.75)
        predicted = self.timed_gyro(timestamp)
        comparable = self.recovery_prediction(predicted, timestamp)
        comparison = predicted if comparable is None else comparable
        large, confirmed = self.compare_vision(comparison, comparable is not None,
                                               measured_R, multi and independent, error, timestamp)
        if confirmed:
            self.start_resync_blend(comparable, measured_R, timestamp)
            # Use the exposure-time delta, even if the integration state is
            # slightly earlier than exposure during the at-rest fallback.
            corrected = measured_R @ comparable.T @ predicted
        elif large:
            corrected = predicted
        else:
            corrected = self.corrected_orientation(measured_R,timestamp,multi,error)
        if predicted is None:
            self.image_reference(corrected,position,error,timestamp)
        else:
            self.keep_imu_history(predicted,corrected,timestamp)
            self.position, self.error, self.visual_time = position,error,timestamp
            self.reason = 'TRACKED'
        # Use the accepted pose, not one potentially noisy raw frame, after a gap.
        self.last_optical = (measured_R if confirmed else corrected).copy()
        self.last_optical_time = timestamp
        self.velocity = velocity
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
        if out['R'] is not None and self.resync_blend is not None:
            out['R'] = self.output_correction(now).as_matrix() @ out['R']
        out['resync_count'] = self.resync_count
        out['resync_pending'] = self.resync_candidate is not None
        out['resync_last_deg'] = self.resync_last_deg
        offset=np.asarray(self.config.get('joycon_offset_m',[0,0,0]),float)
        out['joycon_position']=None if out['position'] is None or out['R'] is None else out['position']+out['R']@offset
        out['joycon_position_valid']=out['position_valid'] and out['rotation_valid']
        out['alignment_report']=self.alignment_report
        out['axes_status']=self.axes.status
        return out

    def dump(self):
        data=super().dump()
        blend = self.resync_blend
        candidate = self.resync_candidate
        data.update(resync_blend=None if blend is None else (*blend[:2], blend[2].tolist()),
                    resync_candidate=None if candidate is None else (*candidate[:3], candidate[3].as_quat().tolist()),
                    resync_count=self.resync_count, resync_last_deg=self.resync_last_deg,
                    visual_rotation_deg=self.visual_rotation_deg)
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
        blend = data.get('resync_blend')
        if blend is not None:
            obj.resync_blend = (*blend[:2], np.array(blend[2]))
        candidate = data.get('resync_candidate')
        if candidate is not None:
            obj.resync_candidate = (*candidate[:3], Rotation.from_quat(candidate[3]))
        obj.resync_count = data.get('resync_count', 0)
        obj.resync_last_deg = data.get('resync_last_deg')
        obj.visual_rotation_deg = data.get('visual_rotation_deg')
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
