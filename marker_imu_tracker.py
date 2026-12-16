"""Cube marker pose + Joy-Con IMU fusion, live and synchronized recording.

Keys: B bias, X/Y axis calibration, C rearm automatic reference, SPACE record, Q quit.
No CAD matching. --position-only disables visual rotation corrections.
See docs/cube_marker_imu.md before mounting.
"""
import argparse
import os
import copy
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
import queue
import threading
import textwrap
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from tracker.diagnostics import event
from tracker.image_controls import apply_controls, load_controls, profile_path
from tracker.devices import cameras as camera_devices
from tracker.camera import capture
from tracker.camera_setup import selected_camera, calibration_path, atomic_write
from tracker.devices import joycon_profile, read_settings
from tracker.markers import Calibration, square_points
from tracker.headset import HeadsetTracker
from tracker.marker_joycon import MarkerJoyConFusion, AutoAxes, restore_fusion
from tracker.marker_imu import BodyFusion, PacketClock, calibrate_axes, GYRO_SCALE, StillReference

FROZEN = getattr(sys, "frozen", False)
from tracker.user_data import initialize_user_data
ROOT = Path(__file__).resolve().parent
if FROZEN:
    ROOT = initialize_user_data(Path(sys.executable).resolve().parent, os.environ["LOCALAPPDATA"])


def encode(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


class Detector:
    def __init__(self):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 3
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)

    @staticmethod
    def min_edge(points):
        return np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).min()

    @classmethod
    def pose_candidates(cls, detections):
        return {i: points for i, points in detections.items() if cls.min_edge(points) >= 20}

    def _decode(self, gray, minimum):
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return {}
        ids = ids.ravel().tolist()
        result = {}
        for marker_id, points in zip(ids, corners):
            points = points.reshape(4, 2)
            if ids.count(marker_id) == 1 and self.min_edge(points) >= minimum:
                result[marker_id] = points
        return result

    def detect(self, frame, *, legacy=False):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return self._decode(gray, 20 if legacy else 12)



class Camera(threading.Thread):
    def __init__(self, source, gain=None, vga=False, gain_only=None, controls=None):
        super().__init__(daemon=True)
        self.source = source
        self.gain = gain
        self.vga = vga
        self.controls = controls
        self.gain_only = gain_only
        self.settings = None
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.error = None

    def run(self):
        cap = None
        try:
            width,height = (640,480) if self.vga else (1280,720)
            cap = capture(self.source,width,height,backend='dshow' if self.gain is not None else 'msmf')
            if self.gain is not None:
                manual = cap.set(cv2.CAP_PROP_AUTO_EXPOSURE,.25)
                exposure_ok = cap.set(cv2.CAP_PROP_EXPOSURE,-7)
                gain_ok = cap.set(cv2.CAP_PROP_GAIN,self.gain)
                exposure = cap.get(cv2.CAP_PROP_EXPOSURE)
                gain = cap.get(cv2.CAP_PROP_GAIN)
                if not (manual and exposure_ok and gain_ok) or abs(exposure+7)>.1:
                    raise RuntimeError(f'Camera rejected short exposure or gain: exposure={exposure}, gain={gain}')
                self.settings = dict(backend='dshow',exposure_log2_seconds=exposure,
                                     nominal_exposure_s=2**exposure,gain=gain,requested_gain=self.gain,
                                     width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                     height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                                     marker_detection_only=self.vga)
                print(f'CAMERA {self.settings}',flush=True)
            elif self.controls is not None:
                if not cap.read()[0]:
                    raise RuntimeError("Camera returned no frame before image adjustment")
                actual, rejected = apply_controls(cap,self.controls)
                self.settings = dict(backend="msmf", image_controls=actual, rejected=rejected)
            elif self.gain_only is not None:
                # Apply gain after the capture stream has started.
                ok, _ = cap.read()
                if not ok:
                    raise RuntimeError('Camera returned no frame before gain adjustment')
                gain_applied = cap.set(cv2.CAP_PROP_GAIN, self.gain_only)
                self.settings = dict(backend='msmf', requested_gain=self.gain_only,gain_applied=gain_applied,
                                     width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                     height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                print(f'CAMERA {self.settings}', flush=True)
            event("camera_open", **(self.settings or {"backend":"msmf"}))
            index = 0
            while not self.stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError('Camera stopped returning frames')
                with self.lock:
                    self.latest = (index, time.monotonic(), frame)
                index += 1
        except Exception as exc:
            self.error = exc
        finally:
            if cap is not None:
                cap.release()


class Session:
    def __init__(self, directory, bodies, config, K, dist, start):
        self.path = directory
        self.path.mkdir(parents=True, exist_ok=False)
        self.started = start
        self.events = (directory/'events.jsonl').open('w', encoding='utf-8')
        self.pose_file = (directory/'poses.csv').open('w', newline='', encoding='utf-8')
        self.poses = csv.writer(self.pose_file)
        self.poses.writerow(['time_s','side','state','position_valid','rotation_valid',
                             'x_m','y_m','z_m','qx','qy','qz','qw','visual_age_s',
                             'joycon_x_m','joycon_y_m','joycon_z_m','joycon_position_valid','imu_role'])
        self.steamvr_file = None
        self.writer = None
        self.times = []
        self.imu_samples = {'left':0,'right':0}
        metadata = dict(config=config, K=K, dist=dist, start_monotonic=start,
                        initial={s:b.dump() for s,b in bodies.items()},
                        clocks='host monotonic; camera read completion, IMU nominal causal packet clock',
                        rotation_source='IMU prediction + marker pose correction; see per-side visual_orientation')
        (directory/'session.json').write_text(json.dumps(metadata, default=encode, indent=2), encoding='utf-8')

    def event(self, event):
        self.events.write(json.dumps(event, default=encode)+'\n')
        if event['type'] == 'imu':
            self.imu_samples[event['side']] += 1

    def frame(self, frame, timestamp, corners, camera_index, observe_enabled=True):
        if self.writer is None:
            self.writer = cv2.VideoWriter(str(self.path/'raw.avi'), cv2.VideoWriter_fourcc(*'MJPG'),30,
                                         (frame.shape[1],frame.shape[0]))
            if not self.writer.isOpened():
                raise RuntimeError('Could not create synchronized video')
        self.writer.write(frame)
        self.event(dict(type='frame', index=len(self.times), camera_index=camera_index,
                        time=timestamp, processed_at=time.monotonic(), corners=corners, observe_enabled=observe_enabled))
        self.times.append(timestamp)

    def output(self, now, bodies):
        for side, body in bodies.items():
            pose = body.output(now)
            xyz = ['']*3 if pose['position'] is None else pose['position'].tolist()
            quat = ['']*4 if pose['R'] is None else Rotation.from_matrix(pose['R']).as_quat().tolist()
            self.poses.writerow([now-self.started,side,pose['state'],int(pose['position_valid']),
                                int(pose['rotation_valid']),*xyz,*quat,pose['visual_age_s'],
                                *(pose['joycon_position'].tolist() if pose.get('joycon_position') is not None else ['']*3),
                                int(pose.get('joycon_position_valid',False)),pose.get('imu_role','legacy')])

    def steamvr_output(self, now, packet, sent):
        import struct
        if self.steamvr_file is None:
            self.steamvr_file = (self.path/'steamvr.csv').open('w', newline='', encoding='utf-8')
            self.steamvr_rows = csv.writer(self.steamvr_file)
            self.steamvr_rows.writerow(['time_s','device','udp_sent','valid','x_m','y_m','z_m','qx','qy','qz','qw'])
        for name, sample in zip(('head','left','right'), struct.iter_unpack('<I7f', packet[4:100])):
            self.steamvr_rows.writerow([now-self.started, name, int(sent), *sample])

    def close(self):
        if self.writer is not None:
            self.writer.release()
        self.events.close()
        self.pose_file.close()
        if self.steamvr_file is not None:
            self.steamvr_file.close()
        (self.path/'frames.json').write_text(json.dumps([t-self.started for t in self.times]),encoding='utf-8')
        report = dict(frames=len(self.times),imu_samples=self.imu_samples,
                      observed_fps=(len(self.times)-1)/(self.times[-1]-self.times[0]) if len(self.times)>1 else None)
        (self.path/'recording.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


class Engine(threading.Thread):
    def __init__(self, args):
        super().__init__(daemon=True, name='imu-fusion-120Hz')
        self.args = args
        self.bias_calibrated = bool(args.demo)
        self.config = json.loads(args.config.read_text(encoding='utf-8'))
        self.selected_joycons = getattr(args, "selected_joycons", None)
        calibration = {}
        if self.selected_joycons is not None and not args.demo:
            for side in ("left", "right"):
                key = self.selected_joycons.get(side)
                calibration[side] = read_settings(joycon_profile(ROOT,side,key)) if key else {}
        elif args.calibration.exists() and not args.demo:
            calibration = read_settings(args.calibration)
        if calibration:
            self.bias_calibrated = all(calibration[s].get('bias_calibrated',False) for s in ('left','right'))
            # An IMU calibration file only supplies IMU values; mounting geometry is explicit.
            for side in ('left','right'):
                for field in ('gyro_to_body','gyro_bias_raw'):
                    value = calibration[side].get(field)
                    if value is not None:
                        self.config['sides'][side][field]=value
        if args.demo:
            for cfg in self.config['sides'].values():
                cfg.update(gyro_to_body=np.eye(3).tolist(),gyro_bias_raw=[0,0,0])
        if args.position_only:
            for cfg in self.config['sides'].values():cfg['visual_orientation']=False
        self.joycon_tracking = self.config.get('joycon_tracking',False) and not args.position_only
        fusion = MarkerJoyConFusion if self.joycon_tracking else BodyFusion
        self.bodies = {side:fusion(cfg) for side,cfg in self.config['sides'].items()}
        self.clocks = {side:PacketClock() for side in self.bodies}
        self.detector = Detector()
        self.commands = queue.Queue()
        self.stop = threading.Event()
        self.latest = queue.Queue(maxsize=1)
        self.error = None
        self.reference_gate = StillReference()
        self.reference_pending = not args.demo
        self.message = 'B: stationary bias | SPACE: record video + raw IMU'
        self.calibration_mode = None
        self.calibration_samples = None
        self.turns = {}
        self.countdown = None
        self.session = None
        self.last_saved = None

    def save_calibration(self):
        data = {s:dict(gyro_to_body=None if b.G is None else b.G.tolist(),gyro_bias_raw=b.bias.tolist(),bias_calibrated=self.bias_calibrated)
                for s,b in self.bodies.items()}
        if self.selected_joycons is not None:
            for side,key in self.selected_joycons.items():
                if key:
                    atomic_write(joycon_profile(ROOT,side,key),
                                 lambda f:f.write(json.dumps(data[side],indent=2).encode()))
            return
        self.args.calibration.parent.mkdir(parents=True,exist_ok=True)
        self.args.calibration.write_text(json.dumps(data,indent=2),encoding='utf-8')

    def command(self, key, now):
        if self.session or self.countdown is not None or self.calibration_mode:
            return
        if key in ('b','x','y'):
            if key=='b':
                self.turns.clear()
                self.bias_calibrated = False
            self.reference_pending = True
            self.reference_gate.reset()
            self.calibration_mode = key
            self.calibration_deadline = now + (3 if key == 'b' else 4)
            self.calibration_samples = {s:[] for s in self.bodies}
            self.message = 'HOLD BOTH STILL' if key=='b' else f'TURN BOTH +90 DEG AROUND {key.upper()}, THEN HOLD'
        elif key == 'c':
            if self.joycon_tracking:
                for body in self.bodies.values():
                    body.R=None;body.position=None;body.visual_time=None
                    body.last_optical=None;body.last_optical_time=None
                    body.history.clear();body.velocity[:]=0
                    if body.G is None:body.axes=AutoAxes()
                self.message='Pose cleared; show clear markers'
                return
            self.reference_pending = True
            self.reference_gate.reset()
            self.message = 'Hold 11 + 21 towards camera, still 1s'
        elif key == ' ':
            if getattr(self.args, 'headset_recording', False):
                self.countdown = now + 3
                self.message = 'Headset recording starts after 3s'
            elif not self.bias_calibrated:
                self.message = 'Press B and hold both still for 3s first'
            elif not all(b.output(now)['imu_live'] for b in self.bodies.values()):
                self.message = 'Recording needs both IMUs LIVE'
            else:
                self.countdown = now + 3
                self.message = 'Recording starts after 3s'

    def finish_calibration(self):
        mode, sample_sets = self.calibration_mode, self.calibration_samples
        self.calibration_mode = None
        try:
            values = {}
            for side, rows in sample_sets.items():
                if len(rows)<100:
                    raise ValueError(f'{side}: insufficient fresh IMU samples')
                t=np.array([r[0] for r in rows]);g=np.array([r[1] for r in rows]);a=np.array([r[2] for r in rows])
                if np.max(np.diff(t))>.065:
                    raise ValueError(f'{side}: IMU gap during calibration')
                if mode=='b':
                    if np.max(np.std(g,axis=0))*.070>2.5 or np.max(np.std(a,axis=0))>200:
                        raise ValueError(f'{side}: not stationary; retry B')
                    values[side]=np.median(g,axis=0)
                else:
                    values[side]=np.sum((g[1:]-self.bodies[side].bias)*np.diff(t)[:,None],axis=0)*GYRO_SCALE
            if mode=='b':
                for side,bias in values.items():
                    self.bodies[side].bias=bias
                    self.bodies[side].config['gyro_bias_raw']=bias.tolist()
                    self.bodies[side].discontinuity()
                    if isinstance(self.bodies[side],MarkerJoyConFusion):
                        self.bodies[side].axes=AutoAxes()
                self.bias_calibrated = True
                self.message='B READY. SPACE: record video + raw IMU (X/Y optional)'
            else:
                self.turns[mode]=values
                if 'x' in self.turns and 'y' in self.turns:
                    rotations={s:calibrate_axes(self.turns['x'][s],self.turns['y'][s]) for s in self.bodies}
                    for side,rotation in rotations.items():
                        self.bodies[side].G=rotation
                        self.bodies[side].config['gyro_to_body']=rotation.tolist()
                        self.bodies[side].discontinuity()
                    self.message='Axes saved. Hold 11 + 21 towards camera, still 1s'
                else:
                    self.message='X captured. Return FRONT; press Y, turn RIGHT edge AWAY +90deg, hold'
            self.save_calibration()
        except ValueError as exc:
            self.message='CALIBRATION FAILED: '+str(exc)
        print(self.message,flush=True)

    def run(self):
        publisher = None
        cam=imu=None
        try:
            if self.args.demo:
                K=np.array([[1400.,0,640],[0,1400.,360],[0,0,1]])
                cal=Calibration(K,np.zeros(5),(1280,720))
            else:
                from tracker.imu import Recorder
                cal=Calibration.load(calibration_path(ROOT,self.args.source))
                cam=Camera(self.args.source,self.args.short_exposure_gain,self.args.vga,self.args.gain,getattr(self.args,'image_controls',None));cam.start()
                imu=Recorder(self.selected_joycons)
            if self.args.steamvr:
                from tracker.steamvr import SteamVRPublisher
                publisher = SteamVRPublisher(align=not self.args.demo)
            layout = self.args.headset_layout
            headset = HeadsetTracker(layout) if layout is not None and not (self.args.demo or self.args.vga) else None
            headset_pose = None
            began=time.monotonic()
            last_diagnostic = -float("inf")
            last_index=-1;last_frame=None;corners={};last_draw=0;last_demo_frame=0
            if self.args.demo:
                demo_reference=began
                next_demo_sample=began+.005
                for body in self.bodies.values():
                    body.imu(began,began,[0,.25/GYRO_SCALE,0],[0,0,0]);body.reference()
                self.countdown=began+.2
            while not self.stop.is_set():
                loop=time.monotonic();now=loop
                while not self.commands.empty():
                    key = self.commands.get_nowait()
                    if key == 'v' and publisher and publisher.room:
                        publisher.room.reset()
                    else:
                        self.command(key,now)
                if self.countdown is not None and now>=self.countdown and last_frame is not None:
                    directory=self.args.output_dir/f'cube-imu-{datetime.now():%Y%m%d-%H%M%S-%f}'
                    self.session=Session(directory,self.bodies,dict(self.config,capture_settings=cam.settings if cam else None),K,dist,now)
                    self.countdown=None
                    self.message='RECORDING'
                    print(f'RECORDING {directory}',flush=True)
                if self.args.demo:
                    while next_demo_sample<=now:
                        for side,body in self.bodies.items():
                            g=np.array([0.,.25/GYRO_SCALE,0.]);a=np.zeros(3)
                            body.imu(next_demo_sample,now,g,a)
                            if self.session:
                                self.session.event(dict(type='imu',side=side,time=next_demo_sample,received=now,gyro=g,accel=a))
                        next_demo_sample+=.005
                else:
                    if cam.error:
                        raise cam.error
                    with imu.lock:
                        batches={s:list(q) for s,q in imu.samples.items()}
                        for q in imu.samples.values():
                            q.clear()
                    for side,rows in batches.items():
                        samples,reset=self.clocks[side].push(rows)
                        if reset and self.bodies[side].R is not None:
                            self.bodies[side].discontinuity()
                            if self.session:self.session.event(dict(type='reset',side=side))
                        if self.session and rows:
                            self.session.event(dict(type='raw_hid_samples',side=side,rows=rows))
                        for stamp,received,g,a in samples:
                            self.bodies[side].imu(stamp,received,g,a)
                            if self.calibration_mode:
                                self.calibration_samples[side].append((stamp,g,a))
                            if self.session:
                                self.session.event(dict(type='imu',side=side,time=stamp,received=received,gyro=g,accel=a))
                if self.calibration_mode and now>=self.calibration_deadline:
                    self.finish_calibration()
                current=None
                if self.args.demo and now-last_demo_frame>=1/30:
                    from tracker.marker_synthetic import render_markers
                    R=Rotation.from_euler('x',180,degrees=True)*Rotation.from_euler('y',.25*(now-demo_reference))
                    markers=[]
                    for side,x in (('left',-.065),('right',.065)):
                        cfg=self.config['sides'][side];p=np.array([x,.015*np.sin(now-began),.45])
                        spec=cfg['markers'][0]
                        markers.append((spec['id'],R.as_rotvec(),p+R.apply(spec['offset_m'])))
                    current=(last_index+1,now,render_markers(cal.K,cal.image_size,markers))
                    last_demo_frame=now
                elif cam:
                    with cam.lock:current=cam.latest
                if current is not None and current[0]!=last_index:
                    last_index,frame_time,last_frame=current
                    if self.args.vga:
                        if last_frame.shape[:2] != (480,640):
                            raise RuntimeError(f'Expected 640x480 capture, got {last_frame.shape[:2]}')
                        K,dist=cal.K,cal.dist  # Recorded for provenance only; no VGA pose solve.
                    else:
                        K,dist=cal.for_frame((last_frame.shape[1],last_frame.shape[0]))
                    corners=self.detector.detect(last_frame)
                    observation_time = frame_time-self.config['camera_delay_s']
                    if headset is not None:
                        headset_pose = headset.observe(Detector.pose_candidates(corners), frame_time, K, dist)
                    if publisher and publisher.room:
                        publisher.room.observe(headset_pose, frame_time)
                    if self.joycon_tracking:
                        self.reference_pending = False
                    elif any(b.R is None for b in self.bodies.values()):
                        self.reference_pending = True
                    axes_ready = all(b.G is not None for b in self.bodies.values())
                    if self.reference_pending and not self.calibration_mode and not axes_ready:
                        self.message = ('B READY. SPACE: record video + raw IMU' if self.bias_calibrated
                                        else 'Press B; hold both still for 3s')
                    if self.reference_pending and not self.calibration_mode and axes_ready:
                        references = self.reference_gate.update(self.bodies,Detector.pose_candidates(corners),observation_time,K,dist)
                        self.message = f'{self.reference_gate.reason} | {self.reference_gate.progress:.1f}/1.0s'
                        if references is not None:
                            for side,(R,p,error) in references.items():
                                self.bodies[side].image_reference(R,p,error,observation_time)
                            self.reference_pending = False
                            self.reference_gate.reset()
                            self.message = 'AUTO REFERENCE SET | SPACE: record'
                            if self.session:
                                self.session.event(dict(type='reference',states={s:b.dump() for s,b in self.bodies.items()}))
                    observe_enabled = not self.args.vga and not self.reference_pending and not self.calibration_mode
                    if observe_enabled:
                        for body in self.bodies.values():
                            body.observe(Detector.pose_candidates(corners),observation_time,K,dist)
                    if self.session:self.session.frame(last_frame,frame_time,corners,last_index,observe_enabled)
                if self.session:
                    now=time.monotonic()
                    self.session.output(now,self.bodies)
                    if now-self.session.started>=self.args.seconds:
                        self.last_saved=self.session.path
                        self.session.close();self.session=None
                        self.message=f'SAVED {self.last_saved.name} | SPACE: record again'
                        print(self.message,flush=True)
                        if self.args.demo:break
                if last_frame is not None and now-last_draw>=1/60:
                    now=time.monotonic()
                    status=self.message
                    if self.calibration_mode:status+=f' {max(0,self.calibration_deadline-now):.1f}s'
                    if self.countdown is not None:status=f'RECORD IN {max(0,self.countdown-now):.1f}s'
                    if self.session:status=f'RECORDING {now-self.session.started:.1f}/{self.args.seconds:g}s'
                    item=dict(frame=last_frame,corners=corners,K=K,dist=dist,message=status,
                              poses={s:b.output(now) for s,b in self.bodies.items()},config=self.config,
                              calib_assumed=cal.assumed_size, detection_only=self.args.vga,
                              headset_enabled=headset is not None,
                              headset_recording=self.args.headset_recording,
                              headset_pose=headset_pose if now-frame_time < .25 else None,
                              axes_ready=all(b.G is not None for b in self.bodies.values()))
                    if publisher:
                        if publisher.room:
                            item["alignment"] = publisher.room.status
                        item["controls"] = imu.current_controls(now) if imu else {}
                        packet, sent = publisher.publish(item)
                        if self.session:
                            self.session.steamvr_output(now, packet, sent)
                    if now-last_diagnostic >= 5:
                        event("tracking", size=list(last_frame.shape[:2][::-1]), marker_ids=sorted(int(i) for i in corners),
                              headset_visible=item["headset_pose"] is not None, alignment=item.get("alignment"),
                              udp_sent=bool(sent) if publisher else None, recording=self.session is not None,
                              hands={s:dict(state=p["state"], imu_live=bool(p["imu_live"]),
                                            rotation_valid=bool(p["rotation_valid"]), position_valid=bool(p["position_valid"]),
                                            imu_image_gap_deg=p["visual_rotation_deg"],
                                            imu_resync_count=p.get("resync_count",0))
                                     for s,p in item["poses"].items()})
                        last_diagnostic=now
                    try:self.latest.get_nowait()
                    except queue.Empty:pass
                    self.latest.put_nowait(item);last_draw=now
                self.stop.wait(max(0,1/120-(time.monotonic()-loop)))
        except Exception as exc:
            self.error=exc
        finally:
            if self.session:self.session.close()
            if publisher:publisher.socket.close()
            if imu:imu.finish(None,[])
            if cam:cam.stop.set();cam.join(3)


def draw(item):
    image=item['frame'].copy();h,w=image.shape[:2]
    for marker_id,points in item['corners'].items():
        cv2.polylines(image,[np.rint(points).astype(np.int32)],True,(255,255,0),1)
        cv2.putText(image,str(marker_id),tuple(np.rint(points[0]).astype(int)),0,.6,(255,255,0),2)
    for side,pose in item['poses'].items():
        if pose['R'] is None or pose['position'] is None:continue
        R,p=pose['R'],pose['position']
        color=((255,220,60) if pose.get('imu_role')=='AXES_LEARNING' else (60,230,60)) if pose['position_valid'] and pose['visual_age_s']<.1 else (0,180,255) if pose['position_valid'] else (60,60,255)
        rv=Rotation.from_matrix(R).as_rotvec()
        origin=cv2.projectPoints(np.zeros((1,3)),rv,p,item['K'],item['dist'])[0].reshape(2)
        if pose.get('joycon_position') is not None and pose['joycon_position'][2]>.01:
            jp=pose['joycon_position']
            centre=cv2.projectPoints(np.zeros((1,3)),rv,jp,item['K'],item['dist'])[0].reshape(2)
            cv2.line(image,tuple(np.rint(origin).astype(int)),tuple(np.rint(centre).astype(int)),color,2)
            cv2.circle(image,tuple(np.rint(centre).astype(int)),7,color,2)
            cv2.drawFrameAxes(image,item['K'],item['dist'],rv,jp,.025,2)
            cv2.putText(image,side+' Joy-Con',tuple(np.rint(centre).astype(int)+[8,-8]),0,.55,color,2)
        if p[2]>.01:
            cv2.drawFrameAxes(image,item['K'],item['dist'],rv,p,.03,2)
            for spec in item['config']['sides'][side]['markers']:
                normal=R@np.array(spec['rotation'])[:,2]
                centre=p+R@np.array(spec['offset_m'])
                if np.dot(normal,centre)>=0:continue
                points=square_points(item['config']['sides'][side]['marker_side_m'])@np.array(spec['rotation']).T+spec['offset_m']
                if np.any((points@R.T+p)[:,2]<=.01):continue
                projected=cv2.projectPoints(points,rv,p,item['K'],item['dist'])[0]
                cv2.polylines(image,[np.rint(projected).astype(np.int32)],True,color,2)
            cv2.putText(image,f'{side} {pose["state"]}',tuple(np.rint(origin).astype(int)),0,.5,color,1)
    head = item.get('headset_pose')
    if head is not None:
        rv = Rotation.from_matrix(head['R']).as_rotvec()
        position = head['position']
        cv2.drawFrameAxes(image, item['K'], item['dist'], rv, position, .05, 3)
        uv = cv2.projectPoints(np.zeros((1, 3)), rv, position, item['K'], item['dist'])[0].reshape(2)
        cv2.putText(image, 'Headset', tuple(np.rint(uv).astype(int)+[8,-8]), 0, .65, (255,255,255), 2)
    panel=np.zeros((max(720,h),w+520,3),np.uint8);panel[:h,:w]=image
    if 'alignment' in item and not item.get('details'):
        from tracker.live_panel import panel as live_panel
        panel[:720, w:] = live_panel(item)
        return panel
    visual_rotation=any(s.get('visual_orientation',True) for s in item['config']['sides'].values())
    lines=['Marker pose + IMU (see mode below)' if visual_rotation else 'IMU orientation / marker position ONLY','Joy-Con centre: CAD mount offset (nominal)',
           'B: still 3s, then SPACE to record', 'Optional X: TOP towards camera +90deg',
           'Return FRONT; Y: RIGHT edge away +90deg', 'Show markers; rotate slowly for auto axes' if item['config'].get('joycon_tracking') else 'Hold 11 + 21 still 1s; C: rearm',
           'SPACE: countdown 3s, record | Q: quit','']
    if item.get('alignment'):
        lines.insert(0, item['alignment'])
    for side,pose in item['poses'].items():
        lines += [f'{side}: {pose["state"]}',f'IMU: {"LIVE" if pose["imu_live"] else "NO DATA"}']
        if pose.get('joycon_position') is not None:
            lines += ['Joy-Con mm: '+np.array2string(pose['joycon_position']*1000,precision=1),
                      'IMU mode: '+pose.get('imu_role','legacy')]
        elif pose['position'] is not None:lines += ['Cube mm: '+np.array2string(pose['position']*1000,precision=1)]
        if pose['R'] is not None:
            q=Rotation.from_matrix(pose['R']).as_quat();lines+=['q xyzw: '+' '.join(f'{v:+.3f}' for v in q)]
        if 'resync_count' in pose:
            gap = pose['visual_rotation_deg']
            angle = '--' if gap is None else f'{gap:.1f}deg'
            attempt = ' (checking)' if pose['resync_pending'] else ''
            lines += [f"IMU/image gap {angle} | resync {pose['resync_count']}{attempt}"]
        if pose['error_px'] is not None:lines += [f'Reprojection {pose["error_px"]:.2f}px | age {pose["visual_age_s"]:.2f}s']
        lines += ['']
    lines += ['640x480: marker detection + raw IMU' if item.get('detection_only') else
              'CALIB SIZE ASSUMED 1280x720' if item.get('calib_assumed') else 'Calibration loaded']
    if not item.get('axes_ready',all(s.get('gyro_to_body') is not None for s in item['config']['sides'].values())):
        lines += (['VISION POSITION; IMU AXES LEARNING', 'Rotate slowly in two directions; no X/Y'] if item['config'].get('joycon_tracking') else ['RAW RECORDING AVAILABLE AFTER B', 'POSE UNCALIBRATED (X/Y not completed)'])
    if item.get('headset_enabled'):
        if head is None:
            lines += ['HEADSET: waiting for clear ID 1, 2 or 3']
        else:
            ids = '+'.join(map(str, head['ids']))
            lines += [f'HEADSET: ID {ids} | {head["error_px"]:.2f}px',
                      'XYZ mm: '+np.array2string(head['position']*1000,precision=1)]
    lines += textwrap.wrap(item['message'],width=52)
    if item.get('headset_recording'):
        lines += ['HEADSET TEST: SPACE records without IMU']
    for i,line in enumerate(lines):cv2.putText(panel,line,(w+10,25+i*27),0,.48,(230,230,230),1,cv2.LINE_AA)
    return panel


def replay(directory, redetect=False):
    meta=json.loads((directory/'session.json').read_text())
    bodies={s:restore_fusion(d) for s,d in meta['initial'].items()}
    K,dist=np.array(meta['K']),np.array(meta['dist']);detector=Detector()
    times=json.loads((directory/'frames.json').read_text())
    fps=(len(times)-1)/(times[-1]-times[0]) if len(times)>1 else 30
    cap=cv2.VideoCapture(str(directory/'raw.avi'));writer=None;count=0
    states={s:{} for s in bodies}
    try:
        with (directory/'events.jsonl').open() as events:
            for line in events:
                e=json.loads(line)
                if e['type']=='imu':bodies[e['side']].imu(e['time'],e['received'],e['gyro'],e['accel'])
                elif e['type']=='reset':bodies[e['side']].discontinuity()
                elif e['type']=='reference':
                    bodies={s:restore_fusion(d) for s,d in e['states'].items()}
                elif e['type']=='frame':
                    ok,frame=cap.read()
                    if not ok:raise RuntimeError('Replay video/event frame mismatch')
                    corners=detector.detect(frame) if redetect else {int(k):np.array(v) for k,v in e['corners'].items()}
                    if e.get('observe_enabled',True):
                        for body in bodies.values():body.observe(Detector.pose_candidates(corners),e['time']-meta['config']['camera_delay_s'],K,dist)
                    poses={s:b.output(e.get('processed_at',e['time'])) for s,b in bodies.items()}
                    for s,pose in poses.items():states[s][pose['state']]=states[s].get(pose['state'],0)+1
                    panel=draw(dict(frame=frame,corners=corners,K=K,dist=dist,poses=poses,config=meta['config'],
                                    message='REPLAY: '+('redetected JPEG frames' if redetect else 'recorded corners + IMU')))
                    if writer is None:
                        output=directory/('replay-redetected.mp4' if redetect else 'replay.mp4')
                        writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(panel.shape[1],panel.shape[0]))
                        if not writer.isOpened():raise RuntimeError('Replay output unavailable')
                    writer.write(panel);count+=1
    finally:
        cap.release()
        if writer:writer.release()
    if count!=len(times):raise RuntimeError('Replay timestamp count mismatch')
    result=dict(frames=count,states=states,redetect=redetect,
                rotation_source='IMU + marker pose' if any(s.get('visual_orientation',True) for s in meta['config']['sides'].values()) else 'IMU only')
    (directory/('replay-redetected.json' if redetect else 'replay.json')).write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--marker-layout',action='store_true',help='Edit or learn marker mounting transforms')
    p.add_argument('--joycon-setup', action='store_true')
    p.add_argument('--camera-setup', action='store_true')
    p.add_argument('--source')
    p.add_argument('--steamvr',action='store_true',help='Publish poses to the local SteamVR driver')
    p.add_argument('--headset-layout',type=Path,default=ROOT/'configs/headset_marker_layout.json')
    p.add_argument('--no-headset',action='store_true',help='Disable headset pose display')
    p.add_argument('--headset-recording',action='store_true',help='Allow video recording without live Joy-Con IMUs')
    p.add_argument('--gain', type=float, help='Adjust gain while keeping the standard capture mode')
    p.add_argument('--vga',action='store_true',help='640x480 marker detection and recording, without pose estimation')
    p.add_argument('--short-exposure-gain',type=float,help='Use DirectShow exposure -7 (~1/128 s) and this camera gain')
    p.add_argument('--config',type=Path,default=ROOT/'configs/cube_imu.json')
    p.add_argument('--calibration',type=Path,default=ROOT/'settings/cube_imu_calibration.json')
    p.add_argument('--seconds',type=float,default=15)
    p.add_argument('--output-dir',type=Path,default=ROOT/'recordings')
    p.add_argument('--demo',action='store_true')
    p.add_argument('--headless',action='store_true')
    p.add_argument('--replay',type=Path)
    p.add_argument('--redetect',action='store_true')
    p.add_argument('--position-only',action='store_true',help='Disable visual orientation correction (comparison)')
    args=p.parse_args(['--steamvr'] if FROZEN and len(sys.argv)==1 else None)
    event("mode", steamvr=args.steamvr, camera_setup=args.camera_setup, marker_layout=args.marker_layout,
          joycon_setup=args.joycon_setup, demo=args.demo, opencv=cv2.__version__)
    if args.camera_setup:
        from tracker.camera_setup import setup
        return setup(ROOT)
    if args.marker_layout:
        from tracker.layout_editor import edit
        return edit(ROOT)
    if args.joycon_setup:
        from tracker.devices import joycon_setup
        return joycon_setup(ROOT)
    if not (args.demo or args.replay):
        camera_file = ROOT/"settings/camera.json"
        joycon_file = ROOT/"settings/joycons.json"
        if FROZEN and not read_settings(camera_file).get("id"):
            from tracker.camera_setup import setup
            setup(ROOT)
            if not read_settings(camera_file).get("id"):
                return
        if FROZEN and not joycon_file.exists():
            from tracker.devices import joycon_setup
            joycon_setup(ROOT)
            if not joycon_file.exists():
                return
        args.selected_joycons = read_settings(joycon_file) if joycon_file.exists() else None
        if args.source is None:
            args.source = str(selected_camera(ROOT))
        args.image_controls = None
        if str(args.source).isdigit() and args.short_exposure_gain is None:
            device = next((d for d in camera_devices() if d.index == int(args.source)),None)
            if device and profile_path(ROOT,device).exists():
                args.image_controls = load_controls(ROOT,device)
                if args.gain is not None:
                    args.image_controls["gain"] = args.gain
            elif args.gain is None and (FROZEN and len(sys.argv)==1 or args.steamvr):
                args.gain = 255
        if args.short_exposure_gain is not None and read_settings(camera_file).get("id"):
            p.error("The selected camera profile uses MSMF. DirectShow requires separate calibration.")
    if args.headset_recording and (args.no_headset or args.vga or args.demo or args.replay):
        p.error('--headset-recording requires live headset tracking')
    if args.steamvr and (args.no_headset or args.vga):
        p.error('--steamvr needs the headset front marker for room alignment')
    if args.no_headset:
        args.headset_layout=None
    if not np.isfinite(args.seconds) or args.seconds<=0:p.error('seconds must be positive')
    if args.gain is not None and (not np.isfinite(args.gain) or args.gain < 0 or args.short_exposure_gain is not None):
        p.error('--gain must be nonnegative and cannot be combined with --short-exposure-gain')
    if args.vga and (args.demo or args.short_exposure_gain is None):p.error('--vga requires live --short-exposure-gain')
    if args.replay:return replay(args.replay,args.redetect)
    if args.headless and not args.demo:p.error('Headless live capture is disabled; use the preview for calibration')
    engine=Engine(args);engine.start();window=False;details=False
    try:
        while engine.is_alive():
            try:
                item=engine.latest.get(timeout=.05)
                if not args.headless:
                    if not window:
                        cv2.namedWindow('Cube IMU tracker',cv2.WINDOW_NORMAL)
                        cv2.resizeWindow('Cube IMU tracker',1440,650);window=True
                    item['details'] = details
                    cv2.imshow('Cube IMU tracker',draw(item))
            except queue.Empty:pass
            if window:
                key=cv2.waitKey(1)&255
                if key in (ord('q'),27) or cv2.getWindowProperty('Cube IMU tracker',cv2.WND_PROP_VISIBLE)<1:break
                if key == ord('d'):details = not details
                if key in map(ord,('b','x','y','c','v',' ')):engine.commands.put(chr(key))
    except KeyboardInterrupt:pass
    finally:
        engine.stop.set();engine.join(5)
        if window:cv2.destroyAllWindows()
    if engine.is_alive():raise RuntimeError('Camera shutdown pending; close this process before restarting')
    if engine.error:raise engine.error
    if engine.last_saved:print('SAVED:',engine.last_saved)


if __name__=='__main__':
    from tracker.diagnostics import run
    run(main)
