"""Cube marker pose + Joy-Con IMU fusion, live and synchronized recording.

Keys: B bias, X/Y axis calibration, C rearm automatic reference, SPACE record, Q quit.
No CAD matching. --position-only disables visual rotation corrections.
See docs/cube_marker_imu.md before mounting.
"""
import argparse
import copy
import csv
from datetime import datetime
import json
from pathlib import Path
import queue
import threading
import textwrap
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from tracker.camera import capture
from tracker.markers import Calibration, square_points
from tracker.marker_joycon import MarkerJoyConFusion, AutoAxes, restore_fusion
from tracker.marker_imu import BodyFusion, PacketClock, calibrate_axes, GYRO_SCALE, StillReference

ROOT = Path(__file__).resolve().parent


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

    def detect(self, frame):
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        result = {}
        if ids is not None:
            ids = ids.ravel().tolist()
            for marker_id, points in zip(ids, corners):
                points = points.reshape(4, 2)
                if ids.count(marker_id) == 1 and np.min(np.linalg.norm(np.roll(points,-1,axis=0)-points,axis=1)) >= 20:
                    result[marker_id] = points
        return result


class Camera(threading.Thread):
    def __init__(self, source):
        super().__init__(daemon=True)
        self.source = source
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.error = None

    def run(self):
        cap = None
        try:
            cap = capture(self.source)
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

    def close(self):
        if self.writer is not None:
            self.writer.release()
        self.events.close()
        self.pose_file.close()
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
        if args.calibration.exists() and not args.demo:
            calibration = json.loads(args.calibration.read_text(encoding='utf-8'))
            self.bias_calibrated = all(calibration[s].get('bias_calibrated',False) for s in ('left','right'))
            # An IMU calibration file only supplies IMU values; mounting geometry is explicit.
            for side in ('left','right'):
                for field in ('gyro_to_body','gyro_bias_raw'):
                    self.config['sides'][side][field]=calibration[side][field]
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
            if not self.bias_calibrated:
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
        cam=imu=None
        try:
            if self.args.demo:
                K=np.array([[1400.,0,640],[0,1400.,360],[0,0,1]])
                cal=Calibration(K,np.zeros(5),(1280,720))
            else:
                from tracker.imu import Recorder
                cal=Calibration.load(ROOT/'calibration.npz')
                cam=Camera(self.args.source);cam.start()
                imu=Recorder()
            began=time.monotonic()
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
                    self.command(self.commands.get_nowait(),now)
                if self.countdown is not None and now>=self.countdown and last_frame is not None:
                    directory=self.args.output_dir/f'cube-imu-{datetime.now():%Y%m%d-%H%M%S-%f}'
                    self.session=Session(directory,self.bodies,self.config,K,dist,now)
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
                    K,dist=cal.for_frame((last_frame.shape[1],last_frame.shape[0]))
                    corners=self.detector.detect(last_frame)
                    observation_time = frame_time-self.config['camera_delay_s']
                    if self.joycon_tracking:
                        self.reference_pending = False
                    elif any(b.R is None for b in self.bodies.values()):
                        self.reference_pending = True
                    axes_ready = all(b.G is not None for b in self.bodies.values())
                    if self.reference_pending and not self.calibration_mode and not axes_ready:
                        self.message = ('B READY. SPACE: record video + raw IMU' if self.bias_calibrated
                                        else 'Press B; hold both still for 3s')
                    if self.reference_pending and not self.calibration_mode and axes_ready:
                        references = self.reference_gate.update(self.bodies,corners,observation_time,K,dist)
                        self.message = f'{self.reference_gate.reason} | {self.reference_gate.progress:.1f}/1.0s'
                        if references is not None:
                            for side,(R,p,error) in references.items():
                                self.bodies[side].image_reference(R,p,error,observation_time)
                            self.reference_pending = False
                            self.reference_gate.reset()
                            self.message = 'AUTO REFERENCE SET | SPACE: record'
                            if self.session:
                                self.session.event(dict(type='reference',states={s:b.dump() for s,b in self.bodies.items()}))
                    observe_enabled = not self.reference_pending and not self.calibration_mode
                    if observe_enabled:
                        for body in self.bodies.values():
                            body.observe(corners,observation_time,K,dist)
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
                              calib_assumed=cal.assumed_size,
                              axes_ready=all(b.G is not None for b in self.bodies.values()))
                    try:self.latest.get_nowait()
                    except queue.Empty:pass
                    self.latest.put_nowait(item);last_draw=now
                self.stop.wait(max(0,1/120-(time.monotonic()-loop)))
        except Exception as exc:
            self.error=exc
        finally:
            if self.session:self.session.close()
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
    panel=np.zeros((max(720,h),w+520,3),np.uint8);panel[:h,:w]=image
    visual_rotation=any(s.get('visual_orientation',True) for s in item['config']['sides'].values())
    lines=['Marker pose + IMU (see mode below)' if visual_rotation else 'IMU orientation / marker position ONLY','Joy-Con centre: CAD mount offset (nominal)',
           'B: still 3s, then SPACE to record', 'Optional X: TOP towards camera +90deg',
           'Return FRONT; Y: RIGHT edge away +90deg', 'Show markers; rotate slowly for auto axes' if item['config'].get('joycon_tracking') else 'Hold 11 + 21 still 1s; C: rearm',
           'SPACE: countdown 3s, record | Q: quit','']
    for side,pose in item['poses'].items():
        lines += [f'{side}: {pose["state"]}',f'IMU: {"LIVE" if pose["imu_live"] else "NO DATA"}']
        if pose.get('joycon_position') is not None:
            lines += ['Joy-Con mm: '+np.array2string(pose['joycon_position']*1000,precision=1),
                      'IMU mode: '+pose.get('imu_role','legacy')]
        elif pose['position'] is not None:lines += ['Cube mm: '+np.array2string(pose['position']*1000,precision=1)]
        if pose['R'] is not None:
            q=Rotation.from_matrix(pose['R']).as_quat();lines+=['q xyzw: '+' '.join(f'{v:+.3f}' for v in q)]
        if pose['error_px'] is not None:lines += [f'Reprojection {pose["error_px"]:.2f}px | age {pose["visual_age_s"]:.2f}s']
        lines += ['']
    lines += ['CALIB SIZE ASSUMED 1280x720' if item.get('calib_assumed') else 'Calibration loaded']
    if not item.get('axes_ready',all(s.get('gyro_to_body') is not None for s in item['config']['sides'].values())):
        lines += (['VISION POSITION; IMU AXES LEARNING', 'Rotate slowly in two directions; no X/Y'] if item['config'].get('joycon_tracking') else ['RAW RECORDING AVAILABLE AFTER B', 'POSE UNCALIBRATED (X/Y not completed)'])
    lines += textwrap.wrap(item['message'],width=52)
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
                        for body in bodies.values():body.observe(corners,e['time']-meta['config']['camera_delay_s'],K,dist)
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
    p.add_argument('--source',default='0')
    p.add_argument('--config',type=Path,default=ROOT/'configs/cube_imu.json')
    p.add_argument('--calibration',type=Path,default=ROOT/'settings/cube_imu_calibration.json')
    p.add_argument('--seconds',type=float,default=15)
    p.add_argument('--output-dir',type=Path,default=ROOT/'recordings')
    p.add_argument('--demo',action='store_true')
    p.add_argument('--headless',action='store_true')
    p.add_argument('--replay',type=Path)
    p.add_argument('--redetect',action='store_true')
    p.add_argument('--position-only',action='store_true',help='Disable visual orientation correction (comparison)')
    args=p.parse_args()
    if not np.isfinite(args.seconds) or args.seconds<=0:p.error('seconds must be positive')
    if args.replay:return replay(args.replay,args.redetect)
    if args.headless and not args.demo:p.error('Headless live capture is disabled; use the preview for calibration')
    engine=Engine(args);engine.start();window=False
    try:
        while engine.is_alive():
            try:
                item=engine.latest.get(timeout=.05)
                if not args.headless:
                    if not window:
                        cv2.namedWindow('Cube IMU tracker',cv2.WINDOW_NORMAL)
                        cv2.resizeWindow('Cube IMU tracker',1440,650);window=True
                    cv2.imshow('Cube IMU tracker',draw(item))
            except queue.Empty:pass
            if window:
                key=cv2.waitKey(1)&255
                if key in (ord('q'),27) or cv2.getWindowProperty('Cube IMU tracker',cv2.WND_PROP_VISIBLE)<1:break
                if key in map(ord,('b','x','y','c',' ')):engine.commands.put(chr(key))
    except KeyboardInterrupt:pass
    finally:
        engine.stop.set();engine.join(5)
        if window:cv2.destroyAllWindows()
    if engine.is_alive():raise RuntimeError('Camera shutdown pending; close this process before restarting')
    if engine.error:raise engine.error
    if engine.last_saved:print('SAVED:',engine.last_saved)


if __name__=='__main__':
    main()
