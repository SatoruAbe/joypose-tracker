"""Reprocess raw video/IMU with current marker fusion; original files stay intact."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from marker_imu_tracker import Detector, draw, encode
from tracker.marker_joycon import MarkerJoyConFusion


def run(directory):
    meta=json.loads((directory/'session.json').read_text())
    config=json.loads((Path(__file__).parent/'configs/cube_imu.json').read_text())
    bodies={}
    for side,cfg in config['sides'].items():
        cfg['gyro_bias_raw']=meta['initial'][side]['bias']
        cfg['gyro_to_body']=meta['initial'][side]['config'].get('gyro_to_body')
        bodies[side]=MarkerJoyConFusion(cfg)
    K=np.array(meta['K']);dist=np.array(meta['dist']);detector=Detector()
    times=json.loads((directory/'frames.json').read_text());fps=(len(times)-1)/(times[-1]-times[0])
    video=cv2.VideoCapture(str(directory/'raw.avi'));writer=None
    counts={s:Counter() for s in bodies};valid=Counter();first_fused={};frames=0;previews=[]
    with (directory/'joycon-poses.csv').open('w',newline='') as output:
        rows=csv.writer(output);rows.writerow(['time_s','side','state','valid','x_m','y_m','z_m','imu_role'])
        try:
            for line in (directory/'events.jsonl').read_text().splitlines():
                e=json.loads(line)
                if e['type']=='imu':bodies[e['side']].imu(e['time'],e['received'],e['gyro'],e['accel'])
                elif e['type']=='reset':bodies[e['side']].discontinuity()
                elif e['type']=='frame':
                    ok,frame=video.read()
                    if not ok:raise RuntimeError('Video ended before recorded events')
                    corners=detector.detect(frame)
                    for body in bodies.values():body.observe(Detector.pose_candidates(corners),e['time']-config['camera_delay_s'],K,dist)
                    now=e.get('processed_at',e['time']);poses={s:b.output(now) for s,b in bodies.items()}
                    for side,pose in poses.items():
                        counts[side][pose['state']]+=1
                        valid[side]+=int(pose['joycon_position_valid'])
                        if pose['imu_role']=='FUSED' and side not in first_fused:first_fused[side]=times[frames]
                        xyz=['']*3 if pose['joycon_position'] is None else pose['joycon_position'].tolist()
                        rows.writerow([times[frames],side,pose['state'],int(pose['joycon_position_valid']),*xyz,pose['imu_role']])
                    panel=draw(dict(frame=frame,corners=corners,K=K,dist=dist,poses=poses,config=config,
                                    axes_ready=all(b.G is not None for b in bodies.values()),
                                    message=f'REPROCESSED {times[frames]:.2f}s | CAD offset: nominal'))
                    if writer is None:
                        writer=cv2.VideoWriter(str(directory/'joycon-tracking.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(panel.shape[1],panel.shape[0]))
                        if not writer.isOpened():raise RuntimeError('Cannot write result video')
                    writer.write(panel)
                    if frames in np.linspace(0,len(times)-1,6).astype(int):previews.append(cv2.resize(panel,(900,360)))
                    frames+=1
        finally:
            video.release()
            if writer:writer.release()
    report=dict(frames=frames,states=counts,valid_position_frames=dict(valid),first_fused_s=first_fused,
                alignment={s:dict(matrix=b.G,report=b.alignment_report,pairs=len(b.axes.pairs)) for s,b in bodies.items()})
    (directory/'joycon-tracking.json').write_text(json.dumps(report,default=encode,indent=2))
    if len(previews)==6:cv2.imwrite(str(directory/'joycon-preview.jpg'),np.vstack(previews))
    print(json.dumps(report,default=encode,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path)
    run(parser.parse_args().directory)
