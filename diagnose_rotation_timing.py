"""Compare one global camera/IMU time shift; never modify recorded outputs."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from color_template_trial import prepare_imu, color_candidates
from optical_only import K, DIST
from tracker.exact_pose_match import fit_exact_pose
from tracker.shaded_render import load_shaded_mesh
from tracker.two_tone import camera_two_tone


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording-stem',type=Path,required=True)
    parser.add_argument('--result',type=Path,required=True)
    args=parser.parse_args()
    times=np.loadtxt(str(args.recording_stem)+'.frames.csv',delimiter=',',skiprows=1)[:,1]
    rotations,_,_,anchor=prepare_imu(times,args.recording_stem,'packet')
    interpolators=[Slerp(times,Rotation.from_matrix(r)) for r in rotations]
    with args.result.open(newline='') as stream:
        rows={(int(r['frame']),r['side']):r for r in csv.DictReader(stream)}
    meshes=[load_shaded_mesh('models/switch.glb',s) for s in ('left','right')]
    capture=cv2.VideoCapture(str(args.recording_stem)+'.avi')
    output=args.recording_stem.with_name(args.recording_stem.name+'-rotation-timing.csv')
    with output.open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['frame','time_s','side','split','offset_s','score','support','imu_delta_deg','x','y','z'])
        # Independent alternating points in the user-reported intervals.
        cases=[(i,1,'train' if i in (90,105,120) else 'check') for i in (90,98,105,112,120)]
        cases += [(i,0,'train' if i in (180,210,240,270) else 'check') for i in (180,195,210,225,240,255,270)]
        for index,side,split in cases:
            capture.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok,frame=capture.read()
            if not ok:raise RuntimeError('Video read failed')
            distance=cv2.distanceTransform(255-cv2.Canny(camera_two_tone(frame),50,150),cv2.DIST_L2,3)
            contours=color_candidates(frame,side,combine_fragments=True)
            row=rows[index,'LR'[side]]
            previous=np.array([float(row[k]) for k in ('rx','ry','rz','x','y','z')])
            for offset in (-.2,-.1,0.,.1,.2):
                shifted=interpolators[side](np.clip(times[index]+offset,times[0],times[-1]))
                origin=interpolators[side](np.clip(times[anchor]+offset,times[0],times[-1]))
                imu=(Rotation.from_matrix(rotations[side][anchor])*origin.inv()*shifted).as_matrix()
                fits=[fit_exact_pose(c,meshes[side],imu,K,DIST,frame,distance,
                                     previous=previous,match_mode='two_tone') for c in contours]
                fits=[f for f in fits if f is not None]
                fit=min(fits,key=lambda f:f[2]) if fits else None
                writer.writerow([index,times[index],'LR'[side],split,offset,
                    *([fit[2],fit[3],fit[4],*fit[0][3:]] if fit else ['']*6)])
            stream.flush()
            print(index,'LR'[side],flush=True)
    capture.release()
    print(output)


if __name__=='__main__':
    main()
