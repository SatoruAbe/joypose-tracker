import argparse
import cv2 as c,numpy as np,csv
from scipy.spatial.transform import Rotation as R
from scipy.spatial import ConvexHull
from tracker.camera import load_calibration
from tracker.model import load_mesh
from tracker.motion_gate import MotionGate
parser=argparse.ArgumentParser()
parser.add_argument('--recording-stem',default='recordings/joycon-test-20261207-002657')
parser.add_argument('--output-stem',default='recordings/fused-cad-gravity')
parser.add_argument('--left-model',default='left-approx.obj')
parser.add_argument('--right-model',default='right-approx.obj')
parser.add_argument('--scale',type=float,default=.001,help='model units to metres')
parser.add_argument('--anchor-frame',type=int,default=75)
args=parser.parse_args()
p=args.recording_stem
K,D=load_calibration('calibration.npz')
times=np.loadtxt(p+'.frames.csv',delimiter=',',skiprows=1)[:,1]
data=list(csv.DictReader(open(p+'.imu.csv')))
def rotations(side):
    rows=[r for r in data if r['side']==side]
    t=np.array([float(r['estimated_s']) for r in rows])
    raw=np.array([[float(r['g'+k+'_raw']) for k in 'xyz'] for r in rows])
    quiet=np.linalg.norm(raw,axis=1)<150
    bias=np.median(raw[quiet],axis=0) if quiet.sum()>50 else np.zeros(3)
    g=raw-bias
    sign=1 if side=='left' else -1
    g=np.column_stack((-sign*g[:,1],-g[:,0],-sign*g[:,2]))
    acc=np.array([[float(r['a'+k+'_raw']) for k in 'xyz'] for r in rows])
    acc=np.column_stack((-sign*acc[:,1],-acc[:,0],-sign*acc[:,2]))
    rot=np.eye(3)
    hist=[]
    for index,w in enumerate(g):
        dt=np.clip(t[index]-t[index-1],0,.05) if index else 0
        rot=rot@R.from_rotvec(np.deg2rad(w*.070*dt)).as_matrix()
        hist.append(rot.copy())
    anchor_time=times[min(args.anchor_frame,len(times)-1)]
    reference=np.median([hist[k]@acc[k] for k in range(len(t)) if abs(t[k]-anchor_time)<.2],axis=0)
    reference/=np.linalg.norm(reference)
    rot=np.eye(3)
    hist=[]
    for index,w in enumerate(g):
        dt=np.clip(t[index]-t[index-1],0,.05) if index else 0
        rot=rot@R.from_rotvec(np.deg2rad(w*.070*dt)).as_matrix()
        norm=np.linalg.norm(acc[index])
        if 3400<norm<4800 and np.linalg.norm(w)<600:
            measured=rot@acc[index]/norm
            error=np.cross(measured,reference)
            rot=R.from_rotvec(np.clip(dt*1.2,0,.02)*error).as_matrix()@rot
        hist.append(rot.copy())
    mats=np.array(hist)[np.searchsorted(t,times).clip(0,len(t)-1)]
    return R.from_euler('z',-.22 if sign==1 else .08).as_matrix()@mats[min(args.anchor_frame,len(mats)-1)].T@mats
sides=['left','right']
rots=list(map(rotations,sides))
def accelerations(side, orientations):
    rows=[r for r in data if r['side']==side]
    sample_times=np.array([float(r['estimated_s']) for r in rows])
    raw=np.array([[float(r['a'+axis+'_raw']) for axis in 'xyz'] for r in rows])
    sign=1 if side=='left' else -1
    body=np.column_stack((-sign*raw[:,1],-raw[:,0],-sign*raw[:,2]))
    selected=body[np.searchsorted(sample_times,times).clip(0,len(body)-1)]
    camera=np.einsum('nij,nj->ni',orientations,selected) * (9.80665/4096)
    gravity=np.median(camera[:30],axis=0)
    return camera-gravity
accels=[accelerations(side,rots[i]) for i,side in enumerate(sides)]
models=[]
for side,path in zip(sides,(args.left_model,args.right_model)):
    vertices,_=load_mesh(path,args.scale)
    size=np.ptp(vertices,axis=0)
    if not .07 < max(size) < .15 or min(size) <= .003:
        raise ValueError(f'{side} model dimensions {size} m need validation')
    vertices=vertices[ConvexHull(vertices).vertices]
    print(f'{side} model {path}: dimensions {size} m, hull vertices {len(vertices)}')
    models.append(vertices)
v=c.VideoCapture(p+'.avi')
out=c.VideoWriter(args.output_stem+'.mp4',c.VideoWriter_fourcc(*'mp4v'),v.get(5),(1280,720))
assert out.isOpened()
def axes(o,q):
    for e,col in zip(q,[(0,0,255),(0,255,0),(255,100,0)]):
        c.arrowedLine(panel,tuple(np.int32(o)),tuple(np.int32(e)),col,4,tipLength=.22)
fp=open(args.output_stem+'.csv','w',newline='')
log=csv.writer(fp)
log.writerow('frame time side rx ry rz x y z iou'.split())
prev=[None,None]
gates=[MotionGate(),MotionGate()]
depth=[.6,.6]
missed=[0,0]
counts=np.zeros(2)
for j,t in enumerate(times):
    ok,f=v.read()
    assert ok
    panel=c.LUT(f,np.uint8(255*5*np.arange(256.)/(255+4*np.arange(256.))))
    c.putText(panel,'EXPERIMENTAL: IMU/CAD rotation not calibrated',(12,28),0,.7,(255,255,255),2)
    b,g,r=c.split(c.blur(panel,(9,9)).astype(np.int16))
    for i,m in enumerate([(b-g>45)&(r-g>28)&(b-r>5),(g-b>17)&(r-b>27)&(r-g>7)]):
        M=rots[i][j]
        rv=R.from_matrix(M).as_rotvec()
        o=np.array([1140 if not i else 100,90])
        axes(o,o+M[:2].T*60)
        mask=c.morphologyEx(m.astype('uint8'),c.MORPH_CLOSE,np.ones((13,13),'uint8'))
        prediction=gates[i].predict(t,0.3*accels[i][j,:2],K[0,0]/depth[i])
        best=0
        xyz=['']*3
        for cnt in c.findContours(mask,c.RETR_EXTERNAL,c.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h=c.boundingRect(cnt)
            if min(w,h)<8 or max(w,h)>350 or c.contourArea(cnt)<170:continue
            center=np.array([x+w/2,y+h/2])
            if prediction is not None and np.linalg.norm(center-prediction[0])>prediction[1]:continue
            ray=c.undistortPoints(center.reshape(1,1,2),K,D).ravel()
            q=models[i]@M.T
            size=np.ptp(q[:,:2]-q[:,2:]*ray,axis=0)
            z=np.linalg.norm(size*K.diagonal()[:2])/np.hypot(w,h)
            if not .25<z<1.25:continue
            pos=np.r_[ray,1]*z
            def proj(a):return c.projectPoints(a,rv,pos,K,D)[0].reshape(-1,2).astype('int32')
            hull=c.convexHull(proj(models[i]))
            obs=c.convexHull(cnt)
            inter=c.intersectConvexConvex(hull,obs)[0]
            iou=inter/(c.contourArea(hull)+c.contourArea(obs)-inter)
            score=iou*np.sqrt(w*h)
            if prev[i] is not None:score/=1+np.linalg.norm(center-prev[i])/120
            if iou>(.36 if i else .48) and score>best:
                best=score
                xyz=pos
                found=center,hull,proj(np.vstack([np.zeros(3),np.eye(3)*.036])),iou
        if best:
            prev[i],hull,ax,quality=found
            gates[i].update(t,prev[i])
            depth[i]=xyz[2]
            missed[i]=0
            counts[i]+=1
            c.polylines(panel,[hull],True,(255,255,0),2)
            axes(ax[0],ax[1:])
        else:
            missed[i]+=1
            if missed[i]>12:prev[i]=None
        c.putText(panel,'LR'[i]+(' POS FIT / ROT UNCAL' if best else ' IMU ROT UNCAL'),tuple(o+[-65,85]),0,.48,(255,255,255),2)
        log.writerow([j,t,sides[i],*rv,*xyz,quality if best else ''])
    out.write(panel)
out.release()
fp.close()
print(counts)
