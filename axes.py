import cv2 as c
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from tracker.model import load_mesh
from pathlib import Path
import csv

def model(side):
    path=Path(side+'.obj')
    if path.exists(): return load_mesh(path,.001)[0]
    # provisional colored shell in mm, outer corners rounded
    p=[]
    for x,y,a,r in [(1,-35,180,15),(14,-48,270,2),(14,48,0,2),(1,35,90,15)]:
        for t in np.radians(np.linspace(a,a+90,7)):
            p.append(((x+r*np.cos(t)-1)*(1 if side=='left' else -1),y+r*np.sin(t)))
    n=len(p)
    with open(side+'-approx.obj','w') as f:
        for z in (-7,7):
            for x,y in p: print('v',x,y,z,file=f)
        for k in range(n):
            i,j=k+1,(k+1)%n+1
            print('f',i,j,j+n,i+n,file=f)
        for k in (0,n): print('f',*range(k+1,k+n+1),file=f)
    return load_mesh(side+'-approx.obj',.001)[0]

models=list(map(model,['left','right']))
from tracker.camera import load_calibration
K,dist=load_calibration('calibration.npz')
last=[None,None]
log=open('recordings/axes-view.csv','w',newline='')
csvout=csv.writer(log)
csvout.writerow('frame side x_m y_m z_m rx_rad ry_rad rz_rad mean_px view'.split())

def fit(f,i,mask,box,idx):
    old=last[i]
    last[i]=None
    if not box:return
    x,y,w,h=box
    contours=c.findContours(mask[y:y+h,x:x+w],c.RETR_EXTERNAL,c.CHAIN_APPROX_NONE)[0]
    contour=max(contours,key=c.contourArea).reshape(-1,2)+[x,y]
    rect=c.minAreaRect(contour.astype('float32'))
    W,H=rect[1]
    if min(W,H)<7:return
    top=max(W,H)<125 or max(W,H)/min(W,H)<1.42
    region=mask[y:y+h,x:x+w]
    holes=c.findContours(region,c.RETR_CCOMP,c.CHAIN_APPROX_SIMPLE)
    buttons=sum(parent>=0 and c.contourArea(cnt)>90 for cnt,(_,_,_,parent) in zip(holes[0],holes[1][0]))
    view='TOP?' if top else ('FRONT' if buttons else 'BACK')
    if top:
        c.rectangle(f,(x,y),(x+w,y+h),(0,180,255),2)
        c.putText(f,'LR'[i]+' TOP? 2D',(x,max(20,y-6)),0,.55,(0,180,255),2)
        csvout.writerow([idx,'LR'[i]]+['']*7+[view])
        return
    base=np.diag([-1.,1.,-1.]) if not buttons else np.eye(3)
    angle=np.radians(rect[2]+(90 if W>H else 0))
    angle=(angle+np.pi/2)%np.pi-np.pi/2
    z=K[0,0]*.1/max(W,H)
    u,v=rect[0]
    ray=c.undistortPoints(np.array([[[u,v]]],float),K,dist).ravel()
    seed=np.array([0.,0.,angle,ray[0]*z,ray[1]*z,z])
    if old is not None and abs(old[5]-z)<.18*z: seed[:2]=old[:2]
    obs=contour[::max(1,len(contour)//100)]
    tree=cKDTree(obs)
    def project(p):
        return c.projectPoints(models[i]@base,p[:3],p[3:],K,dist)[0].reshape(-1,2)
    def residual(p):
        q=project(p)
        hull=q[c.convexHull(q.astype('float32'),returnPoints=False).ravel()]
        ring=np.vstack([hull,hull[0]])
        s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(ring,axis=0),axis=1))]
        pts=np.array([np.interp(np.arange(96)*s[-1]/96,s,col) for col in ring.T]).T
        return np.r_[tree.query(pts)[0],cKDTree(pts).query(obs)[0],(p-seed)*[9,9,8,20,20,15]]
    p=least_squares(residual,seed,loss='soft_l1',f_scale=4,max_nfev=12,bounds=([-1.4,-1.4,-3,-5,-5,.05],[1.4,1.4,3,5,5,8])).x
    err=np.mean(residual(p)[:-6])
    if err>min(10,.075*max(W,H)):return
    last[i]=p
    rot=c.Rodrigues(c.Rodrigues(p[:3])[0]@base)[0].ravel()
    csvout.writerow([idx,'LR'[i],*p[3:],*rot,err,view])
    c.putText(f,view+'?',(x,y-6),0,.6,(255,255,255),2)
    c.polylines(f,[c.convexHull(project(p).astype('int32'))],True,(255,255,0),2)
    axes=c.projectPoints(np.vstack([np.zeros(3),np.eye(3)*.035]),rot,p[3:],K,dist)[0].reshape(-1,2).astype(int)
    for end,col in zip(axes[1:],[(0,0,255),(0,255,0),(255,80,0)]):
        c.arrowedLine(f,axes[0],end,col,4,tipLength=.22)
    c.putText(f,'LR'[i]+' ~XYZ(m) %.2f %.2f %.2f'%tuple(p[3:]),(12,65+i*30),0,.65,(255,255,255),2)
import cv2 as c
import numpy as np
v=c.VideoCapture('recordings/joycon-test-20261206-234618-bright.mp4')
assert (v.get(3),v.get(4))==(1280,720)
out=c.VideoWriter('recordings/axes-view.mp4',c.VideoWriter_fourcc(*'mp4v'),v.get(5),(1280,720))
assert out.isOpened()
prev=[None,None]
static=np.zeros((720,1280),np.uint16)
for k in range(0,int(v.get(7)),15):
    v.set(1,k)
    ok,sample=v.read()
    if ok:
        b,g,r=c.split(c.blur(sample,(9,9)).astype(np.int16))
        static+=((g-b>20)&(r-b>32)&(r-g>8))
v.set(1,0)
exclude=c.dilate((static>=12).astype('uint8'),np.ones((11,11),'uint8'))>0
rows=[]
while True:
    ok,f=v.read()
    if not ok: break
    b,g,r=c.split(c.blur(f,(9,9)).astype(np.int16))
    row=[]
    for i,m in enumerate(((b-g>47)&(r-g>32)&(b-r>7),(g-b>23)&(r-b>39)&(r-g>10))):
        if i: m[exclude]=False
        mask=c.morphologyEx(m.astype('uint8'),c.MORPH_CLOSE,np.ones((11,11),'uint8'))
        best=0
        box=None
        for x,y,w,h,a in c.connectedComponentsWithStats(mask)[2][1:]:
            if a<140 or max(w,h)>320 or min(w,h)<7: continue
            p=np.array([x+w/2,y+h/2])
            d=np.linalg.norm(p-prev[i]) if prev[i] is not None else 0
            score=a/(1+(d/90)**2)
            if score>best and score>110:
                best,box,center=score,(x,y,w,h),p
        prev[i]=center if box else None
        row.append(int(bool(box)))
        fit(f,i,mask,box,len(rows))
        if False:
            x,y,w,h=box
            c.rectangle(f,(x,y),(x+w,y+h),[(255,0,255),(0,255,255)][i],3)
    rows.append(row)
    c.putText(f,'APPROX   X red   Y green   Z blue   |   no axes = lost',(12,30),0,.75,(255,255,255),2)
    out.write(f)
out.release()
v.release()
print(np.sum(rows,0))

