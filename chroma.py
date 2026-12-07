import cv2 as c
import numpy as np
v=c.VideoCapture('recordings/joycon-test-20261206-234618-bright.mp4')
out=c.VideoWriter('recordings/chroma.mp4',c.VideoWriter_fourcc(*'mp4v'),v.get(5),(1280,720))
prev=[None,None]
rows=[]
while True:
    ok,f=v.read()
    if not ok: break
    b,g,r=c.split(c.blur(f,(9,9)).astype(np.int16))
    row=[]
    for i,m in enumerate(((b-g>53)&(r-g>32)&(b-r>7),(g-b>29)&(r-b>49)&(r-g>10))):
        mask=c.morphologyEx(m.astype('uint8'),c.MORPH_CLOSE,np.ones((11,11),'uint8'))
        best=0
        box=None
        for x,y,w,h,a in c.connectedComponentsWithStats(mask)[2][1:]:
            if a<480 or max(w,h)>320 or min(w,h)<15: continue
            p=np.array([x+w/2,y+h/2])
            d=np.linalg.norm(p-prev[i]) if prev[i] is not None else 0
            score=a/(1+(d/90)**2)
            if score>best and score>250:
                best,box,center=score,(x,y,w,h),p
        prev[i]=center if box else None
        row.append(int(bool(box)))
        if box:
            x,y,w,h=box
            c.rectangle(f,(x,y),(x+w,y+h),[(255,0,255),(0,255,255)][i],3)
    rows.append(row)
    out.write(f)
out.release()
v.release()
print(np.sum(rows,0))
