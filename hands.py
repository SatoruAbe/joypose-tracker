import cv2 as c, mediapipe as mp, numpy as np
from tracker.color import HSVRange, mask_and_regions
v=mp.tasks.vision
opt=v.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path='hand_landmarker.task'),running_mode=v.RunningMode.VIDEO,num_hands=2,min_hand_detection_confidence=.3,min_hand_presence_confidence=.3,min_tracking_confidence=.3)
cap=c.VideoCapture('recordings/joycon-test-20261206-234618-bright.mp4')
out=c.VideoWriter('recordings/hands.mp4',c.VideoWriter_fourcc(*'mp4v'),cap.get(5),(1280,720))
assert out.isOpened()
rows=[]
with v.HandLandmarker.create_from_options(opt) as model:
 while True:
    ok,f=cap.read()
    if not ok: break
    result=model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=c.cvtColor(f,c.COLOR_BGR2RGB)),round(len(rows)*1000/cap.get(5)))
    panel=f.copy()
    roi=np.zeros(f.shape[:2],np.uint8)
    for hand in result.hand_landmarks:
        pts=np.int32([(p.x*1280,p.y*720) for p in hand])
        x,y,w,h=c.boundingRect(pts)
        d=int(max(w,h)*.6)
        for p in pts: c.circle(panel,p,3,(50,255,80),-1)
        for dst,col,t in [(roi,255,-1),(panel,(50,255,80),1)]:
            c.rectangle(dst,(x-d,y-d),(x+w+d,y+h+d),col,t)
    row=[len(result.hand_landmarks)]
    for lo,hi,col in [((125,130,35),165,(255,0,255)),((14,110,55),36,(0,255,255))]:
        mask,boxes=mask_and_regions(f,HSVRange(lo,(hi,255,255)))
        b=[(x,y,w,h) for x,y,w,h,a in c.connectedComponentsWithStats(mask & roi)[2][1:] if a>=250]
        row.extend([len(boxes),len(b)])
        if b:
            x,y,w,h=max(b,key=lambda a:a[2]*a[3])
            c.rectangle(panel,(x,y),(x+w,y+h),col,3)
    rows.append(row)
    out.write(panel)
cap.release()
out.release()
a=np.array(rows)
print(len(rows),np.bincount(a[:,0]),(a>0).sum(0),(a>1).sum(0))
np.savetxt('recordings/hands.csv',a,fmt='%d',delimiter=',',header='hands,purple_full,purple_roi,yellow_full,yellow_roi')
