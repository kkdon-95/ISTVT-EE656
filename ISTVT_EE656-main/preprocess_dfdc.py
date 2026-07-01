import argparse, glob, json, os
import cv2, numpy as np, torch
from facenet_pytorch import MTCNN

T, SZ, NOSE, STRIDE, MAXF = 6, 300, 2, 2, 120


def align(rgb, box, lms):
    x1,y1,x2,y2=box; side=1.25*max(x2-x1,y2-y1); cx,cy=lms[NOSE]
    l,t=int(cx-side/2),int(cy-side/2); r,b=int(cx+side/2),int(cy+side/2)
    H,W=rgb.shape[:2]; pl,pt,pr,pb=max(0,-l),max(0,-t),max(0,r-W),max(0,b-H)
    pad=cv2.copyMakeBorder(rgb,pt,pb,pl,pr,cv2.BORDER_CONSTANT,value=(0,0,0))
    return cv2.resize(pad[t+pt:b+pt,l+pl:r+pl],(SZ,SZ))

def faces(path, det):
    cap=cv2.VideoCapture(path); frames=[]; i=0
    while i<MAXF:
        ok,bgr=cap.read()
        if not ok: break
        if i%STRIDE==0: frames.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        i+=1
    cap.release()
    if not frames: return []
    out=[]
    try:
        boxes,_,lms=det.detect(frames,landmarks=True)
        for rgb,box,lm in zip(frames,boxes,lms):
            if box is not None: out.append(align(rgb,box[0],lm[0]))
    except Exception:
        for rgb in frames:
            box,_,lm=det.detect(rgb,landmarks=True)
            if box is not None: out.append(align(rgb,box[0],lm[0]))
    return out

def save(fl,out,cls,name):
    d=os.path.join(out,"test",cls,name)
    if os.path.isdir(d) and glob.glob(d+"/*.npy"): return False
    os.makedirs(d,exist_ok=True)
    for j in range(0,len(fl)-T+1,T):
        np.save(os.path.join(d,f"{j//T:04d}.npy"),np.stack(fl[j:j+T]).astype(np.uint8))
    return True

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",required=True)
    ap.add_argument("--out",required=True)
    ap.add_argument("--max_per_class",type=int,default=250)
    a=ap.parse_args()

    meta_path=glob.glob(os.path.join(a.root,"**","metadata.json"),recursive=True)[0]
    vid_dir=os.path.dirname(meta_path)
    meta=json.load(open(meta_path))
    print(f"metadata: {len(meta)} entries in {vid_dir}")

    reals=[v for v,m in meta.items() if m.get("label")=="REAL"]
    fakes=[v for v,m in meta.items() if m.get("label")=="FAKE"]
    print(f"available  REAL {len(reals)}  FAKE {len(fakes)}")
    reals=sorted(reals)[:a.max_per_class]
    fakes=sorted(fakes)[:a.max_per_class]
    print(f"using      REAL {len(reals)}  FAKE {len(fakes)}  (balanced -> test)")

    det=MTCNN(keep_all=False,device="cuda" if torch.cuda.is_available() else "cpu")
    print("device:",det.device)

    for cls,vids in [("real",reals),("fake",fakes)]:
        for k,fn in enumerate(vids):
            vp=os.path.join(vid_dir,fn)
            if not os.path.exists(vp): continue
            name=f"dfdc_{os.path.splitext(fn)[0]}"
            if save(faces(vp,det),a.out,cls,name) and k%25==0:
                print(f"  {cls} {k+1}/{len(vids)}")
    print("done ->",a.out)

if __name__=="__main__": main()
