import argparse, glob, os
from concurrent.futures import ProcessPoolExecutor, as_completed
import cv2, numpy as np, torch
from facenet_pytorch import MTCNN

T, SZ, NOSE, STRIDE, MAXF = 6, 300, 2, 2, 120
_det = None  


def get_det():
    global _det
    if _det is None:
        _det = MTCNN(keep_all=False, device="cuda" if torch.cuda.is_available() else "cpu")
    return _det


def find_dir(root, name):
    h = glob.glob(os.path.join(root, "**", name), recursive=True)
    return h[0] if h else None

def align(rgb, box, lms):
    x1,y1,x2,y2=box; side=1.25*max(x2-x1,y2-y1); cx,cy=lms[NOSE]
    l,t=int(cx-side/2),int(cy-side/2); r,b=int(cx+side/2),int(cy+side/2)
    H,W=rgb.shape[:2]; pl,pt,pr,pb=max(0,-l),max(0,-t),max(0,r-W),max(0,b-H)
    pad=cv2.copyMakeBorder(rgb,pt,pb,pl,pr,cv2.BORDER_CONSTANT,value=(0,0,0))
    return cv2.resize(pad[t+pt:b+pt,l+pl:r+pl],(SZ,SZ))

def assign(i, n):
    if i < int(n*0.8): return "train"
    if i < int(n*0.9): return "val"
    return "test"

def worker(args):
    vp, out, split, cls, name = args
    d = os.path.join(out, split, cls, name)
    if os.path.isdir(d) and glob.glob(d + "/*.npy"):
        return name + " (skip)"
    cap = cv2.VideoCapture(vp); frames=[]; i=0
    while i < MAXF:
        ok,bgr = cap.read()
        if not ok: break
        if i % STRIDE == 0: frames.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    if not frames: return name + " (no frames)"
    det = get_det()
    out_f=[]
    try:
        boxes,_,lms = det.detect(frames, landmarks=True)
        for rgb,box,lm in zip(frames,boxes,lms):
            if box is not None: out_f.append(align(rgb,box[0],lm[0]))
    except Exception:
        for rgb in frames:
            box,_,lm = det.detect(rgb,landmarks=True)
            if box is not None: out_f.append(align(rgb,box[0],lm[0]))
    if not out_f: return name + " (no faces)"
    os.makedirs(d, exist_ok=True)
    for j in range(0, len(out_f)-T+1, T):
        np.save(os.path.join(d,f"{j//T:04d}.npy"), np.stack(out_f[j:j+T]).astype(np.uint8))
    return name + " ok"

def build_jobs(videos, cls, out, tag):
    n=len(videos); jobs=[]
    for i,vp in enumerate(videos):
        name=f"{tag}_{os.path.splitext(os.path.basename(vp))[0]}"
        jobs.append((vp, out, assign(i,n), cls, name))
    return jobs

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--ff_root",required=True)
    ap.add_argument("--celeb_root",required=True)
    ap.add_argument("--out",required=True)
    ap.add_argument("--ff_n",type=int,default=500)
    ap.add_argument("--celeb_n",type=int,default=500)
    ap.add_argument("--ff_method",default="Deepfakes")
    ap.add_argument("--workers",type=int,default=8)
    a=ap.parse_args()

    ff_real=sorted(glob.glob(os.path.join(a.ff_root,"original_sequences","youtube","c23","videos","*.mp4")))[:a.ff_n]
    ff_fake=sorted(glob.glob(os.path.join(a.ff_root,"manipulated_sequences",a.ff_method,"c23","videos","*.mp4")))[:a.ff_n]
    cr=find_dir(a.celeb_root,"Celeb-real"); cf=find_dir(a.celeb_root,"Celeb-synthesis")
    assert cr and cf, "Celeb-DF folders not found"
    c_real=sorted(glob.glob(os.path.join(cr,"*.mp4")))[:a.celeb_n]
    c_fake=sorted(glob.glob(os.path.join(cf,"*.mp4")))[:a.celeb_n]
    print(f"FF++ real {len(ff_real)} fake {len(ff_fake)} | CelebDF real {len(c_real)} fake {len(c_fake)}")

    jobs = (build_jobs(ff_real,"real",a.out,"ff") + build_jobs(ff_fake,"fake",a.out,"ff")
            + build_jobs(c_real,"real",a.out,"celeb") + build_jobs(c_fake,"fake",a.out,"celeb"))
    print(f"total {len(jobs)} videos, {a.workers} workers")

    done=0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs={ex.submit(worker,j):j for j in jobs}
        for f in as_completed(futs):
            done+=1
            if done % 50 == 0: print(f"  {done}/{len(jobs)}")
    print("done ->", a.out)

if __name__=="__main__":
    import torch.multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    main()
