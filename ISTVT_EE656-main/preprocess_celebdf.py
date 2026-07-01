"""
Celeb-DF v2 structure (Kaggle reubensuju/celeb-df-v2):
  Celeb-real/        real videos (label 1)
  Celeb-synthesis/   deepfake videos (label 0)
  YouTube-real/      extra real (unused)
"""
import argparse, glob, os, random
import cv2, numpy as np, torch
from facenet_pytorch import MTCNN

T, SZ, NOSE, STRIDE, MAXF = 6, 300, 2, 5, 270


def find_dir(root, name):
    hits = glob.glob(os.path.join(root, "**", name), recursive=True)
    return hits[0] if hits else None


def find_file(root, name):
    hits = glob.glob(os.path.join(root, "**", name), recursive=True)
    return hits[0] if hits else None


def load_test_set(root):
    f = find_file(root, "List_of_testing_videos.txt")
    if not f:
        print("[warn] List_of_testing_videos.txt not found -> random split only")
        return set()
    test = set()
    for line in open(f):
        for tok in line.split():
            if tok.endswith(".mp4"):
                test.add(os.path.basename(tok))
    print(f"[info] {len(test)} videos in official test list")
    return test


def align(rgb, box, lms):
    x1, y1, x2, y2 = box
    side = 1.25 * max(x2 - x1, y2 - y1)
    cx, cy = lms[NOSE]
    l, t = int(cx - side / 2), int(cy - side / 2)
    r, b = int(cx + side / 2), int(cy + side / 2)
    H, W = rgb.shape[:2]
    pl, pt, pr, pb = max(0, -l), max(0, -t), max(0, r - W), max(0, b - H)
    pad = cv2.copyMakeBorder(rgb, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return cv2.resize(pad[t + pt:b + pt, l + pl:r + pl], (SZ, SZ))


def faces(path, det):
    cap = cv2.VideoCapture(path); out = []; i = 0
    while i < MAXF:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % STRIDE == 0:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            box, _, lms = det.detect(rgb, landmarks=True)
            if box is not None:
                out.append(align(rgb, box[0], lms[0]))
        i += 1
    cap.release()
    return out


def save(fl, out, split, cls, name):
    d = os.path.join(out, split, cls, name)
    if os.path.isdir(d) and glob.glob(d + "/*.npy"):
        return False
    os.makedirs(d, exist_ok=True)
    for j in range(0, len(fl) - T + 1, T):
        np.save(os.path.join(d, f"{j // T:04d}.npy"),
                np.stack(fl[j:j + T]).astype(np.uint8))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_real", type=int, default=590)
    ap.add_argument("--max_fake", type=int, default=1500)
    ap.add_argument("--val_ratio", type=float, default=0.1)
    a = ap.parse_args()
    random.seed(0)

    real_dir = find_dir(a.root, "Celeb-real")
    fake_dir = find_dir(a.root, "Celeb-synthesis")
    assert real_dir and fake_dir, f"Celeb-real / Celeb-synthesis not found under {a.root}"
    test_set = load_test_set(a.root)

    real = sorted(glob.glob(os.path.join(real_dir, "*.mp4")))[:a.max_real]
    fake = sorted(glob.glob(os.path.join(fake_dir, "*.mp4")))[:a.max_fake]
    print(f"real: {len(real)}  fake: {len(fake)}")

    det = MTCNN(keep_all=False, device="cuda" if torch.cuda.is_available() else "cpu")
    print("device:", det.device)

    def split_of(path, train_pool):
        name = os.path.basename(path)
        if name in test_set:
            return "test"
        return "val" if path in train_pool else "train"

    for cls, vids in [("real", real), ("fake", fake)]:
        non_test = [v for v in vids if os.path.basename(v) not in test_set]
        random.shuffle(non_test)
        n_val = int(len(non_test) * a.val_ratio)
        val_pool = set(non_test[:n_val])
        for k, vp in enumerate(vids):
            split = "test" if os.path.basename(vp) in test_set else \
                    ("val" if vp in val_pool else "train")
            name = os.path.splitext(os.path.basename(vp))[0]
            if save(faces(vp, det), a.out, split, cls, name):
                print(f"  {cls} {k+1}/{len(vids)} [{split}] {name}")
    print("done ->", a.out)


if __name__ == "__main__":
    main()
