import argparse
from collections import defaultdict
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from model import ISTVT
from dataset import FFSequenceDataset


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=8)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = ISTVT(depth=a.depth, pretrained_backbone=False).to(device)
    ck = torch.load(a.ckpt, map_location=device)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"loaded {a.ckpt} (epoch {ck.get('epoch','?')}, saved best {ck.get('best','?')})")

    loader = DataLoader(FFSequenceDataset(a.data, a.split), batch_size=a.batch_size)

    seq_y, seq_p = [], []                      
    fake_p, lab = defaultdict(list), {}       
    for seqs, labels, vids in loader:
        logits = model(seqs.to(device)).float()             
        p = F.softmax(logits, 1)[:, 0].cpu()                
        for i, v in enumerate(vids):
            yf = 1 - int(labels[i])                          
            seq_y.append(yf); seq_p.append(float(p[i]))
            fake_p[v].append(float(p[i])); lab[v] = int(labels[i])

    #sequence level
    seq_acc = 100.0 * sum((sp > 0.5) == (sy == 1) for sp, sy in zip(seq_p, seq_y)) / len(seq_y)

    #video level
    vids = list(fake_p)
    v_scores = [sum(fake_p[v]) / len(fake_p[v]) for v in vids]
    v_labels = [lab[v] for v in vids]                        
    v_yfake = [1 - l for l in v_labels]                      
    vid_acc = 100.0 * sum((s > 0.5) == (yf == 1) for s, yf in zip(v_scores, v_yfake)) / len(vids)

    print(f"sequences: {len(seq_y)} | videos: {len(vids)}")
    print(f"sequence-level accuracy: {seq_acc:.2f}%")
    print(f"video-level   accuracy: {vid_acc:.2f}%")

    #auroc
    def auroc(y, s, name):
        pos, neg = sum(y), len(y) - sum(y)
        if pos == 0 or neg == 0:
            print(f"{name} AUROC: undefined (only one class present: pos={pos}, neg={neg})")
            return
        try:
            from sklearn.metrics import roc_auc_score
            print(f"{name} AUROC: {100.0*roc_auc_score(y, s):.2f}%")
        except Exception as e:
            print(f"{name} AUROC error:", repr(e))

    auroc(seq_y, seq_p, "sequence-level")
    auroc(v_yfake, v_scores, "video-level  ")


if __name__ == "__main__":
    main()
