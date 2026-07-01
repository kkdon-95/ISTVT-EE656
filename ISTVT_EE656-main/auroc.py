import argparse
from collections import defaultdict
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from model import ISTVT
from dataset import FFSequenceDataset

def auc_score(y, s):
    pairs = sorted(zip(s, y))
    ranks = [0.0]*len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg = (i + j - 1) / 2.0 + 1
        for k in range(i, j):
            ranks[k] = avg
        i = j
    sum_pos = sum(r for r,(sc,lab) in zip(ranks, pairs) if lab == 1)
    n_pos = sum(y); n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0: return float('nan')
    return (sum_pos - n_pos*(n_pos+1)/2.0) / (n_pos*n_neg)

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--depth", type=int, default=12)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ISTVT(depth=a.depth, pretrained_backbone=False).to(device)
    model.load_state_dict(torch.load(a.ckpt, map_location=device)["model"])
    model.eval()
    loader = DataLoader(FFSequenceDataset(a.data, a.split), batch_size=8)
    seq_y, seq_p = [], []
    fake_p, lab = defaultdict(list), {}
    for seqs, labels, vids in loader:
        p = F.softmax(model(seqs.to(device)).float(), 1)[:,0].cpu()
        for i, v in enumerate(vids):
            yf = 1 - int(labels[i])
            seq_y.append(yf); seq_p.append(float(p[i]))
            fake_p[v].append(float(p[i])); lab[v] = int(labels[i])
    vids = list(fake_p)
    v_scores = [sum(fake_p[v])/len(fake_p[v]) for v in vids]
    v_yfake = [1-lab[v] for v in vids]
    print(f"sequence-level AUROC: {100*auc_score(seq_y, seq_p):.2f}%")
    print(f"video-level   AUROC: {100*auc_score(v_yfake, v_scores):.2f}%")

if __name__ == "__main__":
    main()
