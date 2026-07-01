import argparse, math, os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.amp import autocast, GradScaler

from model import ISTVT
from dataset import FFSequenceDataset

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps, correct = [], [], 0
    rc = rt = fc = ft = 0
    for seqs, labels, _ in loader:
        with autocast("cuda", enabled=(device == "cuda")):
            logits = model(seqs.to(device))
        prob_fake = F.softmax(logits.float(), 1)[:, 0].cpu()
        pred = logits.argmax(1).cpu()
        correct += (pred == labels).sum().item()
        for i in range(labels.numel()):
            ys.append(1 - int(labels[i]))
            ps.append(prob_fake[i].item())
            if labels[i] == 1: rt += 1; rc += int(pred[i] == 1)
            else:              ft += 1; fc += int(pred[i] == 0)
    acc = 100.0 * correct / max(1, len(ys))
    real_acc = 100.0 * rc / max(1, rt)
    fake_acc = 100.0 * fc / max(1, ft)
    auc = 100.0 * _auroc(ys, ps)
    return acc, real_acc, fake_acc, auc


def _auroc(y, s):
    if len(set(y)) < 2:
        return 0.0
    pairs = sorted(zip(s, y))
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg = (i + j - 1) / 2.0 + 1
        for k in range(i, j):
            ranks[k] = avg
        i = j
    sum_pos = sum(r for r, (sc, lab) in zip(ranks, pairs) if lab == 1)
    n_pos = sum(y); n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def set_lr(opt, epoch, warmup, total, base):
    if epoch < warmup:
        lr = base * (epoch + 1) / warmup
    else:
        p = (epoch - warmup) / max(1, total - warmup)
        lr = 0.5 * base * (1 + math.cos(math.pi * p))
    for g in opt.param_groups:
        g["lr"] = lr
    return lr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="experiments")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--accum_steps", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--seq_len", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--resume", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "| batch:", a.batch_size, "| lr peak:", a.lr, "| epochs:", a.epochs)

    train_ds = FFSequenceDataset(a.data, "train")
    val_ds = FFSequenceDataset(a.data, "val")

    labels = [lbl for _, lbl, _ in train_ds.items]
    n_fake = labels.count(0); n_real = labels.count(1)
    print(f"train seqs: {len(train_ds)} (real {n_real}, fake {n_fake}) | val seqs: {len(val_ds)}")

    cw = {0: 1.0 / max(1, n_fake), 1: 1.0 / max(1, n_real)}
    sample_w = [cw[l] for l in labels]
    sampler = WeightedRandomSampler(sample_w, num_samples=len(train_ds), replacement=True)
    loss_w = torch.tensor([1.0 / max(1, n_fake), 1.0 / max(1, n_real)], device=device)
    loss_w = loss_w / loss_w.sum() * 2.0
    criterion = nn.CrossEntropyLoss(weight=loss_w)

    tl = DataLoader(train_ds, a.batch_size, sampler=sampler, num_workers=a.workers,
                    drop_last=True, pin_memory=True, persistent_workers=(a.workers > 0))
    vl = DataLoader(val_ds, a.batch_size, shuffle=False, num_workers=a.workers,
                    pin_memory=True, persistent_workers=(a.workers > 0))

    model = ISTVT(seq_len=a.seq_len, depth=a.depth,
                  pretrained_backbone=not a.no_pretrained).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, weight_decay=1e-4)
    scaler = GradScaler("cuda", enabled=(device == "cuda"))

    start, best = 0, 0.0
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location=device)
        model.load_state_dict(ck["model"])    
        print(f"loaded weights from {a.resume} (fine-tuning, fresh epoch count)")

    for epoch in range(start, a.epochs):
        lr = set_lr(opt, epoch, a.warmup, a.epochs, a.lr)
        model.train(); opt.zero_grad()
        for step, (seqs, lbls, _) in enumerate(tl):
            seqs = seqs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)
            with autocast("cuda", enabled=(device == "cuda")):
                loss = criterion(model(seqs), lbls) / a.accum_steps
            scaler.scale(loss).backward()
            if (step + 1) % a.accum_steps == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad()
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{len(tl)} lr {lr:.2e} "
                      f"loss {loss.item()*a.accum_steps:.4f}")
        acc, ra, fa, auc = evaluate(model, vl, device)
        print(f"== epoch {epoch}  acc {acc:.1f}%  real {ra:.1f}%  fake {fa:.1f}%  "
              f"AUROC {auc:.2f}  (best {best:.2f}) ==")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "epoch": epoch, "best": best}, os.path.join(a.out, "last.pth"))
        if auc > best:
            best = auc
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "epoch": epoch, "best": best}, os.path.join(a.out, "best.pth"))
            print(f"   saved best.pth (AUROC {best:.2f})")
    print("done. best val AUROC:", best)


if __name__ == "__main__":
    main()
