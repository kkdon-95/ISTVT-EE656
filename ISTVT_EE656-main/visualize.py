import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import ISTVT


def _rollup(blocks, kind, P_or_S, device):
    U = None
    for blk in blocks:
        mha = (blk.temporal if kind == "temporal" else blk.spatial).mha
        A, g = mha.last_attn, mha.last_grad
        if A is None or g is None:
            continue
        G, _, L, _ = A.shape                     
        cam = (A * g).mean(1).clamp(min=0)        
        abar = torch.eye(L, device=cam.device).expand(G, L, L) + cam
        U = abar if U is None else torch.bmm(U, abar)
    return U


@torch.enable_grad()
def compute_heatmaps(model, x, feat=19, target_class=0, device="cpu"):
    model.eval()
    x = x.to(device)
    model.zero_grad(set_to_none=True)
    logits = model(x, save=True)                  
    logits[0, target_class].backward()            
    H = W = feat

    Ut = _rollup(model.blocks, "temporal", None, device)   
    Us = _rollup(model.blocks, "spatial", None, device)   
    Ut = Ut[1:, 0, 1:]                            
    Us = Us[1:, 0, 1:]                          
    Ut = Ut.t().reshape(-1, H, W)                
    Us = Us.reshape(-1, H, W)                   
    Hi = x.shape[-1]
    up = lambda u: F.interpolate(u.unsqueeze(1), (Hi, Hi),
                                 mode="bilinear", align_corners=False).squeeze(1)
    return up(Ut).detach().cpu(), up(Us).detach().cpu()


def _norm(a):
    a = a - a.min(); return a / (a.max() + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seq", required=True, help=".npy (T,300,300,3) uint8")
    ap.add_argument("--out", default="heatmaps.png")
    ap.add_argument("--depth", type=int, default=12)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = ISTVT(depth=a.depth, pretrained_backbone=False).to(device)
    model.load_state_dict(torch.load(a.ckpt, map_location=device)["model"])

    raw = np.load(a.seq).astype(np.float32) / 255.0          
    x = torch.from_numpy(raw).permute(0, 3, 1, 2)[None]
    x = (x - 0.5) / 0.5
    Ut, Us = compute_heatmaps(model, x, target_class=0, device=device)
    np.save(a.out.replace(".png", "_temporal.npy"), Ut.numpy())
    np.save(a.out.replace(".png", "_spatial.npy"), Us.numpy())

    T = raw.shape[0]
    fig, ax = plt.subplots(3, T, figsize=(2.2 * T, 6.6))
    rows = ["RGB", "Spatial", "Temporal"]
    for t in range(T):
        ax[0, t].imshow(raw[t])
        ax[1, t].imshow(raw[t]); ax[1, t].imshow(_norm(Us[t]), cmap="jet", alpha=0.5)
        ax[2, t].imshow(raw[t]); ax[2, t].imshow(_norm(Ut[t]), cmap="jet", alpha=0.5)
        for r in range(3):
            ax[r, t].axis("off")
            if t == 0:
                ax[r, t].set_ylabel(rows[r], fontsize=12)
    plt.tight_layout(); plt.savefig(a.out, dpi=120, bbox_inches="tight")
    print("saved", a.out, "| spatial/temporal maps:", tuple(Us.shape))


if __name__ == "__main__":
    main()
