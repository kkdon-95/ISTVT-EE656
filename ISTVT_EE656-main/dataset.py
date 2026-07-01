import glob
import os
import numpy as np
import torch
from torch.utils.data import Dataset

_MEAN = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
_STD = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)


class FFSequenceDataset(Dataset):
    def __init__(self, root, split):
        self.items = []
        for label, sub in [(1, "real"), (0, "fake")]:
            pattern = os.path.join(root, split, sub, "*", "*.npy")
            for p in glob.glob(pattern):
                vid = os.path.basename(os.path.dirname(p))
                self.items.append((p, label, vid))
        if not self.items:
            raise RuntimeError(f"no .npy sequences under {os.path.join(root, split)}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label, vid = self.items[i]
        seq = np.load(path).astype(np.float32) / 255.0          #(T,H,W,3)
        seq = torch.from_numpy(seq).permute(0, 3, 1, 2)          #(T,3,H,W)
        seq = (seq - _MEAN) / _STD
        return seq, label, vid
