"""Train instance-aware U-Net: semantic + boundary heads (Colab GPU).

Why: semantic-only masks merge touching MCF7 colonies; connected components
gave instance F1 0.048 and watershed 0.072 on the G4 sequence. A boundary
channel lets instances be separated as semantic minus boundary, then
connected components. Run in Colab with Drive mounted; data paths match the
original LiveCell AI folder. Not run on CPU - training needs the GPU.
"""
import os, glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from torch.utils.data import Dataset, DataLoader

ROOT = "/content/drive/MyDrive/LiveCell AI"
PREP = os.path.join(ROOT, "data/MCF7_prepared")
INST = os.path.join(ROOT, "data/MCF7_instances")
OUT = os.path.join(ROOT, "checkpoints/mcf7_instance_boundary.pth")
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.unet import UNet


class MCF7(Dataset):
    def __init__(self, split):
        self.files = sorted(glob.glob(os.path.join(PREP, split, "*.npz")))
        self.split = split
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        fn = os.path.basename(self.files[i])
        d = np.load(self.files[i]); image, sem = d["image"], d["mask"]
        cache = os.path.join(ROOT, "data/MCF7_boundary_cache", self.split, fn)
        if os.path.exists(cache):
            boundary = np.load(cache)["boundary"]
        else:
            g = np.load(os.path.join(INST, self.split, fn)); masks = g["masks"] > 0
            boundary = np.zeros(sem.shape, bool)
            for m in masks:
                if m.sum() == 0: continue
                boundary |= (m & ~ndimage.binary_erosion(m, iterations=1))
            boundary = boundary.astype(np.float32)
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            np.savez_compressed(cache, boundary=boundary)
        y = np.stack([sem, boundary]).astype(np.float32)
        return torch.from_numpy(image[None]), torch.from_numpy(y)


def loss_fn(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    dice = 1 - ((2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1)).mean()
    return bce + dice


def main(epochs=25, bs=4, lr=1e-3):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device)
    train = DataLoader(MCF7("train"), batch_size=bs, shuffle=True, num_workers=2)
    val = DataLoader(MCF7("val"), batch_size=bs, num_workers=2)
    model = UNet(in_ch=1, out_ch=2, features=(32, 64, 128, 256)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = 0.0
    for epoch in range(epochs):
        model.train()
        for x, y in train:
            x, y = x.to(device), y.to(device)
            x = F.pad(x, (0, 0, 4, 4)); y = F.pad(y, (0, 0, 4, 4))
            opt.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); opt.step()
        model.eval(); dices = []
        with torch.no_grad():
            for x, y in val:
                x = F.pad(x.to(device), (0, 0, 4, 4))
                p = (torch.sigmoid(model(x))[:, 0] >= 0.5).float().cpu()
                t = y[:, 0]
                dices.append(((2 * (p * t).sum((1, 2)) + 1) / (p.sum((1, 2)) + t.sum((1, 2)) + 1)).mean().item())
        vd = float(np.mean(dices)); print(f"epoch {epoch+1} val semantic dice {vd:.4f}", flush=True)
        if vd > best:
            best = vd
            torch.save(dict(epoch=epoch + 1, model_state_dict=model.state_dict(),
                            best_val_dice=best), OUT)
    print("best", best, "saved", OUT)
    print("Next: instances = connected components of (semantic>=0.5) & (boundary<0.5),")
    print("then rerun code/predicted_mask_tracking.py evaluation unchanged.")


if __name__ == "__main__":
    main()
