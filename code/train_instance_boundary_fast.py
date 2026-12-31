"""Fast instance-boundary fine-tune from the semantic checkpoint.

Initialises the 2-channel (semantic+boundary) U-Net from mcf7_best_seg.pth
(head channel 0 copied, boundary channel starts at zero), trains on random
256x256 crops. Far cheaper than full-image training from scratch and the
right fallback when Colab GPU quota is limited. Saves to
checkpoints/mcf7_instance_boundary.pth in the original LiveCell AI folder.
"""
import os, glob, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch.utils.data import Dataset, DataLoader

ROOT = "/content/drive/MyDrive/LiveCell AI"
PREP = os.path.join(ROOT, "data/MCF7_prepared")
INST = os.path.join(ROOT, "data/MCF7_instances")
CACHE = os.path.join(ROOT, "data/MCF7_boundary_cache")
SEM_CKPT = os.path.join(ROOT, "checkpoints/mcf7_best_seg.pth")
OUT = os.path.join(ROOT, "checkpoints/mcf7_instance_boundary.pth")
LAST = os.path.join(ROOT, "checkpoints/mcf7_instance_boundary_last.pth")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.unet import UNet

CROP = 256


def boundary_for(split, fn, shape):
    cache = os.path.join(CACHE, split, fn)
    if os.path.exists(cache):
        return np.load(cache)["boundary"]
    g = np.load(os.path.join(INST, split, fn)); masks = g["masks"] > 0
    b = np.zeros(shape, bool)
    for m in masks:
        if m.sum():
            b |= (m & ~ndimage.binary_erosion(m, iterations=1))
    b = b.astype(np.float32)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez_compressed(cache, boundary=b)
    return b


class Crops(Dataset):
    def __init__(self, split="train", length=1200):
        self.files = sorted(glob.glob(os.path.join(PREP, split, "*.npz")))
        self.split, self.length = split, length
    def __len__(self): return self.length
    def __getitem__(self, i):
        rng = np.random.default_rng(i * 7919 + np.random.randint(1 << 30))
        path = self.files[rng.integers(len(self.files))]
        fn = os.path.basename(path)
        d = np.load(path); image, sem = d["image"], d["mask"]
        bnd = boundary_for(self.split, fn, sem.shape)
        h, w = sem.shape
        y0 = rng.integers(0, h - CROP + 1); x0 = rng.integers(0, w - CROP + 1)
        sl = (slice(y0, y0 + CROP), slice(x0, x0 + CROP))
        if rng.random() < 0.5:
            image, sem, bnd = image[:, ::-1], sem[:, ::-1], bnd[:, ::-1]
            sl = (slice(y0, y0 + CROP), slice(w - x0 - CROP, w - x0))
        x = np.ascontiguousarray(image[sl][None])
        y = np.ascontiguousarray(np.stack([sem[sl], bnd[sl]]).astype(np.float32))
        return torch.from_numpy(x), torch.from_numpy(y)


def loss_fn(logits, y):
    # boundary pixels are rare: weight channel 1 higher
    w = torch.tensor([1.0, 4.0], device=logits.device).view(1, 2, 1, 1)
    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=w)
    p = torch.sigmoid(logits)
    dice = 1 - ((2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1)).mean()
    return bce + dice


def init_from_semantic(model):
    ck = torch.load(SEM_CKPT, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]; msd = model.state_dict()
    for k, v in sd.items():
        if k in msd and msd[k].shape == v.shape:
            msd[k] = v
    # head: channel 0 = semantic, channel 1 (boundary) starts zero
    msd["head.weight"][0] = sd["head.weight"][0]
    msd["head.weight"][1] = 0
    msd["head.bias"][0] = sd["head.bias"][0]
    msd["head.bias"][1] = -2.0
    model.load_state_dict(msd)
    print(f"initialised from semantic checkpoint epoch {ck['epoch']} "
          f"best_val_dice {ck['best_val_dice']:.4f}")


@torch.no_grad()
def validate(model, device, limit=20):
    model.eval(); dices = []
    files = sorted(glob.glob(os.path.join(PREP, "val", "*.npz")))[:limit]
    for path in files:
        d = np.load(path)
        x = torch.from_numpy(d["image"][None, None]).to(device)
        x = F.pad(x, (0, 0, 4, 4))
        p = (torch.sigmoid(model(x))[0, 0, 4:-4] >= 0.5).float().cpu().numpy()
        t = d["mask"]
        dices.append((2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1))
    model.train()
    return float(np.mean(dices))


def main(epochs=10, bs=8, lr=5e-4):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)
    if device == "cpu":
        bs, epochs = 4, 6
        print("CPU fallback: batch 4, 6 epochs of crops", flush=True)
    loader = DataLoader(Crops(length=1200), batch_size=bs, shuffle=True, num_workers=2)
    model = UNet(in_ch=1, out_ch=2, features=(32, 64, 128, 256))
    init_from_semantic(model); model.to(device); model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = 0.0
    started = time.time()
    for epoch in range(epochs):
        tot, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); opt.step()
            tot += loss.item(); n += 1
            if n == 1 or n % 25 == 0:
                elapsed = (time.time() - started) / 60
                print(f"epoch {epoch+1}/{epochs} step {n}/{len(loader)} "
                      f"loss {tot/n:.4f} elapsed_min {elapsed:.1f}", flush=True)
        vd = validate(model, device)
        print(f"epoch {epoch+1}/{epochs} loss {tot/max(n,1):.4f} val_semantic_dice {vd:.4f}", flush=True)
        torch.save(dict(epoch=epoch + 1, model_state_dict=model.state_dict(),
                        best_val_dice=max(best, vd), val_semantic_dice=vd), LAST)
        print("saved last", LAST, flush=True)
        if vd >= best:
            best = vd
            torch.save(dict(epoch=epoch + 1, model_state_dict=model.state_dict(),
                            best_val_dice=best), OUT)
            print("saved best", OUT, flush=True)
    print("best", best)


if __name__ == "__main__":
    main()
