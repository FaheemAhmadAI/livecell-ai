"""Run LiveCell AI boundary v3 model on your own images.

Usage:
  python run_model.py --checkpoint checkpoints/mcf7_instance_boundary_v3_last.pth --input sample_input --output output

Input: folder with .png/.jpg/.tif images, or .npz files with key 'image'
(float 0-1 or 0-255). Images are resized/padded internally by centre
padding height to a multiple of 16.
Output per image: instance label PNG, overlay PNG, and counts.csv
with cell count and confluence percent.
"""
import argparse, csv, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "code"))
from src.unet import UNet


def load_image(path):
    if path.endswith(".npz"):
        arr = np.load(path)["image"].astype(np.float32)
    else:
        arr = np.array(Image.open(path).convert("L"), dtype=np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    return arr


@torch.no_grad()
def predict(model, image, device):
    h, w = image.shape
    ph = (16 - h % 16) % 16
    pw = (16 - w % 16) % 16
    x = torch.from_numpy(image)[None, None].to(device)
    x = F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))
    p = torch.sigmoid(model(x))[0].cpu().numpy()
    return p[:, ph // 2:ph // 2 + h, pw // 2:pw // 2 + w]


def instances(sem, bnd, min_area=80):
    mask = (sem >= 0.5) & (bnd < 0.4)
    raw, n = ndimage.label(mask, structure=np.ones((3, 3), int))
    sizes = ndimage.sum(mask, raw, range(1, n + 1)) if n else np.array([])
    keep = np.zeros(n + 1, int); nid = 0
    for i, s in enumerate(sizes, 1):
        if s >= min_area:
            nid += 1; keep[i] = nid
    return keep[raw], nid, float((sem >= 0.5).mean() * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="output")
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = UNet(in_ch=1, out_ch=2, features=(32, 64, 128, 256))
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.to(device).eval()
    files = sorted(f for f in os.listdir(args.input)
                   if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npz")))
    if not files:
        print("no images found in", args.input); return
    rows = []
    rng = np.random.default_rng(0)
    for fn in files:
        image = load_image(os.path.join(args.input, fn))
        p = predict(model, image, device)
        labels, count, conf = instances(p[0], p[1])
        base = os.path.splitext(fn)[0]
        Image.fromarray(labels.astype(np.uint16)).save(
            os.path.join(args.output, base + "_labels.png"))
        overlay = np.stack([image] * 3, -1)
        colors = rng.random((count + 1, 3)); colors[0] = 0
        colored = colors[labels]
        overlay = np.where(labels[..., None] > 0, 0.5 * overlay + 0.5 * colored, overlay)
        Image.fromarray((overlay * 255).astype(np.uint8)).save(
            os.path.join(args.output, base + "_overlay.png"))
        rows.append(dict(filename=fn, cell_count=count, confluence_pct=round(conf, 2)))
        print(fn, "cells", count, "confluence", round(conf, 2), "%")
    with open(os.path.join(args.output, "counts.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("saved to", args.output)


if __name__ == "__main__":
    main()
