"""Make figures for README: image, true mask, predicted mask, overlay.

Run after segmentation training:
  python scripts/make_figures.py --data data/stage1_train --checkpoint checkpoints/best_seg.pth
Output: results/figures/fig_<id>.png
"""
import argparse
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from unet import UNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/stage1_train")
    ap.add_argument("--checkpoint", default="checkpoints/best_seg.pth")
    ap.add_argument("--num-images", type=int, default=6)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet().to(device)
    if os.path.exists(args.checkpoint):
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    os.makedirs("results/figures", exist_ok=True)
    # Use .npz files if available, else DSB2018 folders
    import glob
    from PIL import Image
    from dataset import merge_masks
    cases = sorted(os.listdir(args.data))[: args.num_images]
    for case_id in cases:
        img_path = os.path.join(args.data, case_id, "images", case_id + ".png")
        if not os.path.exists(img_path):
            continue
        img = np.array(Image.open(img_path).convert("L")).astype(np.float32) / 255.0
        true = merge_masks(os.path.join(args.data, case_id, "masks"))
        img_r = np.array(Image.fromarray((img * 255).astype(np.uint8)).resize((256, 256))).astype(np.float32) / 255.0
        x = torch.from_numpy(img_r[None, None, :, :]).to(device)
        with torch.no_grad():
            pred = (torch.sigmoid(model(x)) > 0.5).cpu().numpy()[0, 0]
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(img, cmap="gray"); axes[0].set_title("Image"); axes[0].axis("off")
        axes[1].imshow(true, cmap="gray"); axes[1].set_title("True mask"); axes[1].axis("off")
        axes[2].imshow(pred, cmap="gray"); axes[2].set_title("Predicted mask"); axes[2].axis("off")
        plt.tight_layout()
        plt.savefig(f"results/figures/fig_{case_id}.png", dpi=150)
        plt.close()
        print(f"Saved results/figures/fig_{case_id}.png")


if __name__ == "__main__":
    main()
