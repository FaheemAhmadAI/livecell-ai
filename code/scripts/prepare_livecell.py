"""Prepare LIVECell images as .npz for fast training.

Run:
  python scripts/prepare_livecell.py --data data/livecell/MCF7 --out data/livecell_npz

Expected layout: --data/*.tif or *.png, masks in --data_masks/*.tif or same folder with _mask suffix.
If masks are in COCO JSON format from LIVECell, convert them first with the LIVECell repo tools.
This starter script handles image + mask .tif pairs.
"""
import argparse
import os
import glob
import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/livecell/MCF7")
    ap.add_argument("--out", default="data/livecell_npz")
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.data, "*.tif")) + glob.glob(os.path.join(args.data, "*.png")))
    print(f"Found {len(files)} images in {args.data}")
    count = 0
    for f in files:
        base = os.path.splitext(os.path.basename(f))[0]
        # Mask candidates
        mask_path = None
        for cand in [
            os.path.join(args.data, base + "_mask.tif"),
            os.path.join(args.data, base + "_mask.png"),
            os.path.join(args.data + "_masks", base + ".tif"),
        ]:
            if os.path.exists(cand):
                mask_path = cand; break
        if mask_path is None:
            continue
        img = np.array(Image.open(f).convert("L")).astype(np.float32) / 255.0
        mask = np.array(Image.open(mask_path)).astype(np.float32)
        mask = (mask > 0).astype(np.float32)
        img_r = np.array(Image.fromarray((img * 255).astype(np.uint8)).resize((args.size, args.size))).astype(np.float32) / 255.0
        mask_r = np.array(Image.fromarray((mask * 255).astype(np.uint8)).resize((args.size, args.size), Image.NEAREST)).astype(np.float32) / 255.0
        mask_r = (mask_r > 0.5).astype(np.float32)
        np.savez_compressed(os.path.join(args.out, base + ".npz"), image=img_r[None, :, :], mask=mask_r[None, :, :])
        count += 1
    print(f"Saved {count} .npz files to {args.out}")


if __name__ == "__main__":
    main()
