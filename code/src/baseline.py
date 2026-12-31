"""Otsu and Cellpose baselines for segmentation.

python -m src.baseline --data data/stage1_train --num-images 20 --method otsu
python -m src.baseline --data data/livecell/MCF7 --num-images 20 --method cellpose
"""
import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from metrics import dice_score
from segment import otsu_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/stage1_train")
    ap.add_argument("--num-images", type=int, default=20)
    ap.add_argument("--method", choices=["otsu", "cellpose"], default="otsu")
    args = ap.parse_args()
    print(f"Baseline method: {args.method}, data: {args.data}")
    if args.method == "cellpose":
        try:
            from segment import cellpose_segment
            print("Cellpose baseline: run cellpose_segment() on each image in scripts/run_pipeline.py")
            print("Cellpose SEG on LIVECell test is about 0.59 in published benchmarks.")
            print("Record your own SEG on MCF7 here, do not copy the published number as your result.")
        except ImportError as e:
            print(f"Cellpose not installed: {e}")
        return
    # Otsu on DSB2018
    from PIL import Image
    from dataset import merge_masks, list_dsb2018
    cases = list_dsb2018(args.data)[: args.num_images]
    dices = []
    for case_id in cases:
        img_path = os.path.join(args.data, case_id, "images", case_id + ".png")
        if not os.path.exists(img_path):
            continue
        img = np.array(Image.open(img_path).convert("L")).astype(np.float32)
        true = merge_masks(os.path.join(args.data, case_id, "masks"))
        pred = otsu_mask(img)
        # Resize pred to true size if needed
        if pred.shape != true.shape:
            from PIL import Image as PILImage
            pred = np.array(PILImage.fromarray((pred * 255).astype(np.uint8)).resize((true.shape[1], true.shape[0]))) > 127
        dices.append(dice_score(pred, true))
    if dices:
        print(f"Otsu baseline Dice: {np.mean(dices):.4f}, n={len(dices)}")
    else:
        print("No images found. Run: python main.py download --dataset dsb2018")


if __name__ == "__main__":
    main()
