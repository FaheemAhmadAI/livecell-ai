"""Evaluate segmentation, tracking, and cell cycle.

python -m src.evaluate --mode seg --data data/stage1_train --checkpoint checkpoints/best_seg.pth
python -m src.evaluate --mode cycle --data data/cell_cycle --checkpoint checkpoints/best_cycle.pth
"""
import argparse
import csv
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from metrics import dice_score, iou_score, classification_metrics


def evaluate_seg(args, device):
    from train_seg import SegDataset
    from torch.utils.data import DataLoader
    from unet import UNet
    ds = SegDataset(args.data)
    dl = DataLoader(ds, batch_size=1, shuffle=False)
    model = UNet().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    dices = []; ious = []
    with torch.no_grad():
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            pred = (torch.sigmoid(model(x)) > 0.5).cpu().numpy()[0, 0]
            true = y.cpu().numpy()[0, 0]
            dices.append(dice_score(pred, true)); ious.append(iou_score(pred, true))
    print(f"Mean Dice: {np.mean(dices):.4f}, Mean IoU: {np.mean(ious):.4f}, n={len(dices)}")
    os.makedirs("results", exist_ok=True)
    with open("results/test_metrics.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["dice", "iou"])
        for d, i in zip(dices, ious):
            w.writerow([d, i])
    print("Saved results/test_metrics.csv")


def evaluate_cycle(args, device):
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader
    from cell_cycle import build_model
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds = datasets.ImageFolder(args.data, transform=transform)
    dl = DataLoader(ds, batch_size=32, shuffle=False)
    model = build_model(num_classes=4, pretrained=False).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    y_true = []; y_pred = []
    with torch.no_grad():
        for x, y in dl:
            out = model(x.to(device))
            y_pred.extend(out.argmax(1).cpu().numpy().tolist())
            y_true.extend(y.numpy().tolist())
    m = classification_metrics(y_true, y_pred, num_classes=4)
    print(f"Accuracy: {m['accuracy']:.4f}, Macro F1: {m['macro_f1']:.4f}")
    print("Per-class accuracy:", [round(v, 3) for v in m["per_class_accuracy"]])
    print("Confusion matrix:", m["confusion"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["seg", "cycle"], default="seg")
    ap.add_argument("--data", default="data/stage1_train")
    ap.add_argument("--checkpoint", default="checkpoints/best_seg.pth")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.mode == "seg":
        evaluate_seg(args, device)
    else:
        evaluate_cycle(args, device)


if __name__ == "__main__":
    main()
