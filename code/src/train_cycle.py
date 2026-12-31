"""Train cell cycle classifier.

python -m src.train_cycle --data data/cell_cycle --epochs 15 --batch 32

Data layout: data/cell_cycle/<class_name>/*.png, classes G1, S, G2, M
If no data exists, this script prints a clear message and exits.
"""
import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from cell_cycle import build_model, CLASSES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cell_cycle")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.001)
    args = ap.parse_args()
    if not os.path.isdir(args.data):
        print(f"No data found at {args.data}/")
        print("Expected layout: data/cell_cycle/G1/*.png, S/*.png, G2/*.png, M/*.png")
        print("Use public cell cycle data first, see PLAN.md Module 3.")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device, "Classes:", CLASSES)
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds = datasets.ImageFolder(args.data, transform=transform)
    print(f"Dataset size: {len(ds)}, classes: {ds.classes}")
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=2)
    model = build_model(num_classes=4, pretrained=True).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    os.makedirs("checkpoints", exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0; correct = 0; n = 0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward(); opt.step()
            total += loss.item()
            correct += (out.argmax(1) == y).sum().item(); n += len(y)
        print(f"Epoch {epoch+1}/{args.epochs} loss {total/len(dl):.4f} train acc {correct/n:.4f}")
        torch.save(model.state_dict(), "checkpoints/best_cycle.pth")
    print("Saved checkpoints/best_cycle.pth")


if __name__ == "__main__":
    main()
