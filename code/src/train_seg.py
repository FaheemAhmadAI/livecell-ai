"""Train U-Net for segmentation.

python -m src.train_seg --data data/stage1_train --epochs 25 --batch 8
python -m src.train_seg --data data/livecell/MCF7 --epochs 25 --batch 8
"""
import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from unet import UNet, bce_dice_loss
from metrics import dice_score


class SegDataset(Dataset):
    def __init__(self, data_dir):
        # DSB2018 layout: data_dir/<image_id>/images/<id>.png, masks/<id>/*.png
        # LIVECell simple layout: data_dir/*.tif with masks in data_dir_masks, handled in prepare script as .npz
        # This starter loads .npz files made by scripts/prepare_livecell.py, or DSB2018 folders
        self.files = []
        import glob
        self.files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
        self.data_dir = data_dir
        self.dsb_ids = []
        if not self.files:
            # DSB2018 folders
            for d in sorted(os.listdir(data_dir)):
                img_path = os.path.join(data_dir, d, "images", d + ".png")
                if os.path.exists(img_path):
                    self.dsb_ids.append(d)

    def __len__(self):
        return len(self.files) if self.files else len(self.dsb_ids)

    def __getitem__(self, idx):
        if self.files:
            d = np.load(self.files[idx])
            x = torch.from_numpy(d["image"].astype(np.float32))
            y = torch.from_numpy(d["mask"].astype(np.float32))
            return x, y
        # DSB2018
        from PIL import Image
        from dataset import merge_masks
        case_id = self.dsb_ids[idx]
        img_path = os.path.join(self.data_dir, case_id, "images", case_id + ".png")
        img = np.array(Image.open(img_path).convert("L")).astype(np.float32) / 255.0
        mask = merge_masks(os.path.join(self.data_dir, case_id, "masks"))
        # Resize to 256
        from PIL import Image as PILImage
        img_r = np.array(PILImage.fromarray((img * 255).astype(np.uint8)).resize((256, 256))).astype(np.float32) / 255.0
        mask_r = np.array(PILImage.fromarray((mask * 255).astype(np.uint8)).resize((256, 256))).astype(np.float32) / 255.0
        mask_r = (mask_r > 0.5).astype(np.float32)
        return torch.from_numpy(img_r[None, :, :]), torch.from_numpy(mask_r[None, :, :])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/stage1_train")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.001)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    ds = SegDataset(args.data)
    print(f"Dataset size: {len(ds)}")
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=2)
    model = UNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    os.makedirs("checkpoints", exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = bce_dice_loss(model(x), y)
            loss.backward(); opt.step()
            total += loss.item()
        print(f"Epoch {epoch+1}/{args.epochs} loss {total/len(dl):.4f}")
        torch.save(model.state_dict(), "checkpoints/best_seg.pth")
    print("Saved checkpoints/best_seg.pth")


if __name__ == "__main__":
    main()
