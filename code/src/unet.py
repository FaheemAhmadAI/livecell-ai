"""U-Net for cell segmentation. 1 channel in, 1 channel out."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, features=(32, 64, 128, 256)):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.enc = nn.ModuleList()
        self.dec = nn.ModuleList()
        self.up = nn.ModuleList()
        ch = in_ch
        for f in features:
            self.enc.append(block(ch, f))
            ch = f
        self.bottleneck = block(features[-1], features[-1] * 2)
        rev = list(reversed(features))
        ch = features[-1] * 2
        for f in rev:
            self.up.append(nn.ConvTranspose2d(ch, f, 2, stride=2))
            self.dec.append(block(ch, f))
            ch = f
        self.head = nn.Conv2d(features[0], out_ch, 1)

    def forward(self, x):
        skips = []
        for enc in self.enc:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, s in zip(self.up, self.dec, reversed(skips)):
            x = up(x)
            x = dec(torch.cat([s, x], dim=1))
        return self.head(x)


def dice_loss(logits, y, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * y).sum((2, 3))
    denom = p.sum((2, 3)) + y.sum((2, 3))
    return 1 - ((2 * inter + eps) / (denom + eps)).mean()


def bce_dice_loss(logits, y):
    return F.binary_cross_entropy_with_logits(logits, y) + dice_loss(logits, y)


if __name__ == "__main__":
    m = UNet()
    x = torch.zeros(2, 1, 256, 256)
    print(m(x).shape, sum(p.numel() for p in m.parameters()))
