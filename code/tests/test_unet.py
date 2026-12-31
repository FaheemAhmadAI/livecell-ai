"""Test U-Net and cell cycle model shapes. Skipped if torch is not installed."""
import os
import sys
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from unet import UNet
from cell_cycle import build_model


def test_unet_shape():
    m = UNet()
    x = torch.zeros(2, 1, 256, 256)
    y = m(x)
    assert y.shape == (2, 1, 256, 256)


def test_cycle_shape():
    m = build_model(num_classes=4, pretrained=False)
    x = torch.zeros(2, 3, 64, 64)
    y = m(x)
    assert y.shape == (2, 4)
