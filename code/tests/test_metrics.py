"""Test Dice, IoU, classification, mitosis F1. No torch needed."""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from metrics import dice_score, iou_score, classification_metrics, mitosis_f1, f1_at_iou


def test_dice():
    a = np.ones((4, 4))
    assert dice_score(a, a) > 0.9999
    assert iou_score(a, a) > 0.9999


def test_classification():
    y_true = [0, 1, 2, 3, 0, 1]
    y_pred = [0, 1, 2, 3, 0, 1]
    m = classification_metrics(y_true, y_pred, num_classes=4)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0


def test_mitosis():
    m = mitosis_f1([10, 20], [10, 21], frame_tol=2)
    assert m["matched"] == 2
    assert m["f1"] == 1.0


def test_f1_at_iou():
    labels = np.zeros((4, 4), dtype=int)
    labels[0:2, 0:2] = 1
    m = f1_at_iou(labels, labels)
    assert m["f1"] == 1.0
