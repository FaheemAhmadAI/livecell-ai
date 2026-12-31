"""Test dataset split and mask merging. No torch needed."""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from dataset import split_list


def test_split():
    items = list(range(100))
    train, val, test = split_list(items, seed=42)
    assert len(train) == 80
    assert len(val) == 10
    assert len(test) == 10
    assert len(set(train) | set(val) | set(test)) == 100
