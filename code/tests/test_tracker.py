"""Test tracker: same cell in next frame keeps same ID, new cell gets new ID."""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from tracker import Tracker


def test_tracker_same_cell():
    t = Tracker(max_distance=20, max_gap=3)
    labels1 = np.zeros((20, 20), dtype=int)
    labels1[5:8, 5:8] = 1
    m1 = t.update(labels1, 0)
    assert len(m1) == 1
    tid1 = list(m1.keys())[0]
    labels2 = np.zeros((20, 20), dtype=int)
    labels2[6:9, 6:9] = 1
    m2 = t.update(labels2, 1)
    assert tid1 in m2, "Same cell should keep same track ID"


def test_tracker_new_cell():
    t = Tracker(max_distance=20, max_gap=3)
    labels1 = np.zeros((20, 20), dtype=int)
    labels1[2:4, 2:4] = 1
    t.update(labels1, 0)
    labels2 = np.zeros((20, 20), dtype=int)
    labels2[2:4, 2:4] = 1
    labels2[15:17, 15:17] = 2
    m2 = t.update(labels2, 1)
    assert len(m2) == 2
