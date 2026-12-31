"""Dataset loaders for DSB2018, LIVECell, and CTC."""
import os
import random
import numpy as np


def list_dsb2018(data_dir):
    cases = []
    if not os.path.isdir(data_dir):
        return cases
    for d in sorted(os.listdir(data_dir)):
        if os.path.isdir(os.path.join(data_dir, d)):
            cases.append(d)
    return cases


def split_list(items, seed=42):
    rng = random.Random(seed)
    items = items[:]
    rng.shuffle(items)
    n = len(items)
    train = items[: int(n * 0.8)]
    val = items[int(n * 0.8): int(n * 0.9)]
    test = items[int(n * 0.9):]
    return train, val, test


def merge_masks(mask_dir):
    """Merge per-nucleus masks in a folder into one binary mask."""
    from PIL import Image
    import glob
    files = sorted(glob.glob(os.path.join(mask_dir, "*.png")))
    if not files:
        return None
    first = np.array(Image.open(files[0]))
    merged = np.zeros_like(first, dtype=bool)
    for f in files:
        m = np.array(Image.open(f)) > 0
        merged = np.logical_or(merged, m)
    return merged.astype(np.float32)


def list_livecell(data_dir, cell_type="MCF7"):
    """LIVECell layout: data_dir/<cell_type>/images/*.tif, annotations in .json or .tif
    This starter supports a simple layout: images in data_dir, masks in data_dir_masks.
    Return list of image paths.
    """
    import glob
    patterns = [
        os.path.join(data_dir, cell_type, "*.tif"),
        os.path.join(data_dir, cell_type, "*.png"),
        os.path.join(data_dir, "*.tif"),
        os.path.join(data_dir, "*.png"),
    ]
    files = []
    for p in patterns:
        files.extend(sorted(glob.glob(p)))
    return files


def list_ctc_frames(data_dir):
    """CTC sequence layout: data_dir/t000.tif, t001.tif, ... Return sorted list."""
    import glob
    files = sorted(glob.glob(os.path.join(data_dir, "*.tif")))
    if not files:
        files = sorted(glob.glob(os.path.join(data_dir, "*.png")))
    return files
