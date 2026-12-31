"""Sweep boundary threshold / min area for boundary checkpoints on G4.

Caches semantic+boundary probabilities per checkpoint, then evaluates
instance F1 (IoU>=0.5 Hungarian, same as evaluate_boundary.py) for each
setting without re-running the model.
"""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

ROOT = os.path.expanduser("~/workspace/projects/muse-livecell-ai")
sys.path.insert(0, os.path.join(ROOT, "code"))
from src.unet import UNet

PREP = os.path.join(ROOT, "data_cache/prepared")
INST = os.path.join(ROOT, "data_cache/instances")
OUT = os.path.join(ROOT, "results/boundary_evaluation")
os.makedirs(OUT, exist_ok=True)


def probs_for(ckpt_path, files):
    cache = os.path.join(OUT, os.path.splitext(os.path.basename(ckpt_path))[0] + "_probs.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return [z[f] for f in files]
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = UNet(in_ch=1, out_ch=2, features=(32, 64, 128, 256))
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    out = {}
    with torch.no_grad():
        for fn in files:
            image = np.load(os.path.join(PREP, fn))["image"]
            x = F.pad(torch.from_numpy(image)[None, None], (0, 0, 4, 4))
            p = torch.sigmoid(model(x))[0, :, 4:-4, :].numpy().astype(np.float16)
            out[fn] = p
            print("prob", fn, flush=True)
    np.savez_compressed(cache, **out)
    return [out[f] for f in files]


def gt_data(files):
    data = []
    for fn in files:
        g = np.load(os.path.join(INST, fn)); masks = g["masks"] > 0
        areas = masks.reshape(len(masks), -1).sum(1)
        idx = [i for i, a in enumerate(areas) if a > 0]
        labels = np.zeros(masks.shape[1:], np.int32)
        for nid, i in enumerate(idx, 1):
            labels[masks[i]] = nid
        data.append((labels, np.array([areas[i] for i in idx], float)))
    return data


def score(probs, gts, bnd_thr, min_area, sem_thr=0.5):
    tp = fp = fn_ = merged = split = 0
    for p, (gt_labels, ga) in zip(probs, gts):
        sem, bnd = p[0].astype(np.float32), p[1].astype(np.float32)
        inst = (sem >= sem_thr) & (bnd < bnd_thr)
        raw, n = ndimage.label(inst, structure=np.ones((3, 3), int))
        sizes = ndimage.sum(inst, raw, range(1, n + 1)) if n else np.array([])
        keep = np.zeros(n + 1, int); nid = 0
        for i, s in enumerate(sizes, 1):
            if s >= min_area:
                nid += 1; keep[i] = nid
        labels = keep[raw]
        ng, npred = len(ga), nid
        both = (gt_labels > 0) & (labels > 0)
        cont = np.zeros((ng + 1, npred + 1), np.int64)
        np.add.at(cont, (gt_labels[both], labels[both]), 1)
        cont = cont[1:, 1:]
        pa = np.array([sizes[i - 1] for i in range(1, n + 1) if keep[i] > 0], float)
        # order pa by new id
        pa = np.zeros(nid)
        for i in range(1, n + 1):
            if keep[i]:
                pa[keep[i] - 1] = sizes[i - 1]
        iou = cont / (ga[:, None] + pa[None, :] - cont) if ng and npred else np.zeros((ng, npred))
        t = 0
        if ng and npred:
            r, c = linear_sum_assignment(-iou)
            t = int((iou[r, c] >= 0.5).sum())
        cover = cont / np.maximum(ga[:, None], 1) if ng and npred else np.zeros((ng, npred))
        merged += int(((cover >= 0.10).sum(0) >= 2).sum()) if npred else 0
        split += int(((cover >= 0.10).sum(1) >= 2).sum()) if ng else 0
        tp += t; fp += npred - t; fn_ += ng - t
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn_) if tp + fn_ else 0
    return dict(bnd_thr=bnd_thr, min_area=min_area, sem_thr=sem_thr, tp=tp, fp=fp, fn=fn_,
                merged=merged, split=split, precision=prec, recall=rec,
                f1=2 * prec * rec / (prec + rec) if prec + rec else 0)


if __name__ == "__main__":
    files = sorted(f for f in os.listdir(PREP) if f.endswith(".npz"))
    gts = gt_data(files)
    results = {}
    for ckpt in sys.argv[1:]:
        probs = probs_for(ckpt, files)
        rows = []
        for bnd_thr in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            for min_area in (30, 50, 80):
                r = score(probs, gts, bnd_thr, min_area)
                rows.append(r)
                print(os.path.basename(ckpt), r, flush=True)
        results[os.path.basename(ckpt)] = rows
    with open(os.path.join(OUT, "threshold_sweep.json"), "w") as f:
        json.dump(results, f, indent=2)
    for name, rows in results.items():
        print(name, "best:", max(rows, key=lambda r: r["f1"]))
