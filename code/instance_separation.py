"""Watershed instance separation on predicted semantic masks.

Connected components merged touching MCF7 colonies into a handful of blobs.
This tests distance-transform watershed seeds, sweeps 9 settings on frames
0/11/22, then runs the best setting on all 23 frames + frozen V4 tracking.
"""
import csv, json, os, sys
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

ROOT = os.path.expanduser("~/workspace/projects/muse-livecell-ai")
sys.path.insert(0, os.path.join(ROOT, "code"))
from predicted_mask_tracking import features_from_labels, track, track_stats

OUT = os.path.join(ROOT, "results/instance_separation")
os.makedirs(OUT, exist_ok=True)
labels_npz = np.load(os.path.join(ROOT, "results/predicted_mask_tracking/predicted_label_maps.npz"))
FILES = sorted(labels_npz.files)


def separate(mask, min_distance, thr):
    dist = ndimage.distance_transform_edt(mask)
    coords = peak_local_max(dist, min_distance=min_distance, threshold_abs=thr,
                            labels=mask, exclude_border=False)
    seeds = np.zeros(mask.shape, bool); seeds[tuple(coords.T)] = True
    markers, _ = ndimage.label(seeds)
    return watershed(-dist, markers, mask=mask)


def evaluate(pred_labels, fn):
    g = np.load(os.path.join(ROOT, "data_cache/instances", fn))
    masks = g["masks"] > 0
    ga_all = masks.reshape(len(masks), -1).sum(1)
    gt_idx = [i for i, a in enumerate(ga_all) if a > 0]
    gt_labels = np.zeros(pred_labels.shape, np.int32)
    for nid, i in enumerate(gt_idx, start=1):
        gt_labels[masks[i]] = nid
    ng, npred = len(gt_idx), int(pred_labels.max())
    ga = np.array([ga_all[i] for i in gt_idx], float)
    pa = np.bincount(pred_labels.ravel(), minlength=npred + 1)[1:].astype(float)
    both = (gt_labels > 0) & (pred_labels > 0)
    cont = np.zeros((ng + 1, npred + 1), np.int64)
    np.add.at(cont, (gt_labels[both], pred_labels[both]), 1)
    cont = cont[1:, 1:]
    iou = cont / (ga[:, None] + pa[None, :] - cont)
    r, c = linear_sum_assignment(-iou)
    tp = int((iou[r, c] >= 0.5).sum())
    prec, rec = tp / max(npred, 1), tp / max(ng, 1)
    return dict(gt=ng, pred=npred, tp=tp, fp=npred - tp, fn=ng - tp,
                precision=prec, recall=rec,
                f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0)


def main():
    sweep = []
    for md in (5, 7, 9):
        for thr in (2.0, 3.0, 4.0):
            agg = dict(tp=0, fp=0, fn=0, pred=0, gt=0)
            for fi in (0, 11, 22):
                fn = FILES[fi]; mask = labels_npz[fn] > 0
                ev = evaluate(separate(mask, md, thr), fn)
                for k in agg: agg[k] += ev[k]
            prec = agg["tp"] / agg["pred"]; rec = agg["tp"] / agg["gt"]
            f1 = 2 * prec * rec / (prec + rec)
            sweep.append(dict(min_distance=md, threshold_abs=thr, **agg,
                              precision=prec, recall=rec, f1=f1))
            print(sweep[-1], flush=True)
    best = max(sweep, key=lambda x: x["f1"])
    print("BEST", best, flush=True)

    per_frame, frames, maps = [], [], {}
    tot = dict(tp=0, fp=0, fn=0)
    for fi, fn in enumerate(FILES):
        lab = separate(labels_npz[fn] > 0, best["min_distance"], best["threshold_abs"])
        # drop tiny fragments <50px, relabel
        sizes = np.bincount(lab.ravel()); keep = np.zeros(len(sizes), int); nid = 0
        for i in range(1, len(sizes)):
            if sizes[i] >= 50: nid += 1; keep[i] = nid
        lab = keep[lab]; maps[fn] = lab.astype(np.int32)
        ev = evaluate(lab, fn)
        for k in tot: tot[k] += ev[k]
        per_frame.append(dict(frame=fi, time_hours=fi * 4.0, filename=fn, **ev))
        frames.append(features_from_labels(lab, fi, fi * 4.0, fn))
        print(fi, ev, flush=True)
    tracks, records, links = track(frames)
    prec = tot["tp"] / (tot["tp"] + tot["fp"]); rec = tot["tp"] / (tot["tp"] + tot["fn"])
    summary = dict(method="distance-transform watershed on predicted semantic mask",
                   best_setting=best, sweep=sweep,
                   instance_totals={**tot, "precision": prec, "recall": rec,
                                    "f1": 2 * prec * rec / (prec + rec)},
                   tracking=track_stats(tracks, links, sum(len(f) for f in frames)))
    with open(os.path.join(OUT, "per_frame.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_frame[0])); w.writeheader(); w.writerows(per_frame)
    for name, rows in [("tracks.csv", records), ("links.csv", links)]:
        with open(os.path.join(OUT, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(os.path.join(OUT, "label_maps.npz"), **maps)
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print(json.dumps(summary["instance_totals"], indent=2))
    print(json.dumps(summary["tracking"], indent=2))


if __name__ == "__main__":
    main()
