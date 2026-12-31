"""LiveCell AI - predicted-mask tracking (Muse takeover run).

Same G4 field 1 suffix 2 sequence as frozen V4, but detections come from the
U-Net checkpoint (epoch 19, best val Dice 0.9231759) instead of annotation
masks. Tracking logic and parameters are unchanged from V4:
MAX_DISTANCE=25, MAX_AREA_RATIO=3, MAX_MATCH_COST=0.70, UNMATCHED_COST=0.35,
cost = 0.45*distance + 0.25*area + 0.30*(1-bbox IoU), augmented Hungarian.
No watershed, no reconnection, no V5 motion/mask cost.
"""
import csv, json, os, sys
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
CKPT = os.path.join(ROOT, "data_cache/mcf7_best_seg.pth")
OUT = os.path.join(ROOT, "results/predicted_mask_tracking")
os.makedirs(OUT, exist_ok=True)

THRESHOLD = 0.5
MIN_AREA = 50  # px; far below a real MCF7 cell, removes speckle only
MAX_DISTANCE, MAX_AREA_RATIO, MAX_MATCH_COST = 25.0, 3.0, 0.70
UNMATCHED_COST = MAX_MATCH_COST / 2


def load_model():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = UNet(in_ch=1, out_ch=1, features=(32, 64, 128, 256))
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    print(f"checkpoint epoch={ck['epoch']} best_val_dice={ck['best_val_dice']:.7f} "
          f"params={sum(p.numel() for p in model.parameters()):,}")
    return model


@torch.no_grad()
def predict(model, image):
    x = torch.from_numpy(image)[None, None]  # 1,1,520,704
    x = F.pad(x, (0, 0, 4, 4))               # 520 -> 528, divisible by 16
    prob = torch.sigmoid(model(x))[0, 0, 4:-4, :].numpy()
    return prob


def features_from_labels(labels, frame, hours, filename):
    dets = []
    objs = ndimage.find_objects(labels)
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        m = labels[sl] == i
        area = int(m.sum())
        if area == 0:
            continue
        ys, xs = np.where(m)
        dets.append(dict(frame=frame, time_hours=hours, filename=filename,
                         instance_id=i,
                         centroid_x=float(xs.mean() + sl[1].start),
                         centroid_y=float(ys.mean() + sl[0].start),
                         area=area,
                         x_min=int(xs.min() + sl[1].start), x_max=int(xs.max() + sl[1].start),
                         y_min=int(ys.min() + sl[0].start), y_max=int(ys.max() + sl[0].start)))
    return dets


def bbox_iou(a, b):
    xl, yt = max(a["x_min"], b["x_min"]), max(a["y_min"], b["y_min"])
    xr, yb = min(a["x_max"], b["x_max"]), min(a["y_max"], b["y_max"])
    inter = max(0, xr - xl + 1) * max(0, yb - yt + 1)
    aa = (a["x_max"] - a["x_min"] + 1) * (a["y_max"] - a["y_min"] + 1)
    ab = (b["x_max"] - b["x_min"] + 1) * (b["y_max"] - b["y_min"] + 1)
    return inter / (aa + ab - inter) if aa + ab - inter > 0 else 0.0


def match_frames(previous, current):
    n, m = len(previous), len(current)
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    pair = np.full((n, m), 1e6); dist = np.zeros((n, m)); ratio = np.zeros((n, m)); iou = np.zeros((n, m))
    for i, a in enumerate(previous):
        for j, b in enumerate(current):
            d = np.hypot(a["centroid_x"] - b["centroid_x"], a["centroid_y"] - b["centroid_y"])
            r = b["area"] / max(a["area"], 1); ov = bbox_iou(a, b)
            dist[i, j], ratio[i, j], iou[i, j] = d, r, ov
            if d > MAX_DISTANCE or not (1 / MAX_AREA_RATIO <= r <= MAX_AREA_RATIO):
                continue
            pair[i, j] = (0.45 * d / MAX_DISTANCE
                          + 0.25 * min(abs(np.log(max(r, 1e-8))) / np.log(MAX_AREA_RATIO), 1.0)
                          + 0.30 * (1 - ov))
    size = n + m
    aug = np.full((size, size), 1e6)
    aug[:n, :m] = pair
    for i in range(n): aug[i, m + i] = UNMATCHED_COST
    for j in range(m): aug[n + j, j] = UNMATCHED_COST
    aug[n:, m:] = 0.0
    rows, cols = linear_sum_assignment(aug)
    matches, up, uc = [], set(range(n)), set(range(m))
    for r, c in zip(rows, cols):
        if r < n and c < m and pair[r, c] <= MAX_MATCH_COST:
            matches.append(dict(previous_index=int(r), current_index=int(c),
                                distance=float(dist[r, c]), area_ratio=float(ratio[r, c]),
                                bbox_iou=float(iou[r, c]), matching_cost=float(pair[r, c])))
            up.discard(r); uc.discard(c)
    return matches, sorted(up), sorted(uc)


def track(all_frames):
    next_id, tracks, records, links = 1, {}, [], []
    for det in all_frames[0]:
        det["track_id"] = next_id; tracks[next_id] = [det]; records.append(dict(det)); next_id += 1
    for fi in range(1, len(all_frames)):
        prev, curr = all_frames[fi - 1], all_frames[fi]
        matches, _, unmatched = match_frames(prev, curr)
        for mt in matches:
            p, c = prev[mt["previous_index"]], curr[mt["current_index"]]
            c["track_id"] = p["track_id"]; tracks[c["track_id"]].append(c); records.append(dict(c))
            links.append(dict(track_id=c["track_id"], from_frame=fi - 1, to_frame=fi,
                              from_time=p["time_hours"], to_time=c["time_hours"],
                              distance=mt["distance"], area_ratio=mt["area_ratio"],
                              bbox_iou=mt["bbox_iou"], matching_cost=mt["matching_cost"]))
        for j in unmatched:
            c = curr[j]; c["track_id"] = next_id; tracks[next_id] = [c]
            records.append(dict(c)); next_id += 1
    return tracks, records, links


def track_stats(tracks, links, detections):
    lens = np.array([len(v) for v in tracks.values()])
    return dict(detections=int(detections), tracks=int(len(tracks)), links=int(len(links)),
                mean_obs=float(lens.mean()), median_obs=float(np.median(lens)),
                singletons=int((lens == 1).sum()),
                ge5=int((lens >= 5).sum()), ge10=int((lens >= 10).sum()), ge15=int((lens >= 15).sum()),
                longest=int(lens.max()), complete_23=int((lens == 23).sum()),
                mean_link_distance=float(np.mean([l["distance"] for l in links])) if links else 0.0,
                mean_matching_cost=float(np.mean([l["matching_cost"] for l in links])) if links else 0.0)


def main():
    model = load_model()
    files = sorted(f for f in os.listdir(PREP) if f.endswith(".npz"))
    assert len(files) == 23, files
    per_frame, pred_frames, gt_frames, label_maps = [], [], [], {}
    tot = dict(tp=0, fp=0, fn=0, merged=0, split=0)
    for fi, fn in enumerate(files):
        hours = fi * 4.0
        d = np.load(os.path.join(PREP, fn)); image, gt_sem = d["image"], d["mask"] > 0.5
        prob = predict(model, image)
        pred_sem = prob >= THRESHOLD
        raw_labels, raw_n = ndimage.label(pred_sem, structure=np.ones((3, 3), int))
        sizes = ndimage.sum(pred_sem, raw_labels, range(1, raw_n + 1)) if raw_n else np.array([])
        keep = np.zeros(raw_n + 1, int); nid = 0
        for i, s in enumerate(sizes, start=1):
            if s >= MIN_AREA:
                nid += 1; keep[i] = nid
        labels = keep[raw_labels]
        label_maps[fn] = labels.astype(np.int32)
        pred_dets = features_from_labels(labels, fi, hours, fn)

        g = np.load(os.path.join(INST, fn)); masks = g["masks"] > 0
        gt_areas = masks.reshape(len(masks), -1).sum(1)
        gt_idx = [i for i, a in enumerate(gt_areas) if a > 0]
        # GT label map (later instances overwrite overlaps, as in a label image)
        gt_labels = np.zeros(gt_sem.shape, np.int32)
        for new_id, i in enumerate(gt_idx, start=1):
            gt_labels[masks[i]] = new_id
        gt_dets = features_from_labels(gt_labels, fi, hours, fn)

        inter = int((pred_sem & gt_sem).sum()); union = int((pred_sem | gt_sem).sum())
        dice = 2 * inter / (int(pred_sem.sum()) + int(gt_sem.sum())) if pred_sem.sum() + gt_sem.sum() else 1.0
        iou_sem = inter / union if union else 1.0

        # instance IoU matrix via contingency table
        ng, npred = len(gt_idx), nid
        both = (gt_labels > 0) & (labels > 0)
        cont = np.zeros((ng + 1, npred + 1), np.int64)
        np.add.at(cont, (gt_labels[both], labels[both]), 1)
        cont = cont[1:, 1:]
        ga = np.array([gt_areas[i] for i in gt_idx], float)
        pa = np.array([d_["area"] for d_ in pred_dets], float)
        iou_mat = cont / (ga[:, None] + pa[None, :] - cont) if ng and npred else np.zeros((ng, npred))
        tp = 0
        if ng and npred:
            r, c = linear_sum_assignment(-iou_mat)
            tp = int((iou_mat[r, c] >= 0.5).sum())
        fp, fn_ = npred - tp, ng - tp
        # merged: pred covering >=10% of >=2 GT cells; split: GT covered >=10% by >=2 preds
        cover = cont / np.maximum(ga[:, None], 1) if ng and npred else np.zeros((ng, npred))
        merged = int(((cover >= 0.10).sum(0) >= 2).sum()) if npred else 0
        split = int(((cover >= 0.10).sum(1) >= 2).sum()) if ng else 0
        tot["tp"] += tp; tot["fp"] += fp; tot["fn"] += fn_; tot["merged"] += merged; tot["split"] += split
        prec = tp / npred if npred else 0; rec = tp / ng if ng else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        per_frame.append(dict(frame=fi, time_hours=hours, filename=fn,
                              gt_detections=ng, pred_components_raw=int(raw_n),
                              pred_detections=npred, semantic_dice=dice, semantic_iou=iou_sem,
                              tp=tp, fp=fp, fn=fn_, precision=prec, recall=rec, f1=f1,
                              merged_components=merged, split_gt=split,
                              gt_confluence_pct=100 * float(gt_sem.mean()),
                              pred_confluence_pct=100 * float(pred_sem.mean()),
                              gt_mean_area=float(ga.mean()) if ng else 0,
                              pred_mean_area=float(pa.mean()) if npred else 0))
        pred_frames.append(pred_dets); gt_frames.append(gt_dets)
        print(f"frame {fi+1:02d}/23 {hours:4.0f}h gt={ng} pred={npred} dice={dice:.4f} "
              f"tp={tp} fp={fp} fn={fn_} f1={f1:.4f} merged={merged} split={split}", flush=True)

    pred_tracks, pred_records, pred_links = track(pred_frames)
    gt_tracks, gt_records, gt_links = track(gt_frames)
    ps = track_stats(pred_tracks, pred_links, sum(len(f) for f in pred_frames))
    gs = track_stats(gt_tracks, gt_links, sum(len(f) for f in gt_frames))
    prec = tot["tp"] / (tot["tp"] + tot["fp"]); rec = tot["tp"] / (tot["tp"] + tot["fn"])
    summary = dict(
        sequence="G4 field 1 suffix 2, 23 frames, 0-88h, 4h interval (train split)",
        checkpoint="mcf7_best_seg.pth epoch 19 best_val_dice 0.9231759",
        threshold=THRESHOLD, min_area_px=MIN_AREA, padding="520->528 centre pad 4px top/bottom, cropped back",
        mean_semantic_dice=float(np.mean([r["semantic_dice"] for r in per_frame])),
        mean_semantic_iou=float(np.mean([r["semantic_iou"] for r in per_frame])),
        instance_totals={**tot, "precision": prec, "recall": rec,
                         "f1": 2 * prec * rec / (prec + rec)},
        predicted_tracking=ps, ground_truth_tracking_recomputed=gs,
        v4_frozen_reference=dict(detections=7676, tracks=2297, links=5379, mean_obs=3.342,
                                 median_obs=2, singletons=841, ge5=488, ge10=152, ge15=39,
                                 longest=22, complete_23=0, mean_link_distance=7.176,
                                 mean_matching_cost=0.3677),
        limits=["Sequence is from the training split, so segmentation here is not a held-out test.",
                "Connected components cannot separate touching cells; merged count measures that gap.",
                "No lineage ground truth, so track identity accuracy / TRA is not measured.",
                "Division, cell-cycle phase and drug response are not measured by this run."])
    with open(os.path.join(OUT, "per_frame.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_frame[0])); w.writeheader(); w.writerows(per_frame)
    for name, rows in [("predicted_tracks.csv", pred_records), ("predicted_links.csv", pred_links)]:
        with open(os.path.join(OUT, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(os.path.join(OUT, "predicted_label_maps.npz"), **label_maps)
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
