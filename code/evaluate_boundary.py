"""Evaluate a semantic+boundary checkpoint on the frozen G4 sequence.

Instances = connected components of (semantic >= 0.5) & (boundary < 0.5),
minimum area 50 px, then unchanged frozen V4 tracking. Same instance
matching (IoU >= 0.5, Hungarian) as predicted_mask_tracking.py, so the
instance F1 is directly comparable with the connected-components baseline
F1 0.0482 and the watershed F1 0.072.

Usage:
  python code/evaluate_boundary.py [checkpoint ...]
Default checkpoints: data_cache/mcf7_instance_boundary.pth and
data_cache/mcf7_instance_boundary_last.pth (whichever exist). Both are
evaluated because training selects "best" by validation semantic Dice
only, which does not measure boundary quality; the last epoch may
separate instances better even if its semantic Dice is slightly lower.
Results go to results/boundary_evaluation/<checkpoint-stem>/.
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
from predicted_mask_tracking import features_from_labels, track, track_stats

PREP = os.path.join(ROOT, "data_cache/prepared")
INST = os.path.join(ROOT, "data_cache/instances")
MIN_AREA = 50


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = UNet(in_ch=1, out_ch=2, features=(32, 64, 128, 256))
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    meta = {k: ck[k] for k in ("epoch", "best_val_dice", "val_semantic_dice")
            if k in ck}
    print(path, meta, flush=True)
    return model, meta


@torch.no_grad()
def predict(model, image):
    x = torch.from_numpy(image)[None, None]
    x = F.pad(x, (0, 0, 4, 4))  # 520 -> 528, divisible by 16
    prob = torch.sigmoid(model(x))[0, :, 4:-4, :].numpy()
    return prob[0], prob[1]  # semantic, boundary


def evaluate_checkpoint(path):
    model, meta = load_model(path)
    files = sorted(f for f in os.listdir(PREP) if f.endswith(".npz"))
    assert len(files) == 23, files
    per_frame, pred_frames, label_maps = [], [], {}
    tot = dict(tp=0, fp=0, fn=0, merged=0, split=0)
    for fi, fn in enumerate(files):
        hours = fi * 4.0
        d = np.load(os.path.join(PREP, fn))
        image, gt_sem = d["image"], d["mask"] > 0.5
        sem_p, bnd_p = predict(model, image)
        pred_sem = sem_p >= 0.5
        inst_mask = pred_sem & (bnd_p < 0.5)
        raw_labels, raw_n = ndimage.label(inst_mask, structure=np.ones((3, 3), int))
        sizes = (ndimage.sum(inst_mask, raw_labels, range(1, raw_n + 1))
                 if raw_n else np.array([]))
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
        gt_labels = np.zeros(gt_sem.shape, np.int32)
        for new_id, i in enumerate(gt_idx, start=1):
            gt_labels[masks[i]] = new_id

        inter = int((pred_sem & gt_sem).sum())
        dice = (2 * inter / (int(pred_sem.sum()) + int(gt_sem.sum()))
                if pred_sem.sum() + gt_sem.sum() else 1.0)
        ng, npred = len(gt_idx), nid
        both = (gt_labels > 0) & (labels > 0)
        cont = np.zeros((ng + 1, npred + 1), np.int64)
        np.add.at(cont, (gt_labels[both], labels[both]), 1)
        cont = cont[1:, 1:]
        ga = np.array([gt_areas[i] for i in gt_idx], float)
        pa = np.array([d_["area"] for d_ in pred_dets], float)
        iou_mat = (cont / (ga[:, None] + pa[None, :] - cont)
                   if ng and npred else np.zeros((ng, npred)))
        tp = 0
        if ng and npred:
            r, c = linear_sum_assignment(-iou_mat)
            tp = int((iou_mat[r, c] >= 0.5).sum())
        fp, fn_ = npred - tp, ng - tp
        cover = cont / np.maximum(ga[:, None], 1) if ng and npred else np.zeros((ng, npred))
        merged = int(((cover >= 0.10).sum(0) >= 2).sum()) if npred else 0
        split = int(((cover >= 0.10).sum(1) >= 2).sum()) if ng else 0
        tot["tp"] += tp; tot["fp"] += fp; tot["fn"] += fn_
        tot["merged"] += merged; tot["split"] += split
        prec = tp / npred if npred else 0; rec = tp / ng if ng else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        per_frame.append(dict(frame=fi, time_hours=hours, filename=fn,
                              gt_detections=ng, pred_detections=npred,
                              semantic_dice=dice, tp=tp, fp=fp, fn=fn_,
                              precision=prec, recall=rec, f1=f1,
                              merged_components=merged, split_gt=split,
                              boundary_px_pct=100 * float((bnd_p >= 0.5).mean())))
        pred_frames.append(pred_dets)
        print(f"frame {fi+1:02d}/23 gt={ng} pred={npred} dice={dice:.4f} "
              f"tp={tp} fp={fp} fn={fn_} f1={f1:.4f} merged={merged} split={split}",
              flush=True)

    tracks, records, links = track(pred_frames)
    prec = tot["tp"] / (tot["tp"] + tot["fp"]); rec = tot["tp"] / (tot["tp"] + tot["fn"])
    summary = dict(
        checkpoint=os.path.basename(path), checkpoint_meta=meta,
        sequence="G4 field 1 suffix 2, 23 frames, 0-88h, 4h interval (train split)",
        method="instances = connected components of (semantic>=0.5) & (boundary<0.5), min area 50px, frozen V4 tracking",
        mean_semantic_dice=float(np.mean([r["semantic_dice"] for r in per_frame])),
        instance_totals={**tot, "precision": prec, "recall": rec,
                         "f1": 2 * prec * rec / (prec + rec)},
        tracking=track_stats(tracks, links, sum(len(f) for f in pred_frames)),
        baselines=dict(connected_components_f1=0.0482, watershed_f1=0.072),
        limits=["Sequence is from the training split, not a held-out test.",
                "Best checkpoint is selected by validation semantic Dice only; boundary quality is not part of that selection, so best and last are both reported.",
                "No lineage ground truth, so track identity accuracy is not measured."])
    stem = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(ROOT, "results/boundary_evaluation", stem)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "per_frame.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_frame[0])); w.writeheader()
        w.writerows(per_frame)
    for name, rows in [("tracks.csv", records), ("links.csv", links)]:
        with open(os.path.join(out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
            w.writerows(rows)
    np.savez_compressed(os.path.join(out, "label_maps.npz"), **label_maps)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    paths = sys.argv[1:] or [
        os.path.join(ROOT, "data_cache", n) for n in
        ("mcf7_instance_boundary.pth", "mcf7_instance_boundary_last.pth")]
    paths = [p for p in paths if os.path.exists(p)]
    if not paths:
        sys.exit("no boundary checkpoint found; download it to data_cache/ first")
    for p in paths:
        evaluate_checkpoint(p)
