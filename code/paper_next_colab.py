"""Paper next steps in Colab: confluence-binned analysis + Cellpose baseline.

Writes only to Muse LiveCell AI/results/.
"""
import csv, json, os, subprocess, sys, urllib.request
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

ROOT = "/content/drive/MyDrive/LiveCell AI"
MUSE = "/content/drive/MyDrive/Muse LiveCell AI"
PREP_TEST = os.path.join(ROOT, "data/MCF7_prepared/test")
OUT = os.path.join(MUSE, "results/paper_next")
os.makedirs(OUT, exist_ok=True)

# 1. Confluence-binned analysis from existing per-frame CSV
csv_path = os.path.join(MUSE, "results/test_evaluation/test_per_frame.csv")
rows = list(csv.DictReader(open(csv_path)))
bins = [(0, 20), (20, 40), (40, 60), (60, 100)]
conf = []
for lo, hi in bins:
    sel = [r for r in rows if lo <= float(r["confluence_pct"]) < hi]
    if sel:
        conf.append(dict(bin=f"{lo}-{hi}%", images=len(sel),
                         mean_boundary_f1=float(np.mean([float(r["boundary_f1"]) for r in sel])),
                         mean_gt_cells=float(np.mean([float(r["gt"]) for r in sel]))))
print("confluence bins:", json.dumps(conf, indent=2), flush=True)
json.dump(conf, open(os.path.join(OUT, "confluence_bins.json"), "w"), indent=2)

# 2. Cellpose baseline
try:
    import cellpose  # noqa
except ImportError:
    print("installing cellpose", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "cellpose==3.1.1.2"])

ANN_URL = ("http://livecell-dataset.s3.eu-central-1.amazonaws.com/"
           "LIVECell_dataset_2021/annotations/LIVECell/livecell_coco_test.json")
ANN_PATH = "/content/livecell_coco_test.json"
if not os.path.exists(ANN_PATH):
    urllib.request.urlretrieve(ANN_URL, ANN_PATH)
coco = json.load(open(ANN_PATH))
anns = {}
for a in coco["annotations"]:
    anns.setdefault(a["image_id"], []).append(a)
by_name = {}
for im in coco["images"]:
    name = os.path.splitext(os.path.basename(im["file_name"]))[0]
    if name.startswith("MCF7"):
        by_name[name] = anns.get(im["id"], [])


def gt_masks(ann_list, shape):
    masks = []
    for a in ann_list:
        seg = a.get("segmentation")
        if not seg or not isinstance(seg, list):
            continue
        m = Image.new("1", (shape[1], shape[0]), 0)
        d = ImageDraw.Draw(m)
        for poly in seg:
            if len(poly) >= 6:
                d.polygon([(poly[i], poly[i + 1]) for i in range(0, len(poly) - 1, 2)], fill=1)
        arr = np.array(m, bool)
        if arr.sum() > 0:
            masks.append(arr)
    return masks


def score(labels, masks):
    npred = int(labels.max()); ng = len(masks)
    gt_labels = np.zeros(labels.shape, np.int32); ga = []
    for i, m in enumerate(masks, 1):
        gt_labels[m] = i; ga.append(m.sum())
    ga = np.array(ga, float)
    both = (gt_labels > 0) & (labels > 0)
    cont = np.zeros((ng + 1, npred + 1), np.int64)
    np.add.at(cont, (gt_labels[both], labels[both]), 1)
    cont = cont[1:, 1:]
    pa = np.array([(labels == i).sum() for i in range(1, npred + 1)], float)
    iou = cont / (ga[:, None] + pa[None, :] - cont) if ng and npred else np.zeros((ng, npred))
    tp = 0
    if ng and npred:
        r, c = linear_sum_assignment(-iou)
        tp = int((iou[r, c] >= 0.5).sum())
    return tp, npred - tp, ng - tp


import torch
gpu = torch.cuda.is_available()
print("cellpose gpu:", gpu, flush=True)
from cellpose import models
model = models.CellposeModel(gpu=gpu, pretrained_model="cyto2")

files = sorted(f for f in os.listdir(PREP_TEST) if f.endswith(".npz"))
TP = FP = FN = done = 0
per = []
for i, fn in enumerate(files):
    name = os.path.splitext(fn)[0]
    if name not in by_name:
        continue
    d = np.load(os.path.join(PREP_TEST, fn))
    image = (d["image"] * 255).astype(np.uint8)
    masks_out, flows, styles = model.eval(image, diameter=25, channels=[0, 0])
    tp, fp, fn_ = score(masks_out, gt_masks(by_name[name], image.shape))
    TP += tp; FP += fp; FN += fn_; done += 1
    per.append(dict(filename=fn, tp=tp, fp=fp, fn=fn_))
    if done % 20 == 0:
        print(f"cellpose {done}/{len(files)}", flush=True)

prec = TP / max(TP + FP, 1); rec = TP / max(TP + FN, 1)
summary = dict(images=done, tp=TP, fp=FP, fn=FN, precision=prec, recall=rec,
               f1=2 * prec * rec / max(prec + rec, 1e-9), model="cellpose cyto2 diameter=25")
print(json.dumps(summary, indent=2), flush=True)
json.dump(summary, open(os.path.join(OUT, "cellpose_summary.json"), "w"), indent=2)
with open(os.path.join(OUT, "cellpose_per_frame.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(per[0])); w.writeheader(); w.writerows(per)
print("saved to", OUT, flush=True)
