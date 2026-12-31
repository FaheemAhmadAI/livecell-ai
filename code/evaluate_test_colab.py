"""Held-out MCF7 test evaluation in Colab.

Reads prepared test images from original LiveCell AI folder (read-only),
downloads LIVECell COCO test annotations from the public S3 bucket,
rasterises MCF7 instance polygons, evaluates boundary v3 last and the
semantic connected-components baseline. Writes results only to
Muse LiveCell AI/results/test_evaluation/.
"""
import csv, json, os, sys, urllib.request
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

ROOT = "/content/drive/MyDrive/LiveCell AI"
MUSE = "/content/drive/MyDrive/Muse LiveCell AI"
PREP_TEST = os.path.join(ROOT, "data/MCF7_prepared/test")
OUT = os.path.join(MUSE, "results/test_evaluation")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.unet import UNet

ANN_URL = ("http://livecell-dataset.s3.eu-central-1.amazonaws.com/"
           "LIVECell_dataset_2021/annotations/LIVECell/livecell_coco_test.json")
ANN_PATH = "/content/livecell_coco_test.json"


def load_annotations():
    if not os.path.exists(ANN_PATH):
        print("downloading test annotations", flush=True)
        urllib.request.urlretrieve(ANN_URL, ANN_PATH)
    with open(ANN_PATH) as f:
        coco = json.load(f)
    by_name = {}
    anns = {}
    for a in coco["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    for im in coco["images"]:
        name = os.path.splitext(os.path.basename(im["file_name"]))[0]
        if name.startswith("MCF7"):
            by_name[name] = (im, anns.get(im["id"], []))
    print(f"MCF7 test annotations: {len(by_name)} images", flush=True)
    return by_name


def gt_instances(anns, shape):
    masks = []
    for a in anns:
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


def instances_from_mask(mask, min_area):
    raw, n = ndimage.label(mask, structure=np.ones((3, 3), int))
    sizes = ndimage.sum(mask, raw, range(1, n + 1)) if n else np.array([])
    keep = np.zeros(n + 1, int); nid = 0
    for i, s in enumerate(sizes, 1):
        if s >= min_area:
            nid += 1; keep[i] = nid
    return keep[raw], nid


def score_frame(labels, npred, masks):
    ng = len(masks)
    gt_labels = np.zeros(labels.shape, np.int32)
    ga = []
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
    cover = cont / np.maximum(ga[:, None], 1) if ng and npred else np.zeros((ng, npred))
    merged = int(((cover >= 0.10).sum(0) >= 2).sum()) if npred else 0
    split = int(((cover >= 0.10).sum(1) >= 2).sum()) if ng else 0
    return tp, npred - tp, ng - tp, merged, split


def load_model(path, out_ch):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = UNet(in_ch=1, out_ch=out_ch, features=(32, 64, 128, 256))
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    return model


@torch.no_grad()
def predict(model, image, device):
    x = torch.from_numpy(image)[None, None].to(device)
    x = F.pad(x, (0, 0, 4, 4))
    return torch.sigmoid(model(x))[0, :, 4:-4, :].cpu().numpy()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)
    by_name = load_annotations()
    files = sorted(f for f in os.listdir(PREP_TEST) if f.endswith(".npz"))
    print(f"prepared test files: {len(files)}", flush=True)
    boundary = load_model(os.path.join(MUSE, "checkpoints/mcf7_instance_boundary_v3_last.pth"), 2).to(device)
    semantic = load_model(os.path.join(ROOT, "checkpoints/mcf7_best_seg.pth"), 1).to(device)
    rows = []
    tot = {k: dict(tp=0, fp=0, fn=0, merged=0, split=0, dice=[]) for k in ("boundary_v3", "semantic_cc")}
    matched = 0
    for i, fn in enumerate(files):
        name = os.path.splitext(fn)[0]
        if name not in by_name:
            continue
        matched += 1
        d = np.load(os.path.join(PREP_TEST, fn))
        image, gt_sem = d["image"], d["mask"] > 0.5
        masks = gt_instances(by_name[name][1], gt_sem.shape)
        # boundary v3
        p = predict(boundary, image, device)
        pred_sem = p[0] >= 0.5
        labels, npred = instances_from_mask(pred_sem & (p[1] < 0.4), 80)
        tp, fp, fn_, merged, split = score_frame(labels, npred, masks)
        dice = 2 * (pred_sem & gt_sem).sum() / max(pred_sem.sum() + gt_sem.sum(), 1)
        t = tot["boundary_v3"]
        t["tp"] += tp; t["fp"] += fp; t["fn"] += fn_; t["merged"] += merged; t["split"] += split; t["dice"].append(float(dice))
        # semantic baseline
        ps = predict(semantic, image, device)[0] >= 0.5
        labels2, npred2 = instances_from_mask(ps, 50)
        tp2, fp2, fn2, merged2, split2 = score_frame(labels2, npred2, masks)
        dice2 = 2 * (ps & gt_sem).sum() / max(ps.sum() + gt_sem.sum(), 1)
        t2 = tot["semantic_cc"]
        t2["tp"] += tp2; t2["fp"] += fp2; t2["fn"] += fn2; t2["merged"] += merged2; t2["split"] += split2; t2["dice"].append(float(dice2))
        rows.append(dict(filename=fn, gt=len(masks), boundary_pred=npred, boundary_tp=tp,
                         boundary_f1=(2 * tp / (2 * tp + fp + fn_) if tp else 0),
                         semantic_pred=npred2, semantic_tp=tp2,
                         confluence_pct=100 * float(gt_sem.mean())))
        if (i + 1) % 20 == 0:
            print(f"{i+1}/{len(files)} matched={matched}", flush=True)
    summary = dict(matched_images=matched, prepared_test_files=len(files))
    for k, t in tot.items():
        prec = t["tp"] / max(t["tp"] + t["fp"], 1)
        rec = t["tp"] / max(t["tp"] + t["fn"], 1)
        summary[k] = dict(tp=t["tp"], fp=t["fp"], fn=t["fn"], merged=t["merged"], split=t["split"],
                          precision=prec, recall=rec,
                          f1=2 * prec * rec / max(prec + rec, 1e-9),
                          mean_semantic_dice=float(np.mean(t["dice"])) if t["dice"] else 0)
    print(json.dumps(summary, indent=2), flush=True)
    with open(os.path.join(OUT, "test_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(OUT, "test_per_frame.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("saved to", OUT, flush=True)


if __name__ == "__main__":
    main()
