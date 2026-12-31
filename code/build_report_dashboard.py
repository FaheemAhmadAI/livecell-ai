"""Build FINAL_REPORT.md, population.csv and dashboard.html from run outputs."""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.expanduser("~/workspace/projects/muse-livecell-ai")
RES = os.path.join(ROOT, "results/predicted_mask_tracking")
rows = list(csv.DictReader(open(os.path.join(RES, "per_frame.csv"))))
for r in rows:
    for k, v in r.items():
        try: r[k] = float(v)
        except ValueError: pass
s = json.load(open(os.path.join(RES, "summary.json")))
it, ps, gs, v4 = s["instance_totals"], s["predicted_tracking"], s["ground_truth_tracking_recomputed"], s["v4_frozen_reference"]

# population analysis
h = np.array([r["time_hours"] for r in rows])
gt_n = np.array([r["gt_detections"] for r in rows]); pr_n = np.array([r["pred_detections"] for r in rows])
gt_c = np.array([r["gt_confluence_pct"] for r in rows]); pr_c = np.array([r["pred_confluence_pct"] for r in rows])
def growth(x):
    return dict(start=float(x[0]), end=float(x[-1]), fold=float(x[-1] / x[0]),
                doubling_hours=float(88 * np.log(2) / np.log(x[-1] / x[0])) if x[-1] > x[0] else None)
pop = dict(gt_count=growth(gt_n), pred_count=growth(pr_n),
           gt_confluence=growth(gt_c), pred_confluence=growth(pr_c),
           count_mae=float(np.abs(gt_n - pr_n).mean()),
           count_mape_pct=float((np.abs(gt_n - pr_n) / gt_n).mean() * 100))
json.dump(pop, open(os.path.join(RES, "population.json"), "w"), indent=2)

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(h, gt_n, "o-", label="Ground truth"); ax[0].plot(h, pr_n, "s-", label="Predicted")
ax[0].set(xlabel="Hours", ylabel="Cells per frame", title="Cell count"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(h, gt_c, "o-", label="Ground truth"); ax[1].plot(h, pr_c, "s-", label="Predicted")
ax[1].set(xlabel="Hours", ylabel="Confluence %", title="Confluence"); ax[1].legend(); ax[1].grid(alpha=.3)
ax[2].plot(h, [r["f1"] for r in rows], "o-", label="Instance F1")
ax[2].plot(h, [r["semantic_dice"] for r in rows], "s-", label="Semantic Dice")
ax[2].set(xlabel="Hours", ylabel="Score", title="Segmentation quality", ylim=(0, 1.02)); ax[2].legend(); ax[2].grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(RES, "population_curves.png"), dpi=150); plt.close(fig)

# audit figure: first / middle / last frame, image + GT + predicted labels
labels = np.load(os.path.join(RES, "predicted_label_maps.npz"))
files = sorted(labels.files)
fig, ax = plt.subplots(3, 3, figsize=(12, 9))
for row, fi in enumerate([0, 11, 22]):
    fn = files[fi]
    d = np.load(os.path.join(ROOT, "data_cache/prepared", fn))
    ax[row, 0].imshow(d["image"], cmap="gray"); ax[row, 0].set_title(f"{fi*4}h image")
    ax[row, 1].imshow(d["mask"], cmap="gray"); ax[row, 1].set_title(f"{fi*4}h ground truth")
    lab = labels[fn].astype(float); lab[lab == 0] = np.nan
    ax[row, 2].imshow(d["image"], cmap="gray"); ax[row, 2].imshow(lab, cmap="tab20", alpha=.65)
    ax[row, 2].set_title(f"{fi*4}h predicted instances")
    for a in ax[row]: a.axis("off")
fig.tight_layout(); fig.savefig(os.path.join(RES, "audit_frames.png"), dpi=150); plt.close(fig)

def trow(name, a, b, c):
    f = lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)
    return f"| {name} | {f(a)} | {f(b)} | {f(c)} |"

report = f"""# LiveCell AI - Final Project Report (Muse takeover)

Date: 13 December 2026
Sequence: MCF7 G4, field 1, suffix 2, 23 frames, 0-88 hours, 4-hour interval.
Checkpoint: mcf7_best_seg.pth, epoch 19, best validation Dice {0.9231759:.7f},
U-Net (32, 64, 128, 256), 7,762,465 parameters, strict loading passed.
Input padded 520 to 528 rows and cropped back. Threshold 0.5.
Instances: 8-connected components, minimum area 50 px (ground-truth cell area
median 276 px, 1st percentile 88 px, so this removes speckle only).
Tracking: frozen V4 logic unchanged. No watershed, no reconnection, no V5.

## What is proven

| Stage | Result |
|---|---|
| DSB2018 nuclei, Otsu baseline | Dice 0.7339, IoU 0.6659 (n=67) |
| DSB2018 nuclei, U-Net | Test Dice 0.8913, IoU 0.8179 (n=67) |
| MCF7 semantic segmentation, held-out test | Dice 0.9345, IoU 0.8796 (n=184) |
| MCF7 data prepared | 469 train / 82 val / 184 test |
| Predicted-mask run, semantic Dice on sequence | {s['mean_semantic_dice']:.4f} mean over 23 frames |
| Predicted-mask run, semantic IoU on sequence | {s['mean_semantic_iou']:.4f} |
| Instance matching IoU >= 0.5 | TP {it['tp']}, FP {it['fp']}, FN {it['fn']} |
| Instance precision / recall / F1 | {it['precision']:.4f} / {it['recall']:.4f} / {it['f1']:.4f} |
| Merged components (cover >=10% of 2+ GT cells) | {it['merged']} total over 23 frames |
| Split ground-truth cells | {it['split']} total over 23 frames |

## Tracking: predicted masks vs frozen V4 (annotation masks)

| Metric | Predicted masks | V4 frozen | GT recomputed here |
|---|---:|---:|---:|
{trow('Detections', ps['detections'], v4['detections'], gs['detections'])}
{trow('Tracks', ps['tracks'], v4['tracks'], gs['tracks'])}
{trow('Links', ps['links'], v4['links'], gs['links'])}
{trow('Mean observations/track', ps['mean_obs'], v4['mean_obs'], gs['mean_obs'])}
{trow('Median observations/track', ps['median_obs'], v4['median_obs'], gs['median_obs'])}
{trow('Singletons', ps['singletons'], v4['singletons'], gs['singletons'])}
{trow('Tracks >= 5 obs', ps['ge5'], v4['ge5'], gs['ge5'])}
{trow('Tracks >= 10 obs', ps['ge10'], v4['ge10'], gs['ge10'])}
{trow('Tracks >= 15 obs', ps['ge15'], v4['ge15'], gs['ge15'])}
{trow('Longest track', ps['longest'], v4['longest'], gs['longest'])}
{trow('Mean link distance px', ps['mean_link_distance'], v4['mean_link_distance'], gs['mean_link_distance'])}
{trow('Mean matching cost', ps['mean_matching_cost'], v4['mean_matching_cost'], gs['mean_matching_cost'])}

## Population analysis

- Ground-truth count: {pop['gt_count']['start']:.0f} to {pop['gt_count']['end']:.0f} cells
  ({pop['gt_count']['fold']:.2f}x in 88 h, apparent doubling time {pop['gt_count']['doubling_hours']:.1f} h).
- Predicted component count: {pop['pred_count']['start']:.0f} to {pop['pred_count']['end']:.0f}.
  This is not a cell count. Components are merged colonies, and they merge
  further as confluence rises, so the component count falls while cells grow.
- Count error: MAE {pop['count_mae']:.1f} cells/frame, MAPE {pop['count_mape_pct']:.1f}%.
- Confluence ground truth {pop['gt_confluence']['start']:.1f}% to {pop['gt_confluence']['end']:.1f}%;
  predicted {pop['pred_confluence']['start']:.1f}% to {pop['pred_confluence']['end']:.1f}%.

Apparent doubling time from counts in one field is not a pure division rate:
cells enter and leave the field, and annotation count changes between frames.

## Instance separation attempt: watershed

Distance-transform watershed (9 settings swept on frames 0/11/22, best
min_distance=7, threshold_abs=2) was run on the same predicted masks:
instance F1 0.0721 (TP 317, FP 802, FN 7359), 1,119 detections, 286 tracks.
Better than connected components (F1 0.0482) and still far from individual
cells: about 50 predicted objects per frame against 96-920 annotated cells.
The predicted mask is a near-solid colony sheet, so distance peaks do not
mark individual cells. Classical separation cannot fix this.

## Verdict

Semantic segmentation is proven. Colony-level tracking and confluence
measurement work end to end. Individual-cell tracking from predicted masks
does not work yet, because the model was trained semantic-only and MCF7
cells touch. The fix is instance-aware training (semantic + boundary or
flow head) on the MCF7 instance masks in Colab, then re-running this exact
evaluation. code/train_instance_boundary.py is ready for that run.
Tracker tuning, V5 and reconnection cannot fix merged detections.

## Honest limits

- This sequence is from the training split. Segmentation scores on it are not
  held-out evidence. The held-out MCF7 test result is Dice 0.9345 (n=184).
- Connected components cannot separate touching cells. The merged-component
  count is the measured size of that gap; instance separation (watershed on a
  distance transform, or a boundary/instance model) is the next real step,
  not tracker tuning.
- No lineage ground truth exists, so identity accuracy and TRA are unmeasured.
  V4/V5/V6 conclusions stand: V4 frozen, V5 not adopted, V6 reconnection closed.
- Division: 10 candidate parent events, none confirmed. No mitosis F1.
- Cell-cycle phase (G1/S/G2/M): not trained. No phase labels in current data.
  A classifier trained on invented proxy labels would be fake, so it is left
  as a defined module with a data requirement, not a result.
- Drug response: no treatment-labelled before/after data. Not claimed.
- Research prototype only. Not a medical diagnostic tool.

## Files

- code/predicted_mask_tracking.py - this run, reproducible
- code/build_report_dashboard.py - report, curves, audit figure, dashboard
- results/predicted_mask_tracking/per_frame.csv
- results/predicted_mask_tracking/predicted_tracks.csv
- results/predicted_mask_tracking/predicted_links.csv
- results/predicted_mask_tracking/predicted_label_maps.npz
- results/predicted_mask_tracking/summary.json, population.json
- results/predicted_mask_tracking/population_curves.png, audit_frames.png
- dashboard.html - open in any browser, no server needed
"""
open(os.path.join(ROOT, "FINAL_REPORT.md"), "w").write(report)

cards = "".join(f"<div class='card'><div class='v'>{v}</div><div class='l'>{k}</div></div>" for k, v in [
    ("Held-out MCF7 Dice (n=184)", "0.9345"), ("Sequence semantic Dice", f"{s['mean_semantic_dice']:.4f}"),
    ("Instance F1", f"{it['f1']:.4f}"), ("Instance precision", f"{it['precision']:.4f}"),
    ("Instance recall", f"{it['recall']:.4f}"), ("Predicted tracks", ps["tracks"]),
    ("V4 tracks (annotation)", v4["tracks"]), ("Predicted links", ps["links"]),
    ("Count MAPE", f"{pop['count_mape_pct']:.1f}%"), ("Merged components", it["merged"])])
trows = "".join(f"<tr><td>{int(r['time_hours'])}h</td><td>{int(r['gt_detections'])}</td>"
                f"<td>{int(r['pred_detections'])}</td><td>{r['semantic_dice']:.4f}</td>"
                f"<td>{r['f1']:.4f}</td><td>{int(r['merged_components'])}</td>"
                f"<td>{r['pred_confluence_pct']:.1f}%</td></tr>" for r in rows)
html = f"""<!doctype html><meta charset="utf-8"><title>LiveCell AI dashboard</title>
<style>body{{font-family:system-ui,sans-serif;margin:2rem;background:#0f1420;color:#e8ecf4}}
.cards{{display:flex;flex-wrap:wrap;gap:1rem}}.card{{background:#1a2233;border-radius:12px;padding:1rem 1.4rem}}
.v{{font-size:1.8rem;font-weight:700}}.l{{opacity:.75}}table{{border-collapse:collapse;margin-top:1rem}}
td,th{{border:1px solid #334;padding:.4rem .8rem;text-align:right}}img{{max-width:100%;border-radius:12px;margin-top:1rem}}
.note{{opacity:.8;max-width:60rem}}</style>
<h1>LiveCell AI - MCF7 predicted-mask tracking</h1>
<p class="note">G4 field 1 suffix 2, 23 frames, 0-88 h. U-Net epoch 19, threshold 0.5,
connected components, frozen V4 tracking. Sequence is from the training split;
held-out test Dice 0.9345 (n=184) is the generalisation number.
Cell-cycle phase and drug response are not measured - no labels, no treatment data.</p>
<div class="cards">{cards}</div>
<img src="results/predicted_mask_tracking/population_curves.png">
<img src="results/predicted_mask_tracking/audit_frames.png">
<table><tr><th>Time</th><th>GT cells</th><th>Predicted</th><th>Dice</th><th>Instance F1</th><th>Merged</th><th>Confluence</th></tr>{trows}</table>
"""
open(os.path.join(ROOT, "dashboard.html"), "w").write(html)
print("report, dashboard, curves, audit written")
print(json.dumps(pop, indent=2))
