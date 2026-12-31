# LiveCell AI - Final Project Report (Muse takeover)

Date: 13 December 2026
Sequence: MCF7 G4, field 1, suffix 2, 23 frames, 0-88 hours, 4-hour interval.
Checkpoint: mcf7_best_seg.pth, epoch 19, best validation Dice 0.9231759,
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
| Predicted-mask run, semantic Dice on sequence | 0.8804 mean over 23 frames |
| Predicted-mask run, semantic IoU on sequence | 0.7952 |
| Instance matching IoU >= 0.5 | TP 200, FP 420, FN 7476 |
| Instance precision / recall / F1 | 0.3226 / 0.0261 / 0.0482 |
| Merged components (cover >=10% of 2+ GT cells) | 454 total over 23 frames |
| Split ground-truth cells | 0 total over 23 frames |

## Tracking: predicted masks vs frozen V4 (annotation masks)

| Metric | Predicted masks | V4 frozen | GT recomputed here |
|---|---:|---:|---:|
| Detections | 620 | 7676 | 7674 |
| Tracks | 99 | 2297 | 2319 |
| Links | 521 | 5379 | 5355 |
| Mean observations/track | 6.263 | 3.342 | 3.309 |
| Median observations/track | 3.000 | 2 | 2.000 |
| Singletons | 30 | 841 | 868 |
| Tracks >= 5 obs | 42 | 488 | 494 |
| Tracks >= 10 obs | 26 | 152 | 153 |
| Tracks >= 15 obs | 13 | 39 | 33 |
| Longest track | 23 | 22 | 22 |
| Mean link distance px | 7.982 | 7.176 | 7.207 |
| Mean matching cost | 0.297 | 0.368 | 0.374 |

## Population analysis

- Ground-truth count: 159 to 653 cells
  (4.11x in 88 h, apparent doubling time 43.2 h).
- Predicted component count: 41 to 5.
  This is not a cell count. Components are merged colonies, and they merge
  further as confluence rises, so the component count falls while cells grow.
- Count error: MAE 306.8 cells/frame, MAPE 85.8%.
- Confluence ground truth 7.2% to 49.1%;
  predicted 6.9% to 76.6%.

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

## Boundary model update, 14 December 2026

Semantic+boundary U-Net fine-tuned from the semantic checkpoint on
256x256 crops in Colab T4, three runs (v1 10 epochs lr 5e-4, v2 20 epochs
lr 2e-4, v3 20 epochs lr 1e-4). Instances = connected components of
(semantic >= 0.5) and (boundary < threshold), frozen V4 tracking.
All checkpoints and results are in the Muse LiveCell AI Drive folder.

| Model | Setting | Instance F1 | Precision | Recall | Semantic Dice (G4) |
|---|---|---:|---:|---:|---:|
| Semantic + connected components | thr 0.5, min 50 | 0.0482 | 0.3226 | 0.0261 | 0.8804 |
| Semantic + watershed | best of 9 | 0.0721 | 0.2833 | 0.0413 | 0.8804 |
| Boundary v1 best (epoch 2) | bnd 0.5, min 50 | 0.1605 | 0.2544 | 0.1172 | 0.8752 |
| Boundary v1 last (epoch 10) | bnd 0.5, min 80 | 0.2792 | 0.3590 | 0.2284 | 0.5723 |
| Boundary v2 last (epoch 20) | bnd 0.4, min 80 | 0.3300 | 0.4220 | 0.2710 | 0.8884 |
| Boundary v3 best (epoch 15) | bnd 0.4, min 80 | 0.3431 | 0.4514 | 0.2767 | - |
| Boundary v3 last (epoch 20) | bnd 0.4, min 80 | 0.3486 | 0.4404 | 0.2884 | 0.8830 |

V3 last tracking: 5,027 detections, 1,766 tracks, 3,261 links,
mean observations per track 2.85, median 2, singletons 743,
tracks >=5 obs 319, >=10 obs 66, longest 21.
TP 2,214, FP 2,813, FN 5,462, merged 1,378, split 224.

Verdict update: instance separation improved about 7.2x over connected
components, but recall 0.288 means most cells are still missed or merged
in dense frames. Individual-cell tracking is improved, not solved.
Held-out test evaluation on all 184 MCF7 test images and the Cellpose
baseline are now done; see the sections below.
Cell-cycle phase and drug response remain unmeasured: no labels and no
treatment data. They are defined modules, not results.

## Held-out test evaluation, 14 December 2026

All 184 MCF7 test images, instance matching IoU >= 0.5, annotations from
public LIVECell COCO test set. Total annotated test cells in matched
images: 96,914.

| Model | TP | FP | FN | Precision | Recall | Instance F1 | Semantic Dice |
|---|---:|---:|---:|---:|---:|---:|---:|
| Boundary v3 last, bnd 0.4, min 80 | 25,184 | 29,774 | 71,730 | 0.4582 | 0.2599 | 0.3316 | 0.9217 |
| Semantic + connected components | 1,528 | 3,183 | 95,386 | 0.3243 | 0.0158 | 0.0301 | 0.9343 |

Boundary model merged 16,815, split 3,078. Semantic baseline merged
3,391, split 0. Held-out instance F1 0.3316 is close to G4 sequence
F1 0.3486, so the result generalises to unseen images at a similar
level. It is about 11 times the semantic baseline F1 on test.
Recall 0.260 still means most dense cells are missed or merged.
Confluence-binned analysis, confidence intervals and the Cellpose
baseline are now done; see below. Ablations remain optional.

## Confluence and confidence interval, 14 December 2026

Confluence bins on held-out test: 0-20% F1 0.555 (44 images),
20-40% F1 0.393 (61), 40-60% F1 0.326 (43), 60-100% F1 0.281 (36).
Mean per-image F1 0.394, median 0.369, 95% bootstrap CI 0.377-0.412
(10,000 resamples, seed 42). Micro F1 0.3316.
Cellpose cyto3/CPSAM on CPU was infeasible (first image >65 min,
GPU quota exhausted), so the baseline was run with the lighter
cyto2 model; result in the next section.
Manuscript draft: MANUSCRIPT_DRAFT.md.

## Cellpose baseline, 15 December 2026

Cellpose cyto2, version 3.1.1.2, diameter 25, all 184 MCF7 test
images: TP 16,803, FP 8,401, FN 80,111, precision 0.6667,
recall 0.1734, instance F1 0.2752.
Boundary v3: precision 0.4582, recall 0.2599, F1 0.3316.
Our model has higher F1 and recall on dense MCF7; Cellpose has
higher precision. Manuscript draft updated with these numbers.
Project core and paper draft are complete. Remaining: supervisor
discussion, ablations if reviewers ask, venue submission.
