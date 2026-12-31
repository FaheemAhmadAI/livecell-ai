# Boundary-Aware Instance Segmentation and Tracking of Dense Label-Free MCF7 Colonies with a Lightweight U-Net

Faheem Ahmad, Department of Artificial Intelligence, The Islamia
University of Bahawalpur, Pakistan.
Supervisor to confirm before submission: Dr. Ghulam Gilanie.

## Abstract

Label-free live-cell imaging avoids fluorescent dyes, but dense
raft-forming cells such as MCF7 merge into colonies under semantic
segmentation, preventing single-cell measurement. We fine-tune a
lightweight U-Net (7.76M parameters) with a second boundary channel
on LIVECell MCF7 phase-contrast images and separate instances by
cutting semantic masks along predicted borders. On the held-out
184-image MCF7 test split (96,914 annotated cells), instance F1 at
IoU 0.5 improves from 0.0301 for semantic connected components to
0.3316 for the boundary model, while semantic Dice remains 0.9217.
Mean per-image F1 is 0.394, 95 percent bootstrap CI 0.377 to 0.412.
Performance falls with confluence, from F1 0.555 below 20 percent
coverage to 0.281 above 60 percent, quantifying the dense-colony
failure mode. On an 88-hour sequence, predicted-mask tracking yields
1,766 tracks from 5,027 detections. The contribution is a
low-resource, reproducible baseline with honest failure analysis,
not state of the art.

## 1. Introduction

Drug response in vitro is measured by growth of living cells.
Fluorescent labels require equipment and may perturb biology.
Phase-contrast imaging is label-free, but MCF7 cells form tightly
packed rafts. Semantic segmentation finds cell area accurately yet
merges touching cells, so counts, lineage and division cannot be
measured. We ask how far a small boundary-aware U-Net, trainable on
free-tier GPU, goes on this problem, and where it fails.

## 2. Related work

LIVECell provides 5,239 annotated phase-contrast images across eight
cell types. Cellpose and StarDist are strong generalist instance
segmenters. EmbedTrack and related methods learn instance embeddings
for tracking. Our setting differs: single cell type, very dense
rafts, low compute, explicit failure analysis by confluence.
Cellpose cyto2 (version 3.1.1.2, diameter 25) on the same test split
reached instance F1 0.2752, precision 0.6667, recall 0.1734.

## 3. Methods

Data: LIVECell MCF7, train 469, validation 82, test 184 images,
520x704 pixels. Model: U-Net features 32, 64, 128, 256, one input
channel. Semantic model trained 25 epochs, BCE plus Dice, Adam
lr 0.001. Boundary model: two output channels, initialised from the
semantic checkpoint, fine-tuned on 256x256 crops in three stages
(10 epochs lr 5e-4, 20 epochs lr 2e-4, 20 epochs lr 1e-4), boundary
loss up-weighted. Instances are connected components of semantic
probability at least 0.5 and boundary probability below 0.4,
minimum area 80 pixels, selected on a training-split sequence.
Tracking: Hungarian matching, cost 0.45 distance, 0.25 area ratio,
0.30 bounding-box IoU term, maximum distance 25 pixels.
Evaluation: instance matching at IoU 0.5 on held-out test images,
annotations from the public LIVECell COCO test set.

## 4. Results

Semantic Dice on test: 0.9343 baseline, 0.9217 boundary model.
Instance F1: 0.0301 connected components, 0.0721 watershed on the
tracked sequence, 0.3316 boundary model on held-out test.
Precision 0.4582, recall 0.2599, TP 25,184, FP 29,774, FN 71,730,
merged 16,815, split 3,078. Cellpose cyto2 on the same 184 test
images: F1 0.2752, precision 0.6667, recall 0.1734, TP 16,803,
FP 8,401, FN 80,111. Our model has higher F1 and recall, Cellpose
higher precision. Confluence bins: 0-20 percent F1 0.555
(44 images), 20-40 percent 0.393 (61), 40-60 percent 0.326 (43),
60-100 percent 0.281 (36). Tracking on G4 sequence, 23 frames,
88 hours: 5,027 detections, 1,766 tracks, 3,261 links, longest
track 21 frames. Growth: 159 to 653 annotated cells, confluence
7.2 to 49.1 percent, apparent doubling time about 43 hours.

## 5. Discussion and limitations

Boundary supervision recovers many single cells that semantic masks
merge, at a small semantic Dice cost. Recall 0.260 shows most dense
cells remain missed or merged; individual-cell tracking is improved,
not solved. Checkpoint selection by semantic Dice alone was harmful:
an early checkpoint had F1 0.1605 while later training reached
0.3486 on the sequence. No lineage ground truth, no confirmed
division, no cell-cycle labels and no treatment data are available,
so division, phase and drug response are not claimed. Single cell
type and single tracked sequence limit generality.

## 6. Conclusion

A lightweight boundary-aware U-Net gives an 11-fold instance F1
improvement over semantic connected components on held-out dense
MCF7 images, with quantified confluence-dependent failure. Future
work: StarDist comparison, ablations, more sequences,
FUCCI cell-cycle data and treated versus control drug videos.

## Reproducibility

Code, checkpoints, results, report and dashboard are packaged in
muse-livecell-ai-complete.zip in the Muse LiveCell AI Drive folder.
Dataset: LIVECell, CC BY-NC 4.0. Research prototype only, not a
medical diagnostic tool.
