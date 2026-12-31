# LiveCell AI Model Report

Date: 15 December 2026
Author: Faheem Ahmad, BS Artificial Intelligence, The Islamia
University of Bahawalpur

## 1. What the model does

Input: label-free phase-contrast microscope images of MCF7 breast
cancer cells. Output: cell area, single-cell instances, tracks over
time, cell count, confluence and growth measurement.

## 2. Model

Lightweight U-Net, features 32, 64, 128, 256, 7,762,465 parameters.
Two output channels: semantic cell area and cell boundary.
Instances are connected components of semantic probability at least
0.5 and boundary probability below 0.4, minimum area 80 pixels.
Tracking by Hungarian matching on distance, area and box overlap.

Training: LIVECell MCF7, 469 train, 82 validation, 184 test images.
Semantic training 25 epochs. Boundary fine-tuning in three stages:
10 epochs lr 5e-4, 20 epochs lr 2e-4, 20 epochs lr 1e-4, on
256x256 crops in Colab. Final checkpoint: boundary v3 last,
in Muse LiveCell AI/checkpoints.

## 3. Held-out test results

All 184 MCF7 test images, 96,914 annotated cells, instance matching
at IoU 0.5.

| Model | Precision | Recall | Instance F1 | Semantic Dice |
|---|---:|---:|---:|---:|
| Boundary v3, ours | 0.4582 | 0.2599 | 0.3316 | 0.9217 |
| Cellpose cyto2 | 0.6667 | 0.1734 | 0.2752 | - |
| Semantic connected components | 0.3243 | 0.0158 | 0.0301 | 0.9343 |

Ours: TP 25,184, FP 29,774, FN 71,730, merged 16,815, split 3,078.
Cellpose: TP 16,803, FP 8,401, FN 80,111.
Mean per-image F1 0.394, 95 percent bootstrap CI 0.377 to 0.412.

Conclusion: our model has higher F1 and recall than Cellpose on
dense MCF7. Cellpose has higher precision. Semantic baseline fails
at single cells because colonies merge.

## 4. Confluence failure analysis

0-20 percent coverage: F1 0.555, 44 images.
20-40 percent: F1 0.393, 61 images.
40-60 percent: F1 0.326, 43 images.
60-100 percent: F1 0.281, 36 images.

As crowding rises, separation gets harder. This is the main failure
mode.

## 5. Tracking and growth

G4 sequence, 23 frames, 88 hours, 4-hour interval:
5,027 detections, 1,766 tracks, 3,261 links, longest track 21.
Annotated growth 159 to 653 cells, confluence 7.2 to 49.1 percent,
apparent doubling time about 43 hours.

## 6. Limits, honest

Recall 0.260 means most dense cells are still missed or merged.
Individual-cell tracking is improved, not solved. No confirmed
division detection. No cell-cycle phase result, no drug response
result, because no labelled or treatment data. Research prototype
only, not a medical diagnostic tool.

## 7. Package

Code, checkpoints, results, dashboard, simple guide, paper plan and
manuscript draft are in muse-livecell-ai-complete.zip in the
Muse LiveCell AI Drive folder. Dataset LIVECell, CC BY-NC 4.0.

## 8. Next steps

Discuss with Dr. Ghulam Gilanie, choose journal venue, submit.
Optional ablations if reviewers ask. Future: StarDist comparison,
more sequences, FUCCI cell-cycle data, treated versus control
drug videos.
