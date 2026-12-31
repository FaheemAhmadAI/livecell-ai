# LiveCell AI

Boundary-aware instance segmentation and tracking of dense label-free
MCF7 breast cancer cell colonies.

**Faheem Ahmad** (Roll No: F24BARIN1M01398)
BS Artificial Intelligence, The Islamia University of Bahawalpur
Submitted to Dr. Muhammad Shafiq, Artificial Neural Networks and Deep Learning

## Problem

MCF7 cells grow in tightly packed colonies. A semantic segmentation
model finds the colony area but merges touching cells into one blob,
so single cells cannot be counted or tracked.

## Approach

A lightweight two-channel U-Net (32, 64, 128, 256 features,
7,762,465 parameters) predicts cell area and cell boundaries.
Cutting the semantic mask along predicted boundaries separates
touching cells. Instances are tracked over time with Hungarian
matching on distance, area and box overlap.

## Results, held-out test

All 184 LIVECell MCF7 test images, instance matching at IoU 0.5:

| Model | Precision | Recall | Instance F1 |
|---|---:|---:|---:|
| Boundary v3, ours | 0.4582 | 0.2599 | **0.3316** |
| Cellpose cyto2 | 0.6667 | 0.1734 | 0.2752 |
| Semantic connected components | 0.3243 | 0.0158 | 0.0301 |

Semantic Dice 0.9345. Mean per-image F1 0.394, 95% bootstrap CI
0.377 to 0.412. F1 falls from 0.555 at low confluence to 0.281 at
high confluence. Tracking on a 23-frame, 88-hour sequence:
5,027 detections, 1,766 tracks, 3,261 links.

Honest limit: recall 0.2599, dense cells are still missed or merged.
Research prototype only, not a medical diagnostic tool. Cell-cycle
phase and drug response are not claimed; no labelled or treatment
data was available.

## Run

```bash
pip install torch numpy scipy pillow
python run_model.py --checkpoint checkpoints/mcf7_instance_boundary_v3_last.pth --input sample_input --output output
```

The trained checkpoint and sample input are in the project zip
submitted with the documentation; they are not stored in this
repository. Expected sample result: 69 cells, confluence 7.47%.

## Data

LIVECell dataset, MCF7, split 469 train / 82 validation / 184 test.
Licence CC BY-NC 4.0. Edlund et al., Nature Methods, 2021.
