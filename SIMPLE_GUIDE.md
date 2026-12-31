# LiveCell AI Simple Guide

## 1. What is it

LiveCell AI is a computer program that looks at microscope pictures of
living breast cancer cells and answers simple questions:

- Where are the cells?
- How many cells are there?
- Which cell is which, as time passes?
- Are the cells growing fast or slow?
- Later: is a drug stopping them from growing?

Input: one microscope video, meaning many pictures of the same cells
taken every 4 hours.
Output: each cell marked, counted and followed over time.

## 2. Background

Cancer cells in a lab dish keep dividing and form crowded colonies.
Scientists test drugs on them and need to know if the drug slows growth.

Old method: a person counts cells by hand, or uses a fluorescent dye.
Hand counting is slow and different people give different counts.
Dye can disturb the cells, and it needs special equipment.

New method: use normal microscope pictures only, no dye. This is called
label-free. The computer finds the cells by itself.

Our cells are MCF7, a breast cancer cell type. MCF7 cells grow in tight
rafts, stuck together like tiles. That makes them hard to separate.

## 3. Our purpose

Build a low-cost, label-free system that:

1. Finds cell area in a picture. This is segmentation.
2. Separates touching cells into single cells. This is instance
   segmentation.
3. Follows each cell over time. This is tracking.
4. Measures growth: cell count, covered area, doubling time.
5. Later, with the right data: cell-cycle phase and drug response.

Long-term purpose: a research profile, a journal paper, and a tool that
helps drug testing without expensive equipment.

## 4. What we are building

Part 1, segmentation: a U-Net neural network. It takes one picture and
marks every pixel as cell or background.

Part 2, separation: a second output channel that learns cell borders.
We cut the cell area along the borders to get single cells.

Part 3, tracking: match cells from one picture to the next by distance,
size and overlap. Same cell keeps the same identity.

Part 4, measurement: count, confluence (percent of area covered),
growth rate and doubling time.

Part 5, future: cell-cycle phase needs labelled training data, for
example FUCCI fluorescent data. Drug response needs treated versus
control videos. We do not have that data yet, so we do not claim it.

## 5. What we have done

Step 1: nuclei practice. On the DSB2018 dataset, simple threshold
method Dice 0.734, our U-Net Dice 0.891. Dice measures overlap:
1.0 is perfect, 0 is nothing correct.

Step 2: MCF7 semantic segmentation. Trained U-Net on 469 pictures.
On 184 unseen test pictures: Dice 0.9345. Cell area finding is strong.

Step 3: tracking on true annotation masks. Frozen tracker V4:
2,297 tracks from 7,676 cells over 23 pictures, 88 hours.
This proved tracking logic works when masks are correct.

Step 4: tracking on predicted masks. Problem found: the model marked
whole colonies as one blob. Instance F1 was only 0.0482.
F1 measures single-cell correctness. Semantic success was hiding
instance failure.

Step 5: watershed separation, a classical method. F1 0.0721.
Still weak. The blob itself had to be fixed.

Step 6: boundary model. We trained the network to also predict cell
borders, three rounds v1, v2, v3 in Colab GPU.
F1 went 0.0482, then 0.1605, 0.2792, 0.3300, and finally 0.3486.
About 7 times better than the start.

Step 7, running now: held-out test evaluation on all 184 unseen MCF7
test pictures. This is the honest number for a paper.

## 6. What we achieved

- Cell area finding: strong, Dice 0.9345 on unseen test pictures.
- Single-cell separation: F1 0.3486 on the tracked sequence,
  up from 0.0482.
- Tracking from predicted masks: 5,027 detections, 1,766 tracks,
  3,261 links over 88 hours.
- Growth measurement: cell count rose 159 to 653 in 88 hours,
  confluence 7.2 percent to 49.1 percent, apparent doubling time
  about 43 hours.
- Full package saved in Muse LiveCell AI Drive folder: code,
  checkpoints, results, report, dashboard, paper plan.

## 7. What is not done, honestly

- Recall is 0.288. In crowded pictures most cells are still missed
  or merged. Individual-cell tracking is improved, not solved.
- No confirmed cell division detection. Candidates only.
- No cell-cycle phase result. No labelled data.
- No drug response result. No treated versus control data.
- This is a research prototype, not a medical diagnostic tool.

## 8. Applications

- Drug screening: measure if a drug slows cell growth.
- Cancer research: study how colonies grow and spread.
- Low-cost labs: normal microscope pictures, no dye, no costly kit.
- Education and research profile: journal paper, scholarship
  applications, lab internship applications.
- Future: automated live-cell monitoring in incubators.

## 9. Scope

In scope now: MCF7 cells, label-free pictures, segmentation,
separation, tracking, growth measurement.

Out of scope now: other cell types, diagnosis, treatment advice,
cell-cycle claims, drug efficacy claims.

Future scope: more cell types, Cellpose comparison, FUCCI cell-cycle
data, treated versus control drug videos, a simple web demo.

## 10. Why this matters for you

- It is a real problem, not a copy-paste project.
- It connects to Prof. Okada lab work for UTRIP.
- With held-out test results and baselines, it can become a journal
  paper and strengthen your research profile.
- You learned the full chain: data, training, failure analysis,
  fixing the real cause, honest measurement.

## 11. One-line summary

We taught a computer to find breast cancer cells in microscope
pictures, separate touching cells using learned borders, follow them
for 88 hours, and measure their growth, and we measured honestly
where it still fails.
