# LiveCell AI runnable package

## Install

pip install torch numpy scipy pillow

CPU works. GPU is used automatically if available.

## Run on sample

python run_model.py --checkpoint checkpoints/mcf7_instance_boundary_v3_last.pth --input sample_input --output output

Expected sample result: 69 cells, confluence 7.47 percent.
Output folder gets label PNG, overlay PNG and counts.csv.

## Run on your images

Put .png, .jpg, .tif or .npz images in a folder, then:

python run_model.py --checkpoint checkpoints/mcf7_instance_boundary_v3_last.pth --input your_folder --output your_output

Best results: MCF7-like phase-contrast images, similar scale to
LIVECell 520x704. Other cell types or magnification may need
retraining. Research prototype only, not a medical tool.

## Model numbers

Held-out test F1 0.3316, precision 0.4582, recall 0.2599.
Cellpose cyto2 F1 0.2752 on same test. See MODEL_REPORT.md.
