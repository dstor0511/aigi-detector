# aigi-detector

Detecting AI-generated images, tested on generators the model has never seen. CM3070 Computer Science Final Project, David Ramirez. Built on [AIGIBench](https://github.com/HorizonTEL/AIGIBench) (Li et al., 2025).

This version runs the full pipeline for two factors: **training data** (original or debiased) and **augmentation** (none, or blur and JPEG). Every run starts a ResNet-50 from ImageNet weights.

## Run
```
git clone https://github.com/HorizonTEL/AIGIBench.git external/AIGIBench
git -C external/AIGIBench checkout 70d5b75
pip install -r requirements.txt
python -m pytest
python run.py all        # or: prepare, train, test, gradcam
```
On Google Colab, run `notebooks/04_exploratory_data_analysis_crops.ipynb` first (data preparation and analysis, CPU), then `notebooks/topic6_colab.ipynb` (training and testing, GPU). Preparing the data downloads about 60 GB and needs about 60 GB of free disk. All settings are in `config.yaml`.

## Code
| File | Purpose |
|---|---|
| `aigi/images.py` | Crops, JPEG debiasing, quality estimate, degradations |
| `aigi/data.py` | Download, sampling, provenance manifest, audit, overlap check |
| `aigi/models.py` | AIGIBench's ResNet-50 and augmentation |
| `aigi/train.py` | Training, model selection, scoring |
| `aigi/metrics.py` | R.Acc, F.Acc, A.P., validation cut-off, bootstrap intervals |
| `aigi/evaluate.py` | Tests, robustness, figures, Grad-CAM |
| `tests/` | Unit tests, one-batch overfit check, end-to-end run on synthetic images |

## Data preparation
Every training image is a 256 x 256 crop from the image centre, never resized. It is stored in two versions: `original`, and `debiased`, which is saved once as JPEG at quality 96 (the quality used by Grommelt et al., 2025). Both versions hold the same images and are stored as PNG. SD-v1.4 validation images are held out from the training archive.

The first version of this project used the size rule of Grommelt et al. (both sides 450-550 px) and resized every image. The first data analysis (notebook 03) showed that only 3.6% of the sampled real SD-v1.4 images met that rule, so crops replaced it. Notebook 03 is a record of that analysis and does not run with the current code.

## Data licence
AIGIBench data and code are CC BY-NC-SA 4.0 and are not included here. Non-commercial use only.
