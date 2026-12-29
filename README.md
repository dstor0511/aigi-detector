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
On Google Colab, run `notebooks/03_exploratory_data_analysis.ipynb` first (data preparation and analysis, CPU), then `notebooks/topic6_colab.ipynb` (training and testing, GPU). Preparing the data downloads about 60 GB and needs about 60 GB of free disk. All settings are in `config.yaml`.

## Code
| File | Purpose |
|---|---|
| `aigi/images.py` | JPEG debiasing, resizing, quality estimate, degradations |
| `aigi/data.py` | Download, sampling, provenance manifest, audit, overlap check |
| `aigi/models.py` | AIGIBench's ResNet-50 and augmentation |
| `aigi/train.py` | Training, model selection, scoring |
| `aigi/metrics.py` | R.Acc, F.Acc, A.P., validation cut-off, bootstrap intervals |
| `aigi/evaluate.py` | Tests, robustness, figures, Grad-CAM |
| `tests/` | Unit tests, one-batch overfit check, end-to-end run on synthetic images |

## Debiasing
Following Grommelt et al. (2025): every training image goes through JPEG at quality 96, and SD-v1.4 images are kept only if both sides are 450-550 px. Images are then resized to 256 px on the short side. SD-v1.4 validation images are held out from the training archive. Both versions are stored as PNG and have equal numbers of images per class.

## Data licence
AIGIBench data and code are CC BY-NC-SA 4.0 and are not included here. Non-commercial use only.
