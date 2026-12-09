# AI_Image_Detection_01

Detecting AI-generated images (FAKE vs REAL) on the **CIFAKE** benchmark — Project 1 for CECS 456 (Machine Learning). Two deep models are trained and compared: a **custom CNN trained from scratch** and a **fine-tuned ResNet-18** (frozen ImageNet backbone + a newly trained classification head).

## Repository contents

| File | Purpose |
|---|---|
| `CECS456_Project1_AI_Image_Detection.ipynb` | The project notebook: data, custom CNN, fine-tuned ResNet-18, robustness study, and all metrics. |
| `requirements.txt` | Python dependencies. |

## Obtaining the data

The dataset is **CIFAKE** by Bird & Lotfi, published on Kaggle:

- Kaggle page: `https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images`

Two equivalent ways to get it:

1. **Automatic** — just run the notebook. The first data cell downloads and unpacks the dataset from a public link (via `gdown`) if `archive/` is not already present.
2. **Manual (recommended for reproducibility)** — download `cifake-real-and-ai-generated-synthetic-images.zip` from the Kaggle page above and unzip it so the folders `archive/train/` and `archive/test/` sit next to the notebooks. The dataset has 50,000 + 50,000 training images and 10,000 + 10,000 test images (classes `REAL`, `FAKE`).

## Installing dependencies

```bash
pip install -r requirements.txt
```

Or open either notebook in [Google Colab](https://colab.research.google.com/) — the notebook installs its own `gdown` helper on demand.

## Training

Open `CECS456_Project1_AI_Image_Detection.ipynb` and choose **Runtime → Run all** (Colab) or run the cells top to bottom locally.

Two models are trained:

1. **Custom CNN** — two conv–pool blocks (3→32→64 channels) + a 4096→128→1 head; 543,937 parameters; trained for 5 epochs with Adam.
2. **Fine-tuned ResNet-18** — the ImageNet-pretrained backbone is frozen (`requires_grad = False`) and only the new 512→1 classification head is trained, for 3 epochs. This is the "fine-tune a neural component" requirement: 513 trainable parameters.

A 5,000-image subset is used per epoch by default (`SUBSET = 5000` in the notebook); set `SUBSET = None` to train on the full 90,000-image training split (a GPU is recommended for that). Evaluation always uses the full 20,000-image test set.

## Evaluation and expected results

All results are reproduced by running the notebooks with the fixed seeds and hyperparameters below.

| Model | Accuracy | F1 (REAL) | ROC-AUC |
|---|---|---|---|
| Custom CNN | 88.04% | 0.8753 | 0.9549 |
| ResNet-18 (fine-tuned head) | 84.79% | 0.8484 | 0.9284 |

Robustness of the custom CNN on degraded test images (same trained weights, no fine-tuning):

| Condition | Accuracy | Change |
|---|---|---|
| Clean | 88.04% | — |
| JPEG, quality 20 | 85.63% | −2.41 |
| Gaussian blur, 3×3 | 66.23% | −21.81 |
| Gaussian noise, σ = 0.1 | 62.55% | −25.49 |

## Reproducibility

- Random seed fixed to `0` (data split, subset selection, and initialization are deterministic).
- Loss: `BCEWithLogitsLoss`. Optimizer: `Adam(lr=1e-3, betas=(0.9, 0.999), eps=1e-8)`. Batch size 64.
- Inputs normalized to `[−1, 1]` with `(x − 0.5) / 0.5` after scaling to `[0, 1]`.

## Members and contributions

- **Kevin Le** (solo project) — dataset loading and splitting; implementation and training of the custom CNN; fine-tuning of the ResNet-18 head; the robustness evaluation; all figures and the report. (Satisfies the requirement that each member train or fine-tune at least one model.)

## License

Code in this repository is provided for the CECS 456 project. CIFAKE is the work of Bird & Lotfi (IEEE Access, 2024); see the Kaggle page for its license.
