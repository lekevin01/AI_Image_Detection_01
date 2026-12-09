# AI_Image_Detection_01

Detecting AI-generated images (FAKE vs REAL) on the CIFAKE dataset, for CECS 456 Project 1. Two models are trained and compared: a custom CNN trained from scratch, and a ResNet-18 with only its last layer fine-tuned.

The project runs in **Google Colab**. No local setup is required.

## Files

| File | What it is |
|---|---|
| `CECS456_Project1_AI_Image_Detection.ipynb` | The project notebook. Loads the data, trains the custom CNN, fine-tunes the ResNet-18, and runs the robustness tests. |
| `requirements.txt` | Python packages (for reference; Colab already has most of them). |

## Running in Google Colab

1. Open the notebook in Colab. The quickest way is the "Open in Colab" badge at the top of the notebook, or paste the repository link at https://colab.research.google.com/github/lekevin01/AI_Image_Detection_01.
2. Choose **Runtime > Change runtime type** and set the hardware accelerator to GPU (optional but faster; the notebook also runs on CPU).
3. Choose **Runtime > Run all**. The first cell downloads and unpacks the dataset automatically.

Colab already includes PyTorch and torchvision, so nothing has to be installed by hand. The notebook installs its own download helper (`gdown`) when it is needed.

## Getting the data

The dataset is CIFAKE, published on Kaggle:

`https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images`

Two ways to get it:

1. Automatic (used in Colab): the first notebook cell downloads and unpacks the dataset if the `archive` folder is missing.
2. Manual: download the zip from Kaggle and unzip it so the folders `archive/train/` and `archive/test/` sit next to the notebook. Each class has 50,000 training images and 10,000 test images (REAL and FAKE).

## Training

Two models are trained, in this order, by the notebook:

- First, a custom CNN is trained for 5 epochs. It has two convolution and pooling blocks and two dense layers, for 543,937 parameters.
- Second, a pretrained ResNet-18 is loaded, its backbone is frozen, and only a new last layer is trained for 3 epochs. That layer has 513 parameters.

ResNet-18 is loaded from torchvision with ImageNet weights (`models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)`). Paper: He et al., Deep residual learning for image recognition, CVPR 2016, https://arxiv.org/abs/1512.03385. PyTorch reference: https://pytorch.org/vision/main/models/generated/torchvision.models.resnet18.html

By default, 5,000 images are used per epoch so a CPU finishes quickly. Set `SUBSET = None` in the notebook to use the full 90,000-image training set (a GPU is recommended).

## Evaluation and expected results

These numbers come from running the notebook in Colab with the settings below.

| Model | Accuracy | F1 (REAL) | ROC-AUC |
|---|---|---|---|
| Custom CNN | 88.04% | 0.8753 | 0.9549 |
| ResNet-18 (fine-tuned) | 84.79% | 0.8484 | 0.9284 |

Robustness of the custom CNN on damaged test images, with no retraining:

| Condition | Accuracy | Change |
|---|---|---|
| Clean | 88.04% | 0 |
| JPEG, quality 20 | 85.63% | -2.41 |
| Gaussian blur, 3x3 | 66.23% | -21.81 |
| Gaussian noise, 0.1 | 62.55% | -25.49 |

## Reproducibility

Random seed is fixed to 0. Loss is binary cross-entropy. Optimizer is Adam with learning rate 0.001. Batch size is 64. Inputs are scaled to the range -1 to 1.

## Members

Kevin Le, solo project. Trained the custom CNN from scratch and fine-tuned the ResNet-18 last layer, and wrote the data loading, training, evaluation, and report.

## License

Code is for the CECS 456 project. CIFAKE is by Bird and Lotfi (IEEE Access, 2024). See the Kaggle page for its license.
