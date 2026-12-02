# Cats vs Dogs Image Classification

An image-classification project that trains a convolutional neural network (CNN) to distinguish cat images from dog images. It includes a custom CNN, an optional MobileNetV2 transfer-learning model, training/evaluation scripts, and an interactive notebook.

## Project files

- `cats_vs_dogs_cnn.ipynb` — step-by-step data preparation, model training, evaluation, and inference.
- `train.py` — command-line training and evaluation pipeline.
- `model.py` — custom CNN and MobileNetV2 model builders.
- `dataset.py` — image loading, deterministic train/validation/test split, and augmentation helpers.
- `predict.py` — single-image prediction CLI.
- `clean_dataset.py` — image validation and optional quarantine of invalid files.
- `config.py` — image dimensions, paths, and training parameters.
- `docs/figures/` — example training curves and test-set confusion matrix.

## Dataset

The image dataset is not included in this repository. It is large and should be obtained from a source whose terms permit your intended use. Place the extracted images in this structure:

```text
PetImages/
├── Cat/
└── Dog/
```

The loader assigns labels from the folder names. The cleaning script can check the images and, by default, move invalid files into `corrupt_images_backup/` rather than deleting them:

```powershell
python clean_dataset.py
```

## Setup

Use Python 3.10 or newer, then install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Train

From the repository root:

```powershell
python train.py --model custom --epochs 15 --batch_size 32
```

To use the MobileNetV2 transfer-learning model instead:

```powershell
python train.py --model transfer --epochs 10
```

Training saves model checkpoints under `saved_models/` and evaluation plots under `outputs/`. These generated files are excluded from Git.

## Predict

After training, classify an image from the dataset or another image file:

```powershell
python predict.py --image "PetImages/Cat/0.jpg"
```

The classifier returns a Cat/Dog label and confidence. The custom model uses images resized to `128 × 128` pixels and reports accuracy, precision, recall, and a classification report on a held-out test split.

## Example results

Training and validation metrics from a representative run:

![Training and validation curves](docs/figures/training_history.png)

Confusion matrix from the held-out test set:

![Test-set confusion matrix](docs/figures/confusion_matrix.png)
