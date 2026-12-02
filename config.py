"""
Configuration settings for Cats vs Dogs CNN Classification Project.
"""

import os

# Base paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "PetImages")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# Ensure required directories exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# Image parameters
# 128x128 or 150x150 gives an optimal balance between spatial feature resolution and training speed on CPU/GPU
IMAGE_SIZE = (128, 128)
INPUT_SHAPE = (128, 128, 3)
BATCH_SIZE = 32

# Dataset split ratios
# 80% Training, 10% Validation, 10% Test
VAL_SPLIT = 0.2  # 20% validation split from raw data, from which we can reserve half for test
SEED = 42

# Training hyper-parameters
INITIAL_LEARNING_RATE = 1e-4
EPOCHS = 15
PATIENCE_EARLY_STOPPING = 5
PATIENCE_REDUCE_LR = 3

# Saved model paths
MODEL_SAVE_PATH = os.path.join(MODEL_DIR, "cnn_cats_vs_dogs.keras")
BEST_MODEL_SAVE_PATH = os.path.join(MODEL_DIR, "cnn_cats_vs_dogs_best.keras")
MOBILENET_MODEL_SAVE_PATH = os.path.join(MODEL_DIR, "mobilenet_cats_vs_dogs_best.keras")

# Output plot paths
TRAINING_PLOT_PATH = os.path.join(OUTPUTS_DIR, "training_history.png")
CONFUSION_MATRIX_PATH = os.path.join(OUTPUTS_DIR, "confusion_matrix.png")
SAMPLE_PREDICTIONS_PATH = os.path.join(OUTPUTS_DIR, "sample_predictions.png")

# Class labels
CLASS_NAMES = ["Cat", "Dog"]
