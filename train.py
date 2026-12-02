"""
Training and Evaluation Pipeline for Cats vs Dogs CNN
=====================================================
Executes model training with early stopping, learning rate scheduling,
checkpointing, evaluation on test set, and generation of metric plots.
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from config import (
    EPOCHS,
    BATCH_SIZE,
    IMAGE_SIZE,
    BEST_MODEL_SAVE_PATH,
    MOBILENET_MODEL_SAVE_PATH,
    MODEL_SAVE_PATH,
    TRAINING_PLOT_PATH,
    CONFUSION_MATRIX_PATH,
    SAMPLE_PREDICTIONS_PATH,
    PATIENCE_EARLY_STOPPING,
    PATIENCE_REDUCE_LR,
    CLASS_NAMES,
)
from dataset import load_datasets
from model import build_custom_cnn, build_mobilenet_transfer_model


def plot_training_history(history, save_path=TRAINING_PLOT_PATH):
    """
    Plots training & validation curves for Loss, Accuracy, Precision, and Recall.
    """
    epochs_range = range(1, len(history.history["loss"]) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("CNN Training and Validation Performance", fontsize=16, fontweight="bold")

    # 1. Loss
    axes[0, 0].plot(epochs_range, history.history["loss"], label="Train Loss", marker="o", color="#2563EB", linewidth=2)
    axes[0, 0].plot(epochs_range, history.history["val_loss"], label="Val Loss", marker="s", color="#DC2626", linewidth=2)
    axes[0, 0].set_title("Binary Crossentropy Loss", fontsize=12, fontweight="bold")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True, linestyle="--", alpha=0.6)

    # 2. Accuracy
    axes[0, 1].plot(epochs_range, history.history["accuracy"], label="Train Accuracy", marker="o", color="#059669", linewidth=2)
    axes[0, 1].plot(epochs_range, history.history["val_accuracy"], label="Val Accuracy", marker="s", color="#D97706", linewidth=2)
    axes[0, 1].set_title("Classification Accuracy", fontsize=12, fontweight="bold")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy")
    axes[0, 1].legend()
    axes[0, 1].grid(True, linestyle="--", alpha=0.6)

    # 3. Precision
    prec_train = history.history.get("precision", [])
    prec_val = history.history.get("val_precision", [])
    if prec_train:
        axes[1, 0].plot(epochs_range, prec_train, label="Train Precision", marker="o", color="#7C3AED", linewidth=2)
        axes[1, 0].plot(epochs_range, prec_val, label="Val Precision", marker="s", color="#DB2777", linewidth=2)
        axes[1, 0].set_title("Precision", fontsize=12, fontweight="bold")
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].set_ylabel("Precision")
        axes[1, 0].legend()
        axes[1, 0].grid(True, linestyle="--", alpha=0.6)

    # 4. Recall
    rec_train = history.history.get("recall", [])
    rec_val = history.history.get("val_recall", [])
    if rec_train:
        axes[1, 1].plot(epochs_range, rec_train, label="Train Recall", marker="o", color="#0D9488", linewidth=2)
        axes[1, 1].plot(epochs_range, rec_val, label="Val Recall", marker="s", color="#F59E0B", linewidth=2)
        axes[1, 1].set_title("Recall", fontsize=12, fontweight="bold")
        axes[1, 1].set_xlabel("Epoch")
        axes[1, 1].set_ylabel("Recall")
        axes[1, 1].legend()
        axes[1, 1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[+] Training curves saved to: {save_path}")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names=CLASS_NAMES, save_path=CONFUSION_MATRIX_PATH):
    """
    Computes and plots confusion matrix heatmap.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix (Test Set)", fontsize=13, fontweight="bold")
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, fontsize=11)
    plt.yticks(tick_marks, class_names, fontsize=11)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                f"{cm[i, j]:d}",
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )

    plt.ylabel("True Label", fontsize=11, fontweight="bold")
    plt.xlabel("Predicted Label", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[+] Confusion matrix plot saved to: {save_path}")
    plt.close()


def plot_sample_test_predictions(model, test_ds, class_names=CLASS_NAMES, save_path=SAMPLE_PREDICTIONS_PATH):
    """
    Visualizes predictions on 12 test images with true vs predicted labels and confidence.
    """
    plt.figure(figsize=(15, 12))
    for images, labels in test_ds.take(1):
        preds = model.predict(images, verbose=0)
        num_images = min(12, len(images))

        for i in range(num_images):
            ax = plt.subplot(3, 4, i + 1)
            img = images[i].numpy().astype("uint8")
            plt.imshow(img)

            prob = float(preds[i][0])
            pred_class = 1 if prob >= 0.5 else 0
            true_class = int(labels[i].numpy()[0]) if len(labels[i].shape) > 0 else int(labels[i].numpy())

            confidence = prob if pred_class == 1 else (1.0 - prob)
            is_correct = pred_class == true_class
            color = "#059669" if is_correct else "#DC2626"

            title = f"True: {class_names[true_class]}\nPred: {class_names[pred_class]} ({confidence * 100:.1f}%)"
            plt.title(title, fontsize=10, fontweight="bold", color=color)
            plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[+] Sample test predictions saved to: {save_path}")
    plt.close()


def train(model_type="custom", epochs=EPOCHS, batch_size=BATCH_SIZE):
    """
    Main training function.
    """
    print("\n" + "=" * 60)
    print(f"STARTING CNN TRAINING PIPELINE ({model_type.upper()})")
    print("=" * 60)

    # 1. Load Data
    train_ds, val_ds, test_ds, classes = load_datasets(batch_size=batch_size)

    # 2. Build Model
    if model_type.lower() == "transfer":
        model = build_mobilenet_transfer_model()
        checkpoint_path = MOBILENET_MODEL_SAVE_PATH
    else:
        model = build_custom_cnn()
        checkpoint_path = BEST_MODEL_SAVE_PATH

    print(f"\nModel architecture compiled:")
    model.summary()

    # 3. Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE_EARLY_STOPPING,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=PATIENCE_REDUCE_LR,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
    ]

    # 4. Train Model
    print(f"\nTraining model for {epochs} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )

    # Save final model
    model.save(MODEL_SAVE_PATH)
    print(f"[+] Model saved to {MODEL_SAVE_PATH}")

    # 5. Plot training history
    plot_training_history(history)

    # 6. Evaluate on Test Dataset
    print("\n" + "=" * 60)
    print("EVALUATING MODEL ON TEST DATASET")
    print("=" * 60)
    test_metrics = model.evaluate(test_ds, return_dict=True)
    print(f"Test Loss:      {test_metrics.get('loss', 0.0):.4f}")
    print(f"Test Accuracy:  {test_metrics.get('accuracy', 0.0) * 100:.2f}%")
    print(f"Test Precision: {test_metrics.get('precision', 0.0):.4f}")
    print(f"Test Recall:    {test_metrics.get('recall', 0.0):.4f}")

    # 7. Detailed Classification Report & Confusion Matrix
    y_true_list = []
    y_pred_probs = []

    print("\nComputing test predictions for metrics...")
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_pred_probs.extend(preds.flatten())
        y_true_list.extend(labels.numpy().flatten())

    y_true = np.array(y_true_list, dtype=int)
    y_pred = (np.array(y_pred_probs) >= 0.5).astype(int)

    print("\n" + "-" * 40)
    print("CLASSIFICATION REPORT")
    print("-" * 40)
    print(classification_report(y_true, y_pred, target_names=classes, digits=4))

    # Confusion Matrix
    plot_confusion_matrix(y_true, y_pred, class_names=classes)

    # Sample visual predictions
    plot_sample_test_predictions(model, test_ds, class_names=classes)

    print("\n" + "=" * 60)
    print("CNN WORKFLOW COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CNN model for Cats vs Dogs classification.")
    parser.add_argument(
        "--model",
        type=str,
        default="custom",
        choices=["custom", "transfer"],
        help="Model architecture: 'custom' (scratch CNN) or 'transfer' (MobileNetV2)",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Training batch size")
    args = parser.parse_args()

    train(model_type=args.model, epochs=args.epochs, batch_size=args.batch_size)
