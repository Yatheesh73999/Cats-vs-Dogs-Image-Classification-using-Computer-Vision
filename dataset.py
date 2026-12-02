"""
Dataset Loader and Preprocessing Pipeline
=========================================
Loads images from PetImages/Cat and PetImages/Dog using tf.keras.utils.image_dataset_from_directory,
creates Train/Val/Test partitions, applies performance optimizations (prefetching),
and provides visualization utilities.
"""

import os
import matplotlib.pyplot as plt
import tensorflow as tf
from config import DATA_DIR, IMAGE_SIZE, BATCH_SIZE, VAL_SPLIT, SEED, CLASS_NAMES


def get_data_augmentation_layers():
    """
    Returns a Keras Sequential pipeline for on-the-fly data augmentation.
    These layers only apply transformations during training.
    """
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )
    return data_augmentation


def load_datasets(data_dir=DATA_DIR, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE):
    """
    Loads train, validation, and test datasets with an 80-10-10 split.
    """
    print(f"Loading images from: {data_dir}")

    # 1. Load training set (80%)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=VAL_SPLIT,
        subset="training",
        seed=SEED,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="binary",
    )

    # 2. Load the remaining 20%
    val_and_test_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=VAL_SPLIT,
        subset="validation",
        seed=SEED,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="binary",
    )

    # 3. Split the 20% evenly into 10% Validation and 10% Test
    val_and_test_batches = val_and_test_ds.cardinality().numpy()
    val_size = val_and_test_batches // 2

    val_ds = val_and_test_ds.take(val_size)
    test_ds = val_and_test_ds.skip(val_size)

    # Store class names
    class_names = train_ds.class_names
    print(f"Detected Classes: {class_names}")

    # 4. Performance optimization using AUTOTUNE and prefetching
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

    print(f"Dataset split complete:")
    print(f"  - Training batches:   {train_ds.cardinality().numpy()} (~{train_ds.cardinality().numpy() * batch_size} images)")
    print(f"  - Validation batches: {val_ds.cardinality().numpy()} (~{val_ds.cardinality().numpy() * batch_size} images)")
    print(f"  - Test batches:       {test_ds.cardinality().numpy()} (~{test_ds.cardinality().numpy() * batch_size} images)")

    return train_ds, val_ds, test_ds, class_names


def plot_sample_images(dataset, class_names=CLASS_NAMES, save_path=None):
    """
    Displays and optionally saves a 3x3 grid of sample images with their labels.
    """
    plt.figure(figsize=(10, 10))
    for images, labels in dataset.take(1):
        for i in range(min(9, len(images))):
            ax = plt.subplot(3, 3, i + 1)
            img = images[i].numpy().astype("uint8")
            plt.imshow(img)
            label_idx = int(labels[i].numpy()[0]) if len(labels[i].shape) > 0 else int(labels[i].numpy())
            label_name = class_names[label_idx] if label_idx < len(class_names) else str(label_idx)
            plt.title(f"Class: {label_name}", fontsize=12, fontweight="bold")
            plt.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Sample images saved to: {save_path}")
    plt.close()


if __name__ == "__main__":
    train_ds, val_ds, test_ds, classes = load_datasets()
    plot_sample_images(train_ds, classes, save_path=os.path.join(DATA_DIR, "..", "outputs", "dataset_samples.png"))
