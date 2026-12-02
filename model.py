"""
CNN Model Architectures for Cats vs Dogs Classification
========================================================
Defines:
1. Custom CNN (Convolutional Neural Network) from scratch with Conv2D,
   Batch Normalization, Max Pooling, Global Average Pooling, and Dropout.
2. Transfer Learning CNN using MobileNetV2 for comparison/high performance.
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from config import INPUT_SHAPE, INITIAL_LEARNING_RATE
from dataset import get_data_augmentation_layers


def build_custom_cnn(input_shape=INPUT_SHAPE, learning_rate=INITIAL_LEARNING_RATE, include_augmentation=True):
    """
    Builds a modern Custom Deep Convolutional Neural Network (CNN).

    Architecture:
    -------------
    1. Input Layer
    2. Data Augmentation (Flip, Rotation, Zoom, Contrast) [Active only in training]
    3. Normalization / Rescaling [0, 255] -> [0, 1]
    4. Conv Block 1: 32 filters (3x3), BatchNorm, ReLU, MaxPool (2x2)
    5. Conv Block 2: 64 filters (3x3), BatchNorm, ReLU, MaxPool (2x2)
    6. Conv Block 3: 128 filters (3x3), BatchNorm, ReLU, MaxPool (2x2)
    7. Conv Block 4: 256 filters (3x3), BatchNorm, ReLU, MaxPool (2x2)
    8. Global Average Pooling (drastically reduces parameters & prevents overfitting)
    9. Fully-Connected Dense (256 units), BatchNorm, ReLU, Dropout (0.5)
    10. Output Dense (1 unit, Sigmoid activation) for Binary Classification (Cat vs Dog)
    """
    inputs = layers.Input(shape=input_shape, name="image_input")

    # Data Augmentation (optional, embedded directly in model)
    if include_augmentation:
        augmentation_pipeline = get_data_augmentation_layers()
        x = augmentation_pipeline(inputs)
    else:
        x = inputs

    # Pixel Rescaling [0, 255] -> [0.0, 1.0]
    x = layers.Rescaling(1.0 / 255.0, name="rescaling")(x)

    # --- Conv Block 1 (32 Filters) ---
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False, name="conv1")(x)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.Activation("relu", name="relu1")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool1")(x)

    # --- Conv Block 2 (64 Filters) ---
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.Activation("relu", name="relu2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool2")(x)

    # --- Conv Block 3 (128 Filters) ---
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False, name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.Activation("relu", name="relu3")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool3")(x)

    # --- Conv Block 4 (256 Filters) ---
    x = layers.Conv2D(256, (3, 3), padding="same", use_bias=False, name="conv4")(x)
    x = layers.BatchNormalization(name="bn4")(x)
    x = layers.Activation("relu", name="relu4")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool4")(x)

    # --- Classification Head ---
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, use_bias=False, name="dense1")(x)
    x = layers.BatchNormalization(name="bn_dense")(x)
    x = layers.Activation("relu", name="relu_dense")(x)
    x = layers.Dropout(0.5, name="dropout")(x)

    # Output Layer: 1 unit with Sigmoid activation for binary classification (0: Cat, 1: Dog)
    outputs = layers.Dense(1, activation="sigmoid", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="Custom_Cats_Dogs_CNN")

    # Compile model with Binary Crossentropy and Evaluation Metrics
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    return model


def build_mobilenet_transfer_model(input_shape=INPUT_SHAPE, learning_rate=INITIAL_LEARNING_RATE):
    """
    Builds a Transfer Learning model using pre-trained MobileNetV2 on ImageNet.
    Provides fast convergence and high accuracy (>95%).
    """
    inputs = layers.Input(shape=input_shape, name="image_input")
    augmentation_pipeline = get_data_augmentation_layers()
    x = augmentation_pipeline(inputs)

    # Preprocessing expected by MobileNetV2: [-1, 1] range
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # Freeze base layers for initial feature extraction

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="MobileNetV2_Transfer_CNN")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


if __name__ == "__main__":
    cnn_model = build_custom_cnn()
    print("=" * 60)
    print("CUSTOM CNN MODEL SUMMARY")
    print("=" * 60)
    cnn_model.summary()
