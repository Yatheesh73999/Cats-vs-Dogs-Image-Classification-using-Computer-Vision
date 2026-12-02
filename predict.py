"""
Inference Script for Cats vs Dogs Classification
================================================
Load a trained model and classify any input image.

Usage:
    python predict.py --image path/to/sample.jpg
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from config import BEST_MODEL_SAVE_PATH, MODEL_SAVE_PATH, IMAGE_SIZE, CLASS_NAMES


def load_trained_model():
    """
    Loads the best checkpointed model, falling back to final model.
    """
    if os.path.exists(BEST_MODEL_SAVE_PATH):
        print(f"Loading best checkpoint from: {BEST_MODEL_SAVE_PATH}")
        return tf.keras.models.load_model(BEST_MODEL_SAVE_PATH)
    elif os.path.exists(MODEL_SAVE_PATH):
        print(f"Loading model from: {MODEL_SAVE_PATH}")
        return tf.keras.models.load_model(MODEL_SAVE_PATH)
    else:
        raise FileNotFoundError(
            f"No trained model found! Please train the model first by running:\n"
            f"  python train.py"
        )


def preprocess_image(image_path, target_size=IMAGE_SIZE):
    """
    Loads and preprocesses an image for inference.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at path: {image_path}")

    img = tf.keras.utils.load_img(image_path, target_size=target_size)
    img_array = tf.keras.utils.img_to_array(img)
    img_tensor = np.expand_dims(img_array, axis=0)  # Shape: (1, height, width, 3)
    return img, img_tensor


def predict_single_image(image_path, model=None, show=False, save_annotated=None):
    """
    Predicts whether an image is a Cat or a Dog.
    """
    if model is None:
        model = load_trained_model()

    original_img, img_tensor = preprocess_image(image_path)

    # Model returns sigmoid probability: close to 0 -> Cat, close to 1 -> Dog
    prob = float(model.predict(img_tensor, verbose=0)[0][0])
    pred_idx = 1 if prob >= 0.5 else 0
    confidence = prob if pred_idx == 1 else (1.0 - prob)
    pred_label = CLASS_NAMES[pred_idx]

    print("\n" + "=" * 45)
    print("INFERENCE RESULT")
    print("=" * 45)
    print(f"Image:       {image_path}")
    print(f"Prediction:  {pred_label}")
    print(f"Confidence:  {confidence * 100:.2f}%")
    print(f"Raw Score:   {prob:.6f} (0.0=Cat, 1.0=Dog)")
    print("=" * 45)

    if show or save_annotated:
        plt.figure(figsize=(6, 6))
        plt.imshow(original_img)
        plt.title(
            f"Predicted: {pred_label} ({confidence * 100:.1f}%)",
            fontsize=14,
            fontweight="bold",
            color="#059669" if confidence > 0.7 else "#D97706",
        )
        plt.axis("off")
        if save_annotated:
            plt.savefig(save_annotated, dpi=300, bbox_inches="tight")
            print(f"Annotated prediction saved to: {save_annotated}")
        if show:
            plt.show()
        plt.close()

    return pred_label, confidence, prob


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify an image as Cat or Dog using trained CNN.")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--save", type=str, default=None, help="Optional path to save annotated output image")
    parser.add_argument("--show", action="store_true", help="Display prediction plot window")
    args = parser.parse_args()

    predict_single_image(args.image, show=args.show, save_annotated=args.save)
