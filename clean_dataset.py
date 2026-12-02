"""
Dataset Cleaning Script for Cats vs Dogs (PetImages)
=====================================================
The Kaggle/Microsoft PetImages dataset contains a few corrupted images,
truncated files, and non-JFIF images (e.g., Cat/666.jpg and Dog/11702.jpg)
that will cause TensorFlow's image decoding to fail during training.

This script safely identifies and removes or quarantines those files.
"""

import os
import tensorflow as tf
from PIL import Image

PET_IMAGES_DIR = "PetImages"
CORRUPT_DIR = "corrupt_images_backup"


def clean_images(data_dir=PET_IMAGES_DIR, quarantine=True):
    if not os.path.exists(data_dir):
        print(f"Directory {data_dir} not found!")
        return

    if quarantine and not os.path.exists(CORRUPT_DIR):
        os.makedirs(CORRUPT_DIR, exist_ok=True)

    categories = ["Cat", "Dog"]
    total_scanned = 0
    removed_count = 0

    print("=" * 60)
    print("Starting dataset integrity verification...")
    print("=" * 60)

    for category in categories:
        folder_path = os.path.join(data_dir, category)
        if not os.path.exists(folder_path):
            print(f"Warning: Category folder {folder_path} not found.")
            continue

        files = os.listdir(folder_path)
        print(f"Scanning {category} folder ({len(files)} files)...")

        for fname in files:
            fpath = os.path.join(folder_path, fname)
            if not os.path.isfile(fpath):
                continue

            total_scanned += 1
            is_valid = True
            reason = ""

            # Check 1: File size > 0
            if os.path.getsize(fpath) == 0:
                is_valid = False
                reason = "0-byte file"

            # Check 2: Header check (JFIF header)
            if is_valid:
                try:
                    with open(fpath, "rb") as f:
                        header = f.read(10)
                        # Valid JPEG starts with FF D8
                        if not header.startswith(b"\xff\xd8"):
                            is_valid = False
                            reason = "Invalid JPEG magic bytes"
                        # Standard JFIF or Exif tag check
                        elif b"JFIF" not in header and b"Exif" not in header:
                            # Let's verify with PIL if decode works
                            pass
                except Exception as e:
                    is_valid = False
                    reason = f"Read error: {e}"

            # Check 3: PIL verification & TF decode
            if is_valid:
                try:
                    with Image.open(fpath) as img:
                        img.verify()
                except Exception as e:
                    is_valid = False
                    reason = f"PIL verification failed: {e}"

            # Check 4: TensorFlow decode test
            if is_valid:
                try:
                    img_bytes = tf.io.read_file(fpath)
                    _ = tf.io.decode_image(img_bytes, channels=3)
                except Exception as e:
                    is_valid = False
                    reason = f"TF decode failed: {e}"

            if not is_valid:
                removed_count += 1
                print(f"  [X] Corrupt/Invalid image found: {category}/{fname} ({reason})")
                if quarantine:
                    dest = os.path.join(CORRUPT_DIR, f"{category}_{fname}")
                    os.rename(fpath, dest)
                    print(f"      -> Moved to {dest}")
                else:
                    os.remove(fpath)
                    print(f"      -> Deleted")

    print("=" * 60)
    print(f"Verification complete!")
    print(f"Total images scanned: {total_scanned}")
    print(f"Corrupted/invalid images quarantined: {removed_count}")
    print(f"Clean usable images remaining: {total_scanned - removed_count}")
    print("=" * 60)


if __name__ == "__main__":
    clean_images()
