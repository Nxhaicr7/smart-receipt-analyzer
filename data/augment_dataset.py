"""
Data Augmentation for Receipt Dataset
======================================
Tăng số lượng ảnh training từ 967 → ~3,000 bằng augmentation
"""

import os
import cv2
import numpy as np
import albumentations as A
from pathlib import Path
from tqdm import tqdm
import shutil

# Augmentation pipeline
transform = A.Compose([
    A.OneOf([
        A.GaussNoise(var_limit=(10.0, 50.0), p=1),
        A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1),
    ], p=0.5),
    
    A.OneOf([
        A.MotionBlur(blur_limit=3, p=1),
        A.MedianBlur(blur_limit=3, p=1),
        A.Blur(blur_limit=3, p=1),
    ], p=0.3),
    
    A.OneOf([
        A.CLAHE(clip_limit=2, p=1),
        A.Sharpen(p=1),
        A.Emboss(p=1),
    ], p=0.3),
    
    A.RandomBrightnessContrast(
        brightness_limit=0.2,
        contrast_limit=0.2,
        p=0.5
    ),
    
    A.HueSaturationValue(
        hue_shift_limit=10,
        sat_shift_limit=15,
        val_shift_limit=10,
        p=0.3
    ),
    
    A.ShiftScaleRotate(
        shift_limit=0.05,
        scale_limit=0.05,
        rotate_limit=2,  # Receipts thường thẳng
        border_mode=cv2.BORDER_CONSTANT,
        value=255,
        p=0.5
    ),
    
    A.RandomShadow(
        shadow_roi=(0, 0, 1, 1),
        num_shadows_lower=1,
        num_shadows_upper=2,
        shadow_dimension=5,
        p=0.2
    ),
    
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))


def augment_image_and_label(image_path, label_path, output_dir_img, output_dir_label, aug_id):
    """Augment một ảnh và label tương ứng."""
    # Read image
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"⚠️ Cannot read: {image_path}")
        return False
    
    # Read labels
    if not label_path.exists():
        print(f"⚠️ No label for: {image_path}")
        return False
    
    with open(label_path, 'r') as f:
        lines = f.readlines()
    
    if not lines:
        print(f"⚠️ Empty label: {label_path}")
        return False
    
    # Parse YOLO format labels
    bboxes = []
    class_labels = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) == 5:
            class_id = int(parts[0])
            bbox = [float(x) for x in parts[1:5]]  # x_center, y_center, width, height
            bboxes.append(bbox)
            class_labels.append(class_id)
    
    if not bboxes:
        print(f"⚠️ No valid boxes: {label_path}")
        return False
    
    # Apply augmentation
    try:
        transformed = transform(image=image, bboxes=bboxes, class_labels=class_labels)
        aug_image = transformed['image']
        aug_bboxes = transformed['bboxes']
        aug_labels = transformed['class_labels']
    except Exception as e:
        print(f"⚠️ Augmentation failed for {image_path}: {e}")
        return False
    
    # Save augmented image
    base_name = image_path.stem
    ext = image_path.suffix
    output_img_path = output_dir_img / f"{base_name}_aug{aug_id}{ext}"
    cv2.imwrite(str(output_img_path), aug_image)
    
    # Save augmented labels
    output_label_path = output_dir_label / f"{base_name}_aug{aug_id}.txt"
    with open(output_label_path, 'w') as f:
        for bbox, label in zip(aug_bboxes, aug_labels):
            f.write(f"{label} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")
    
    return True


def augment_dataset(
    source_images_dir,
    source_labels_dir,
    target_images_dir,
    target_labels_dir,
    augmentations_per_image=2
):
    """
    Augment toàn bộ dataset.
    
    Args:
        source_images_dir: Thư mục chứa ảnh gốc
        source_labels_dir: Thư mục chứa labels gốc
        target_images_dir: Thư mục lưu ảnh augmented
        target_labels_dir: Thư mục lưu labels augmented
        augmentations_per_image: Số lượng augmented images per original image
    """
    source_images_dir = Path(source_images_dir)
    source_labels_dir = Path(source_labels_dir)
    target_images_dir = Path(target_images_dir)
    target_labels_dir = Path(target_labels_dir)
    
    # Create output directories
    target_images_dir.mkdir(parents=True, exist_ok=True)
    target_labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all images
    image_files = list(source_images_dir.glob('*.jpg')) + \
                  list(source_images_dir.glob('*.png')) + \
                  list(source_images_dir.glob('*.jpeg'))
    
    print(f"📊 Found {len(image_files)} images")
    print(f"🎨 Creating {augmentations_per_image} augmentations per image")
    print(f"📈 Total expected: {len(image_files) * (1 + augmentations_per_image)} images")
    print()
    
    success_count = 0
    fail_count = 0
    
    # Copy original images and labels first
    print("📋 Step 1: Copying original images and labels...")
    for img_path in tqdm(image_files, desc="Copying originals"):
        # Copy image
        shutil.copy2(img_path, target_images_dir / img_path.name)
        
        # Copy label
        label_path = source_labels_dir / f"{img_path.stem}.txt"
        if label_path.exists():
            shutil.copy2(label_path, target_labels_dir / f"{img_path.stem}.txt")
    
    print()
    print("🎨 Step 2: Creating augmented images...")
    
    # Augment each image
    for img_path in tqdm(image_files, desc="Augmenting"):
        label_path = source_labels_dir / f"{img_path.stem}.txt"
        
        for aug_id in range(1, augmentations_per_image + 1):
            if augment_image_and_label(
                img_path,
                label_path,
                target_images_dir,
                target_labels_dir,
                aug_id
            ):
                success_count += 1
            else:
                fail_count += 1
    
    print()
    print("=" * 60)
    print("✅ AUGMENTATION COMPLETE!")
    print("=" * 60)
    print(f"📊 Original images: {len(image_files)}")
    print(f"✅ Successful augmentations: {success_count}")
    print(f"❌ Failed augmentations: {fail_count}")
    print(f"📈 Total images: {len(image_files) + success_count}")
    print(f"📁 Output: {target_images_dir}")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Augment receipt dataset")
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "val"],
        help="Dataset split to augment (train or val)"
    )
    parser.add_argument(
        "--augmentations",
        type=int,
        default=2,
        help="Number of augmentations per image (default: 2)"
    )
    
    args = parser.parse_args()
    
    # Paths
    base_dir = Path(__file__).parent / "combined_dataset"
    source_img = base_dir / "images" / args.split
    source_lbl = base_dir / "labels" / args.split
    
    target_base = Path(__file__).parent / "augmented_dataset"
    target_img = target_base / "images" / args.split
    target_lbl = target_base / "labels" / args.split
    
    print(f"🎯 Augmenting {args.split} split...")
    print(f"📂 Source: {source_img}")
    print(f"📂 Target: {target_img}")
    print()
    
    augment_dataset(
        source_images_dir=source_img,
        source_labels_dir=source_lbl,
        target_images_dir=target_img,
        target_labels_dir=target_lbl,
        augmentations_per_image=args.augmentations
    )
