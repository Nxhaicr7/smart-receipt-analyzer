"""
Train với Focus vào Date Detection
===================================
Tăng class weight cho date, giảm conf threshold
"""

import torch
from pathlib import Path
from ultralytics import YOLO

project_root = Path(__file__).parent.parent
data_yaml = project_root / "data" / "augmented_dataset" / "augmented.yaml"

print("=" * 60)
print("🎯 TRAINING WITH DATE FOCUS")
print("=" * 60)
print(f"Strategy: Tăng date class weight, giảm conf threshold")
print()

# Use yolov8m for better capacity
model = YOLO("yolov8m.pt")

params = {
    "data": str(data_yaml),
    "epochs": 150,
    "imgsz": 640,
    "batch": 12,  # Giảm vì model lớn hơn
    "workers": 8,
    "patience": 30,
    
    # Detection thresholds - GIẢM ĐỂ DETECT DATE TỐT HƠN
    "conf": 0.10,  # Rất thấp để catch date
    "iou": 0.5,
    
    # Loss weights - TĂNG CLS ĐỂ FOCUS DATE
    "box": 7.5,
    "cls": 2.0,  # Tăng từ 0.5 → 2.0 (focus classification)
    "dfl": 1.5,
    
    # Learning rate
    "lr0": 0.01,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    
    # Augmentation - moderate
    "hsv_h": 0.015,
    "hsv_s": 0.5,
    "hsv_v": 0.3,
    "degrees": 0.0,
    "translate": 0.1,
    "scale": 0.5,
    "flipud": 0.0,
    "fliplr": 0.0,
    "mosaic": 0.8,  # Tăng mosaic
    "mixup": 0.1,
    "copy_paste": 0.0,
    "auto_augment": "randaugment",
    "erasing": 0.3,
    "close_mosaic": 10,
    
    # Other
    "optimizer": "auto",
    "verbose": True,
    "seed": 42,
    "deterministic": True,
    "amp": True,
    "fraction": 1.0,
    "project": str(project_root / "runs" / "detect"),
    "name": "receipt_date_focus",
    "exist_ok": True,
    "pretrained": True,
    "plots": True,
}

print("🏋️ Key parameters:")
print(f"  Model: yolov8m (larger capacity)")
print(f"  Conf threshold: {params['conf']} (very low)")
print(f"  Cls loss weight: {params['cls']} (high - focus classification)")
print(f"  Mosaic: {params['mosaic']} (high - more diversity)")
print()

results = model.train(**params)

print()
print("=" * 60)
print("✅ TRAINING COMPLETE!")
print("=" * 60)
print(f"📊 Check date recall improvement!")
print("=" * 60)
