#!/usr/bin/env python3
"""
Optimized YOLO Training Script for Receipt Detection

Key improvements over previous training:
1. Better data augmentation (mosaic, mixup, scale)
2. Optimized batch size and image size
3. Better loss weights for small object detection
4. Multi-scale training consideration
"""

import sys
from pathlib import Path
from ultralytics import YOLO


def get_optimal_batch_size():
    """Optimal batch size for RTX 4060 8GB."""
    return 16  # RTX 4060 8GB with imgsz=640


def train_optimized():
    """Train với cấu hình tối ưu cho receipt detection."""
    
    project_root = Path(__file__).parent.parent
    data_yaml = project_root / "data" / "combined.yaml"
    
    if not data_yaml.exists():
        print(f"Error: {data_yaml} not found!")
        sys.exit(1)
    
    # Optimal settings for RTX 4060 8GB
    batch_size = 16
    img_size = 640
    workers = 8  # Good for i9-14900HX
    
    # Use smaller model to prevent overfitting on small dataset
    model = YOLO("yolov8s.pt")  # YOLOv8 small - faster training, less overfitting
    
    print("=" * 60)
    print("🚀 YOLO Receipt Detector - Optimized Training")
    print("=" * 60)
    print(f"\n💻 System: RTX 4060 8GB | 32GB RAM | i9-14900HX")
    print(f"\n📋 Configuration:")
    print(f"   Model: YOLOv8s (smaller = less overfitting)")
    print(f"   Batch size: {batch_size}")
    print(f"   Image size: {img_size}")
    print(f"   Workers: {workers}")
    print(f"   Epochs: 100")
    print(f"\n🔧 Key Improvements:")
    print("   ✓ Bounding boxes expanded from 2% to 5% height")
    print("   ✓ Mosaic augmentation enabled (1.0)")
    print("   ✓ Scale augmentation (0.5)")
    print("   ✓ MixUp enabled (0.1)")
    print("   ✓ Lower confidence threshold (0.25)")
    print("=" * 60)
    
    # Training với optimized settings - EXTENDED TRAINING
    results = model.train(
        data=str(data_yaml),
        epochs=250,
        imgsz=img_size,
        batch=batch_size,
        workers=workers,
        patience=50,  # Early stopping - increased patience
        
        # Confidence và IoU - lower for training
        conf=0.25,     # Lower for better recall during training
        iou=0.7,       # Standard IoU
        
        # Loss weights - optimized for small objects
        box=7.5,       # Box loss weight
        cls=0.5,       # Classification loss
        dfl=1.5,       # Distribution focal loss
        
        # Learning rate schedule
        lr0=0.01,      # Initial learning rate
        lrf=0.01,      # Final learning rate factor
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        
        # ⭐ Data Augmentation - KEY IMPROVEMENTS
        hsv_h=0.015,   # Hue augmentation
        hsv_s=0.7,     # Saturation
        hsv_v=0.4,     # Value
        degrees=0.0,   # No rotation (receipts are usually upright)
        translate=0.1, # Translation
        scale=0.5,     # Scale augmentation - important!
        shear=0.0,     # No shear
        perspective=0.0,
        flipud=0.0,    # No vertical flip
        fliplr=0.0,    # No horizontal flip (text would be reversed)
        bgr=0.0,
        mosaic=1.0,    # ⭐ ENABLED - major improvement
        mixup=0.1,     # ⭐ ENABLED - slight mixup
        cutmix=0.0,
        copy_paste=0.0,
        auto_augment="randaugment",
        erasing=0.4,
        
        # Close mosaic in last 10 epochs for fine-tuning
        close_mosaic=10,
        
        # Other settings
        optimizer="auto",
        verbose=True,
        seed=42,
        deterministic=True,
        amp=True,      # Mixed precision for speed
        fraction=1.0,
        
        # Project settings
        project=str(project_root / "runs" / "detect"),
        name="receipt_detector_merged",
        exist_ok=True,
        pretrained=True,
        
        # Visualization
        plots=True,
    )
    
    print("\n" + "=" * 60)
    print("✅ Training completed!")
    print("=" * 60)
    print(f"\n📊 Results saved to: {results.save_dir}")
    print(f"🏆 Best model: {results.save_dir / 'weights' / 'best.pt'}")
    
    # Print final metrics
    if hasattr(results, 'results_dict'):
        metrics = results.results_dict
        print(f"\n📈 Final Metrics:")
        print(f"   mAP50:    {metrics.get('metrics/mAP50(B)', 'N/A')}")
        print(f"   mAP50-95: {metrics.get('metrics/mAP50-95(B)', 'N/A')}")
        print(f"   Precision: {metrics.get('metrics/precision(B)', 'N/A')}")
        print(f"   Recall:    {metrics.get('metrics/recall(B)', 'N/A')}")
    
    return results


if __name__ == "__main__":
    train_optimized()
