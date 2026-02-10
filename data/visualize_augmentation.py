"""
Visualize Augmented Images
===========================
Xem kết quả augmentation
"""

import cv2
import random
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

def visualize_augmentations(original_dir, augmented_dir, num_samples=5):
    """Visualize original vs augmented images."""
    
    original_dir = Path(original_dir)
    augmented_dir = Path(augmented_dir)
    
    # Get original images
    original_images = list(original_dir.glob("*.jpg")) + list(original_dir.glob("*.png"))
    
    # Select random samples
    samples = random.sample(original_images, min(num_samples, len(original_images)))
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, num_samples * 4))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for idx, img_path in enumerate(samples):
        # Original
        orig_img = cv2.imread(str(img_path))
        orig_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
        
        # Augmented 1
        aug1_path = augmented_dir / f"{img_path.stem}_aug1{img_path.suffix}"
        aug1_img = cv2.imread(str(aug1_path))
        if aug1_img is not None:
            aug1_img = cv2.cvtColor(aug1_img, cv2.COLOR_BGR2RGB)
        else:
            aug1_img = np.zeros_like(orig_img)
        
        # Augmented 2
        aug2_path = augmented_dir / f"{img_path.stem}_aug2{img_path.suffix}"
        aug2_img = cv2.imread(str(aug2_path))
        if aug2_img is not None:
            aug2_img = cv2.cvtColor(aug2_img, cv2.COLOR_BGR2RGB)
        else:
            aug2_img = np.zeros_like(orig_img)
        
        # Plot
        axes[idx, 0].imshow(orig_img)
        axes[idx, 0].set_title(f"Original: {img_path.name}")
        axes[idx, 0].axis('off')
        
        axes[idx, 1].imshow(aug1_img)
        axes[idx, 1].set_title("Augmented #1")
        axes[idx, 1].axis('off')
        
        axes[idx, 2].imshow(aug2_img)
        axes[idx, 2].set_title("Augmented #2")
        axes[idx, 2].axis('off')
    
    plt.tight_layout()
    
    # Save
    output_path = Path(__file__).parent / "augmentation_samples.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ Saved visualization to: {output_path}")
    plt.close()


if __name__ == "__main__":
    base = Path(__file__).parent
    
    original = base / "combined_dataset" / "images" / "train"
    augmented = base / "augmented_dataset" / "images" / "train"
    
    print("🎨 Visualizing augmentation samples...")
    visualize_augmentations(original, augmented, num_samples=5)
    print("✅ Done!")
