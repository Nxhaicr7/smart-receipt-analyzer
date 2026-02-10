"""
YOLO-based Receipt Region Detector
===================================
Detects specific regions on receipts: store name, items, total, etc.
"""

import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import cv2
import numpy as np
from ultralytics import YOLO


class ReceiptDetector:
    """Detect regions of interest on receipt images using YOLOv8."""
    
    # Default classes for receipt detection (updated for 2-class model)
    DEFAULT_CLASSES = [
        "date",
        "total"
    ]
    
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.15,  # Tăng để lọc false positives
        iou_threshold: float = 0.4,          # Standard IoU
        device: str = "auto"
    ):
        """
        Initialize the receipt detector.
        
        Args:
            model_path: Path to YOLO model weights
            confidence_threshold: Minimum confidence for detections
            iou_threshold: IoU threshold for NMS
            device: Device to run inference ('auto', 'cpu', 'cuda', '0', '1', etc.)
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        
        # Load model
        self.model = self._load_model()
        
    def _load_model(self) -> YOLO:
        """Load YOLO model from path."""
        if os.path.exists(self.model_path):
            print(f"Loading model from: {self.model_path}")
            model = YOLO(self.model_path)
        else:
            print(f"Model not found at {self.model_path}, using pretrained yolov8n.pt")
            model = YOLO("yolov8n.pt")
            
        # Update classes from model if available
        if hasattr(model, "names"):
            print(f"Model classes: {model.names}")
        
        return model
    
    def detect(
        self,
        image: np.ndarray,
        return_crops: bool = True
    ) -> Dict:
        """
        Detect regions on a receipt image.
        
        Args:
            image: Input image as numpy array (BGR format from cv2)
            return_crops: Whether to return cropped regions
            
        Returns:
            Dictionary containing:
                - 'detections': List of detected regions with boxes and classes
                - 'crops': Cropped images for each detection (if return_crops=True)
                - 'annotated_image': Image with drawn bounding boxes
        """
        # Run inference
        results = self.model(
            image,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )[0]
        
        detections = []
        crops = []
        
        # Process each detection
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            class_name = results.names[class_id]
            
            detection = {
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "confidence": round(confidence, 3),
                "class_id": class_id,
                "class_name": class_name
            }
            detections.append(detection)
            
            # Crop region if requested
            if return_crops:
                crop = image[y1:y2, x1:x2].copy()
                crops.append({
                    "class_name": class_name,
                    "image": crop,
                    "bbox": [int(x1), int(y1), int(x2), int(y2)]
                })
        
        # Get annotated image
        annotated_image = results.plot()
        
        return {
            "detections": detections,
            "crops": crops if return_crops else None,
            "annotated_image": annotated_image,
            "num_detections": len(detections)
        }
    
    def detect_from_path(self, image_path: str, return_crops: bool = True) -> Dict:
        """Detect from image file path."""
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from: {image_path}")
        return self.detect(image, return_crops)
    
    @staticmethod
    def train_custom_model(
        data_yaml: str,
        epochs: int = 100,
        batch_size: int = 16,
        img_size: int = 640,
        model_name: str = "yolov8n.pt",
        project: str = "runs/train",
        name: str = "receipt_detector"
    ) -> str:
        """
        Train a custom YOLO model for receipt detection.
        
        Args:
            data_yaml: Path to data.yaml file with dataset configuration
            epochs: Number of training epochs
            batch_size: Training batch size
            img_size: Input image size
            model_name: Base model to fine-tune
            project: Project directory for saving results
            name: Experiment name
            
        Returns:
            Path to best trained model weights
        """
        # Load base model
        model = YOLO(model_name)
        
        # Train
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch_size,
            imgsz=img_size,
            project=project,
            name=name,
            patience=20,
            save=True,
            plots=True
        )
        
        # Return path to best weights
        best_model_path = Path(project) / name / "weights" / "best.pt"
        return str(best_model_path)


# Fallback detector when no custom model is available
class SimpleReceiptDetector:
    """
    Simple receipt detector using image processing techniques.
    Use this when no trained YOLO model is available.
    """
    
    def detect(self, image: np.ndarray) -> Dict:
        """
        Simple detection using contour analysis.
        Returns the whole receipt as one region.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Preprocessing
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blurred, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(
            edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        if not contours:
            # Return whole image
            h, w = image.shape[:2]
            return {
                "detections": [{
                    "bbox": [0, 0, w, h],
                    "confidence": 1.0,
                    "class_name": "receipt"
                }],
                "crops": [{"class_name": "receipt", "image": image, "bbox": [0, 0, w, h]}],
                "annotated_image": image.copy(),
                "num_detections": 1
            }
        
        # Get largest contour (likely the receipt)
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        
        # Draw on image
        annotated = image.copy()
        cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        return {
            "detections": [{
                "bbox": [x, y, x+w, y+h],
                "confidence": 1.0,
                "class_name": "receipt"
            }],
            "crops": [{"class_name": "receipt", "image": image[y:y+h, x:x+w], "bbox": [x, y, x+w, y+h]}],
            "annotated_image": annotated,
            "num_detections": 1
        }


if __name__ == "__main__":
    # Test detector
    detector = ReceiptDetector()
    print("Receipt Detector initialized successfully!")
    print(f"Model: {detector.model_path}")
    print(f"Classes: {detector.model.names}")
