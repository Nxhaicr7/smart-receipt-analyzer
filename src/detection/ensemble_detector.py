"""Ensemble detector combining specialized models for optimal performance."""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Optional
from ultralytics import YOLO


class EnsembleReceiptDetector:
    """Ensemble detector using specialized models for date and total detection."""
    
    DEFAULT_CLASSES = {0: "date", 1: "total"}
    
    def __init__(
        self,
        date_model_path: str,
        total_model_path: str,
        confidence_threshold: float = 0.15,
        iou_threshold: float = 0.4,
        device: str = "auto"
    ):
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        
        if not Path(date_model_path).exists():
            raise FileNotFoundError(f"Date model not found: {date_model_path}")
        if not Path(total_model_path).exists():
            raise FileNotFoundError(f"Total model not found: {total_model_path}")
            
        self.date_model = YOLO(date_model_path)
        self.total_model = YOLO(total_model_path)
    
    def detect(self, image: np.ndarray, return_crops: bool = True) -> Dict:
        """Run detection using ensemble approach."""
        date_results = self.date_model.predict(
            image,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            classes=[0],
            verbose=False
        )[0]
        
        total_results = self.total_model.predict(
            image,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            classes=[1],
            verbose=False
        )[0]
        
        all_detections = []
        crops = []
        
        for box in date_results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])
            
            detection = {
                "class_id": 0,
                "class_name": "date",
                "confidence": conf,
                "bbox": [int(x1), int(y1), int(x2), int(y2)]
            }
            all_detections.append(detection)
            
            if return_crops:
                crop = image[int(y1):int(y2), int(x1):int(x2)]
                crops.append({
                    "class_id": 0,
                    "class_name": "date",
                    "image": crop,
                    "bbox": detection["bbox"]
                })
        
        for box in total_results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])
            
            detection = {
                "class_id": 1,
                "class_name": "total",
                "confidence": conf,
                "bbox": [int(x1), int(y1), int(x2), int(y2)]
            }
            all_detections.append(detection)
            
            if return_crops:
                crop = image[int(y1):int(y2), int(x1):int(x2)]
                crops.append({
                    "class_id": 1,
                    "class_name": "total",
                    "image": crop,
                    "bbox": detection["bbox"]
                })
        
        all_detections.sort(key=lambda x: x["confidence"], reverse=True)
        
        annotated = image.copy()
        colors = {0: (0, 255, 0), 1: (255, 0, 0)}
        
        for det in all_detections:
            x1, y1, x2, y2 = det["bbox"]
            color = colors[det["class_id"]]
            
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            label = f"{det['class_name']} {det['confidence']:.2f}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1 - lh - 10), (x1 + lw, y1), color, -1)
            cv2.putText(annotated, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return {
            "detections": all_detections,
            "num_detections": len(all_detections),
            "crops": crops if return_crops else None,
            "annotated_image": annotated
        }
    
    def get_info(self) -> Dict:
        """Get detector information."""
        return {
            "type": "Ensemble Detector",
            "date_model": str(self.date_model.ckpt_path),
            "total_model": str(self.total_model.ckpt_path)
        }
