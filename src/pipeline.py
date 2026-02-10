"""
Smart Receipt Analyzer Pipeline
===============================
End-to-end receipt analysis: YOLO Detection → Tesseract OCR → LLM Structuring

This pipeline demonstrates a complete AI solution for document understanding:
1. Object Detection (YOLOv8) - Locate receipt regions
2. OCR (Tesseract) - Extract text reliably
3. LLM (Gemini/GPT) - Structure and analyze extracted data
"""

import os
import cv2
import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union
from PIL import Image
from datetime import datetime

# Local imports
from src.detection.yolo_detector import ReceiptDetector, SimpleReceiptDetector
from src.ocr.ocr_engine import TesseractOCR
from src.llm.analyzer import ReceiptAnalyzer, MockReceiptAnalyzer


class SmartReceiptAnalyzer:
    """
    End-to-end receipt analysis pipeline.
    
    Architecture:
    ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
    │   Input     │ ──► │    YOLO     │ ──► │ Tesseract   │
    │   Image     │     │  Detection  │     │    OCR      │
    └─────────────┘     └─────────────┘     └─────────────┘
                                                   │
                        ┌─────────────┐            │
                        │   Output    │ ◄──────────┘
                        │  (JSON +    │     ┌─────────────┐
                        │  Metrics)   │ ◄── │    LLM      │
                        └─────────────┘     │  Analysis   │
                                            └─────────────┘
    """
    
    def __init__(
        self,
        yolo_model_path: str = "yolov8n.pt",
        llm_provider: str = "gemini",
        llm_model: str = None,
        use_gpu: bool = True,
        use_mock_llm: bool = False
    ):
        """
        Initialize the pipeline.
        
        Args:
            yolo_model_path: Path to YOLO model weights
            llm_provider: LLM provider ('gemini', 'openai', 'ollama')
            llm_model: Specific model name (optional)
            use_gpu: Whether to use GPU acceleration
            use_mock_llm: Use mock LLM for testing (no API key needed)
        """
        self.use_gpu = use_gpu
        self.use_mock_llm = use_mock_llm
        self.metrics = {}
        
        print("=" * 60)
        print("Initializing Smart Receipt Analyzer Pipeline")
        print("=" * 60)
        
        # Step 1: Initialize YOLO detector
        print("\n[1/3] Loading YOLO Detector...")
        start = time.time()
        try:
            # Check if yolo_model_path is None (will use external detector)
            if yolo_model_path is None:
                print("  ⚠️ No model path provided, detector will be set externally")
                self.detector = None
                self.metrics["yolo_load_time"] = 0
            else:
                self.detector = ReceiptDetector(
                    model_path=yolo_model_path,
                    device="cuda" if use_gpu else "cpu"
                )
                self.metrics["yolo_load_time"] = round(time.time() - start, 2)
        except Exception as e:
            print(f"  ⚠️ YOLO failed ({e}), using SimpleDetector")
            self.detector = SimpleReceiptDetector()
            self.metrics["yolo_load_time"] = 0
        
        # Step 2: Initialize Tesseract OCR
        print("\n[2/3] Loading Tesseract OCR...")
        start = time.time()
        try:
            self.ocr = TesseractOCR(use_gpu=use_gpu)
            self.metrics["ocr_load_time"] = round(time.time() - start, 2)
            self.metrics["ocr_model"] = "Tesseract OCR"
        except Exception as e:
            print(f"  ❌ OCR initialization failed: {e}")
            self.ocr = None
            self.metrics["ocr_load_time"] = 0
            self.metrics["ocr_error"] = str(e)
        
        # Step 3: Initialize LLM
        print("\n[3/3] Loading LLM Analyzer...")
        start = time.time()
        if use_mock_llm:
            self.llm = MockReceiptAnalyzer()
            self.metrics["llm_model"] = "Mock (for testing)"
        else:
            try:
                self.llm = ReceiptAnalyzer(provider=llm_provider, model=llm_model)
                self.metrics["llm_model"] = f"{llm_provider}/{llm_model or 'default'}"
            except Exception as e:
                print(f"  ⚠️ LLM failed ({e}), using Mock")
                self.llm = MockReceiptAnalyzer()
                self.metrics["llm_model"] = "Mock (fallback)"
        self.metrics["llm_load_time"] = round(time.time() - start, 2)
        
        print("\n" + "=" * 60)
        print("✅ Pipeline Ready!")
        print("=" * 60)
    
    def analyze(
        self,
        image: Union[str, np.ndarray, Image.Image],
        save_output: bool = False,
        output_dir: str = "outputs"
    ) -> Dict:
        """
        Analyze a receipt image end-to-end.
        
        Args:
            image: Input image (path, numpy array, or PIL Image)
            save_output: Whether to save results to file
            output_dir: Directory to save outputs
            
        Returns:
            Dictionary containing:
                - 'success': Whether analysis succeeded
                - 'structured_data': LLM-analyzed receipt data
                - 'raw_ocr_text': Raw OCR output
                - 'detections': YOLO detection results
                - 'visualization': Annotated image
                - 'metrics': Performance metrics
        """
        result = {
            "success": True,
            "timestamp": datetime.now().isoformat(),
            "metrics": {
                "detection_time": 0,
                "ocr_time": 0,
                "llm_time": 0,
                "total_time": 0
            },
            "errors": []
        }
        
        total_start = time.time()
        
        # Load image
        img_array = self._load_image(image)
        if img_array is None:
            return {"success": False, "error": "Could not load image"}
        
        result["image_info"] = {
            "height": img_array.shape[0],
            "width": img_array.shape[1],
            "channels": img_array.shape[2] if len(img_array.shape) > 2 else 1
        }
        
        # Step 1: YOLO Detection
        print("\n📍 Step 1: YOLO Detection...")
        start = time.time()
        try:
            if self.detector is None:
                raise Exception("Detector not initialized")
            detection_result = self.detector.detect(img_array, return_crops=True)
            result["detections"] = detection_result["detections"]
            result["num_regions"] = detection_result["num_detections"]
            result["visualization"] = detection_result["annotated_image"]
            result["metrics"]["detection_time"] = round(time.time() - start, 3)
            print(f"   ✅ Found {result['num_regions']} regions ({result['metrics']['detection_time']}s)")
        except Exception as e:
            result["errors"].append(f"Detection: {e}")
            result["detections"] = []
            h, w = img_array.shape[:2]
            detection_result = {"crops": [{"class_name": "receipt", "image": img_array}]}
        
        # Step 2: Tesseract OCR
        print("\n📝 Step 2: Tesseract OCR Text Extraction...")
        start = time.time()
        if self.ocr:
            try:
                # OCR on full image
                ocr_result = self.ocr.extract_text(img_array)
                result["raw_ocr_text"] = ocr_result["text"]
                result["ocr_inference_time"] = ocr_result["inference_time"]
                result["metrics"]["ocr_time"] = round(time.time() - start, 3)
                print(f"   ✅ Extracted {len(ocr_result['text'])} characters ({result['metrics']['ocr_time']}s)")
            except Exception as e:
                result["errors"].append(f"OCR: {e}")
                result["raw_ocr_text"] = ""
        else:
            result["errors"].append("OCR not available")
            result["raw_ocr_text"] = ""
        
        # Step 3: LLM Analysis
        print("\n🤖 Step 3: LLM Structuring & Analysis...")
        start = time.time()
        try:
            llm_result = self.llm.analyze(result.get("raw_ocr_text", ""))
            result["structured_data"] = llm_result
            result["metrics"]["llm_time"] = round(time.time() - start, 3)
            print(f"   ✅ Data structured ({result['metrics']['llm_time']}s)")
        except Exception as e:
            result["errors"].append(f"LLM: {e}")
            result["structured_data"] = {"error": str(e)}
        
        # Calculate total time
        result["metrics"]["total_time"] = round(time.time() - total_start, 3)
        
        # Summary
        print(f"\n{'='*60}")
        print(f"📊 Analysis Complete!")
        print(f"   Total time: {result['metrics']['total_time']}s")
        print(f"   - Detection: {result['metrics']['detection_time']}s")
        print(f"   - OCR: {result['metrics']['ocr_time']}s")
        print(f"   - LLM: {result['metrics']['llm_time']}s")
        if result["errors"]:
            print(f"   ⚠️ Errors: {len(result['errors'])}")
        print("=" * 60)
        
        # Save output if requested
        if save_output:
            self._save_output(result, output_dir, image if isinstance(image, str) else None)
        
        return result
    
    def _load_image(self, image: Union[str, np.ndarray, Image.Image]) -> Optional[np.ndarray]:
        """Load image from various sources."""
        if isinstance(image, str):
            return cv2.imread(image)
        elif isinstance(image, Image.Image):
            img = np.array(image)
            if len(img.shape) == 3 and img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            return img
        elif isinstance(image, np.ndarray):
            return image
        return None
    
    def _save_output(self, result: Dict, output_dir: str, source_path: str = None):
        """Save analysis results to file."""
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = Path(source_path).stem if source_path else "receipt"
        filename = f"{base_name}_{timestamp}"
        
        # Save JSON
        json_path = os.path.join(output_dir, f"{filename}.json")
        save_result = {k: v for k, v in result.items() if k != "visualization"}
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(save_result, f, ensure_ascii=False, indent=2)
        
        # Save visualization
        if result.get("visualization") is not None:
            viz_path = os.path.join(output_dir, f"{filename}_annotated.jpg")
            cv2.imwrite(viz_path, result["visualization"])
        
        print(f"\n💾 Results saved to: {output_dir}/{filename}.*")
    
    def get_pipeline_info(self) -> Dict:
        """Get pipeline configuration and metrics."""
        info = {
            "pipeline": "Smart Receipt Analyzer",
            "version": "1.0.0",
            "components": {
                "detection": "YOLOv8",
                "ocr": self.metrics.get("ocr_model", "N/A"),
                "llm": self.metrics.get("llm_model", "N/A")
            },
            "load_times": {
                "yolo": self.metrics.get("yolo_load_time", 0),
                "ocr": self.metrics.get("ocr_load_time", 0),
                "llm": self.metrics.get("llm_load_time", 0)
            },
            "gpu_enabled": self.use_gpu
        }
        
        if self.ocr:
            info["ocr_info"] = self.ocr.get_model_info()
        
        return info


def main():
    """Demo the pipeline."""
    print("\n" + "=" * 60)
    print("Smart Receipt Analyzer - Demo")
    print("=" * 60)
    
    # Initialize with mock LLM for demo
    analyzer = SmartReceiptAnalyzer(
        use_gpu=True,
        use_mock_llm=True
    )
    
    # Print pipeline info
    print("\n📋 Pipeline Info:")
    info = analyzer.get_pipeline_info()
    print(json.dumps(info, indent=2))
    
    print("\n" + "=" * 60)
    print("Usage:")
    print("  result = analyzer.analyze('path/to/receipt.jpg')")
    print("  print(result['structured_data'])")
    print("=" * 60)


if __name__ == "__main__":
    main()
