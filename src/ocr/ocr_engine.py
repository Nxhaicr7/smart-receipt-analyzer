"""
Tesseract OCR Engine for Receipt Text Extraction
================================================
Reliable, CPU-based OCR using Tesseract 4/5.
"""

import time
import numpy as np
import pytesseract
from typing import Dict, Optional, Union
from PIL import Image
import cv2

class TesseractOCR:
    """
    Tesseract OCR Wrapper.
    """
    
    def __init__(self, use_gpu: bool = False, model_id: str = None):
        """
        Initialize Tesseract engine.
        Args:
            use_gpu: Ignored for Tesseract (CPU only).
            model_id: Ignored.
        """
        self.use_gpu = False # Tesseract is CPU only
        print("✅ Tesseract OCR initialized")
        
    def extract_text(
        self,
        image: Union[str, np.ndarray, Image.Image],
        max_new_tokens: int = 2048
    ) -> Dict:
        """Extract text from image using Tesseract."""
        start_time = time.time()
        
        # Convert to PIL or numpy as needed by pytesseract
        # pytesseract accepts image path, numpy array, or PIL image
        
        # Preprocessing for better OCR
        if isinstance(image, str):
            img = cv2.imread(image)
        elif isinstance(image, np.ndarray):
            img = image
        elif isinstance(image, Image.Image):
            img = np.array(image)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        else:
            return {"text": "", "inference_time": 0, "error": "Invalid image"}

        # Basic preprocessing: Grayscale -> Threshold
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Check if we should apply thresholding
        # text = pytesseract.image_to_string(gray, lang='vie+eng') 
        # Using Vietnamese + English
        
        try:
            text = pytesseract.image_to_string(gray, lang='vie+eng', config='--psm 6') # PSM 6: Assume uniform block of text
            inference_time = time.time() - start_time
            
            return {
                "text": text.strip(),
                "inference_time": round(inference_time, 3),
                "tokens_generated": len(text.split()), # Approximate
                "image_size": (img.shape[1], img.shape[0])
            }
        except pytesseract.TesseractError as e:
            # Fallback to English only if Vietnamese not installed
            print(f"⚠️ Tesseract error (lang='vie+eng'): {e}. Retrying with 'eng'...")
            try:
                text = pytesseract.image_to_string(gray, lang='eng', config='--psm 6')
                inference_time = time.time() - start_time
                return {
                    "text": text.strip(),
                    "inference_time": round(inference_time, 3),
                    "tokens_generated": len(text.split()),
                    "image_size": (img.shape[1], img.shape[0])
                }
            except Exception as e2:
                 return {"text": "", "inference_time": 0, "error": str(e2)}

    def get_model_info(self) -> Dict:
        return {
            "model_id": "Tesseract OCR",
            "device": "cpu",
            "version": pytesseract.get_tesseract_version().loose
        }

# Alias for compatibility
LightOnOCR = TesseractOCR

def quick_ocr(image_path: str) -> str:
    ocr = TesseractOCR()
    result = ocr.extract_text(image_path)
    return result["text"]

if __name__ == "__main__":
    import sys
    ocr = TesseractOCR()
    if len(sys.argv) > 1:
        print(quick_ocr(sys.argv[1]))
