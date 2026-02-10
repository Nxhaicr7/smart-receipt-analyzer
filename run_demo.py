
import os
import sys
import cv2
import json
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from pipeline import SmartReceiptAnalyzer

def main():
    # Paths
    MODEL_PATH = "models/receipt_yolov8s_best.pt"
    SAMPLE_IMAGE_DIR = "data/combined_dataset/images/val"
    OUTPUT_DIR = "outputs/demo_results"
    
    # Check model
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found at {MODEL_PATH}")
        return

    # Find a sample image
    sample_images = sorted(list(Path(SAMPLE_IMAGE_DIR).glob("*.jpg")))
    if not sample_images:
        print(f"❌ No images found in {SAMPLE_IMAGE_DIR}")
        return
    
    sample_image = str(sample_images[0])
    print(f"📸 Testing with image: {sample_image}")

    # Initialize Pipeline
    print("\n🚀 Initializing Pipeline...")
    analyzer = SmartReceiptAnalyzer(
        yolo_model_path=MODEL_PATH,
        use_gpu=True,
        # Use mock LLM for demo unless valid key is present
        use_mock_llm=not bool(os.getenv("GOOGLE_API_KEY")) 
    )

    # Run Analysis
    print("\n🔍 Analyzing...")
    result = analyzer.analyze(
        sample_image,
        save_output=True,
        output_dir=OUTPUT_DIR
    )

    # Show results
    if result["success"]:
        print("\n✨ Success!")
        print("-" * 40)
        print("Structured Data:")
        print(json.dumps(result["structured_data"], indent=2, ensure_ascii=False))
        print("-" * 40)
        print(f"Results saved to {OUTPUT_DIR}")
    else:
        print("\n❌ Analysis failed")
        print(result.get("error"))
        print(result.get("errors"))

if __name__ == "__main__":
    main()
