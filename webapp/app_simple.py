"""Smart Receipt Analyzer - Web Interface"""

import os
import sys
import json
import gradio as gr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.pipeline import SmartReceiptAnalyzer
from src.detection.ensemble_detector import EnsembleReceiptDetector

analyzer = None


def get_analyzer():
    """Initialize analyzer with ensemble detector (lazy loading)."""
    global analyzer
    if analyzer is None:
        project_root = Path(__file__).parent.parent
        
        # Use models from models/ folder (available in Docker)
        date_model = project_root / "models/receipt_yolov8m_date_focus.pt"
        total_model = project_root / "models/receipt_yolov8s_augmented.pt"
        
        # Fallback to runs/ folder if models/ not found (local dev)
        if not date_model.exists():
            date_model = project_root / "runs/detect/receipt_date_focus/weights/best.pt"
        if not total_model.exists():
            total_model = project_root / "runs/detect/receipt_detector_merged/weights/best.pt"
        
        ensemble_detector = EnsembleReceiptDetector(
            date_model_path=str(date_model),
            total_model_path=str(total_model),
            confidence_threshold=0.05,
            iou_threshold=0.4
        )
        
        # Detect if running in Docker (CPU-only) or local (GPU)
        is_docker = os.path.exists("/.dockerenv")
        
        analyzer = SmartReceiptAnalyzer(
            yolo_model_path=None,
            llm_model="gemini-2.5-flash",  # Use gemini-2.5-flash (has quota)
            use_gpu=not is_docker,  # GPU for local, CPU for Docker
            use_mock_llm=False  # Use REAL LLM with gemini-2.5-flash
        )
        analyzer.detector = ensemble_detector
        
    return analyzer


def process_receipt(image):
    """Process receipt image and return results."""
    if image is None:
        return None, "", "{}", "Please upload an image"
    
    try:
        pipe = get_analyzer()
        result = pipe.analyze(image, save_output=True)
        
        if not result.get("success"):
            return None, "", "{}", f"Error: {result.get('error', 'Unknown')}"
        
        viz = result.get("visualization")
        if viz is not None:
            viz = viz[:, :, ::-1]
        
        # Get OCR text
        ocr_text = result.get("raw_ocr_text", "")
        
        # Get structured data from LLM
        extracted_data = json.dumps(result.get("structured_data", {}), indent=2, ensure_ascii=False)
        
        metrics = result.get("metrics", {})
        status_text = f"""**Analysis Complete**
- Detection: {metrics.get('detection_time', 0):.2f}s
- OCR: {metrics.get('ocr_time', 0):.2f}s  
- LLM: {metrics.get('llm_time', 0):.2f}s
- Total: {metrics.get('total_time', 0):.2f}s
- Regions: {result.get('num_regions', 0)}
"""
        
        return viz, ocr_text, extracted_data, status_text
        
    except Exception as e:
        return None, "", "{}", f"Error: {str(e)}"


def create_app():
    """Create Gradio interface."""
    
    with gr.Blocks(title="Smart Receipt Analyzer") as app:
        
        gr.Markdown("""
# Smart Receipt Analyzer
**AI-powered receipt analysis: YOLOv8 + Tesseract + Gemini**
        
| Component | Technology | Status |
|-----------|------------|--------|
| Detection | Ensemble YOLOv8m (2 models) | ✅ |
| ↳ Date | Model 1 (Recall 0.838) | ✅ |
| ↳ Total | Model 3 (mAP50 0.820) | ✅ |
| OCR | Tesseract (vie+eng) | ✅ |
| LLM | Gemini 2.0 Flash | ✅ |
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(
                    label="Upload Receipt",
                    type="numpy",
                    height=400
                )
                
                analyze_btn = gr.Button("Analyze Receipt", variant="primary")
                clear_btn = gr.Button("Clear")
                
                gr.Markdown("""
### Tips:
- Upload clear receipt images
- Best with well-lit, flat receipts
- Supports Vietnamese and English
                """)
            
            with gr.Column(scale=1):
                output_image = gr.Image(label="Detection Results", height=400)
                
                with gr.Accordion("OCR Text", open=False):
                    ocr_output = gr.Textbox(label="Extracted Text", lines=6)
                
                with gr.Accordion("Structured Data", open=True):
                    json_output = gr.Code(label="JSON Output", language="json")
                
                status_output = gr.Markdown("")
        
        analyze_btn.click(
            fn=process_receipt,
            inputs=[input_image],
            outputs=[output_image, ocr_output, json_output, status_output]
        )
        
        clear_btn.click(
            fn=lambda: (None, None, "", "{}", ""),
            outputs=[input_image, output_image, ocr_output, json_output, status_output]
        )
    
    return app


if __name__ == "__main__":
    print("=" * 60)
    print("Starting Smart Receipt Analyzer")
    print("=" * 60)
    
    app = create_app()
    app.launch(
        theme=gr.themes.Soft(),
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )
