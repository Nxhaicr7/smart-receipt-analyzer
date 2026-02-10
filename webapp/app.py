"""
Smart Receipt Analyzer - Web Demo
=================================
Professional demo interface for the receipt analysis pipeline.
"""

import os
import sys
import json
import time
import gradio as gr
import numpy as np
from PIL import Image

# Add paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from src.pipeline import SmartReceiptAnalyzer

import yaml

# Global analyzer
analyzer = None


def load_config():
    """Load configuration from yaml."""
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "config.yaml")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return {}


def get_analyzer():
    """Get or initialize the analyzer."""
    global analyzer
    if analyzer is None:
        # Load config to get model path
        config = load_config()
        yolo_path = config.get("detection", {}).get("custom_model", "yolov8n.pt")
        
        # Resolve relative path if needed
        if not os.path.isabs(yolo_path) and yolo_path != "yolov8n.pt":
            # Assuming custom_model is relative to project root
            project_root = os.path.join(os.path.dirname(__file__), "..")
            yolo_path = os.path.join(project_root, yolo_path)
            
        print(f"Loading YOLO from: {yolo_path}")
        
        analyzer = SmartReceiptAnalyzer(
            yolo_model_path=yolo_path,
            use_gpu=True,
            use_mock_llm=True  # Set False when you have API key
        )
    return analyzer


def process_receipt(image):
    """
    Process a receipt image through the pipeline.
    
    Returns: (visualization, ocr_text, structured_json, metrics_md)
    """
    if image is None:
        return None, "", "{}", "❌ Please upload an image"
    
    try:
        # Get analyzer
        pipe = get_analyzer()
        
        # Analyze
        result = pipe.analyze(image, save_output=False)
        
        if not result["success"]:
            return None, "", "{}", f"❌ Error: {result.get('error', 'Unknown')}"
        
        # Visualization (BGR to RGB)
        viz = result.get("visualization")
        if viz is not None:
            viz = viz[:, :, ::-1]  # BGR to RGB
        
        # OCR text
        ocr_text = result.get("raw_ocr_text", "")
        
        # Structured data
        structured = result.get("structured_data", {})
        structured_json = json.dumps(structured, ensure_ascii=False, indent=2)
        
        # Metrics
        metrics = result.get("metrics", {})
        metrics_md = format_metrics(metrics, result)
        
        return viz, ocr_text, structured_json, metrics_md
        
    except Exception as e:
        return None, "", "{}", f"❌ Error: {str(e)}"


def format_metrics(metrics: dict, result: dict) -> str:
    """Format metrics as markdown."""
    lines = [
        "## 📊 Performance Metrics",
        "",
        "| Stage | Time (s) |",
        "|-------|----------|",
        f"| YOLO Detection | {metrics.get('detection_time', 0):.3f} |",
        f"| LightOnOCR | {metrics.get('ocr_time', 0):.3f} |",
        f"| LLM Analysis | {metrics.get('llm_time', 0):.3f} |",
        f"| **Total** | **{metrics.get('total_time', 0):.3f}** |",
        "",
        "## 📋 Analysis Summary",
        "",
        f"- **Regions Detected**: {result.get('num_regions', 0)}",
        f"- **Characters Extracted**: {len(result.get('raw_ocr_text', ''))}",
    ]
    
    # Add structured data summary
    structured = result.get("structured_data", {})
    if structured.get("store_info", {}).get("name"):
        lines.append(f"- **Store**: {structured['store_info']['name']}")
    if structured.get("payment", {}).get("total"):
        lines.append(f"- **Total Amount**: {structured['payment']['total']:,}đ")
    if structured.get("items"):
        lines.append(f"- **Items Count**: {len(structured['items'])}")
    
    # Errors
    errors = result.get("errors", [])
    if errors:
        lines.extend(["", "## ⚠️ Warnings", ""])
        for err in errors:
            lines.append(f"- {err}")
    
    return "\n".join(lines)


def create_app():
    """Create the main application interface."""
    print(f"DEBUG: Launching app with Gradio {gr.__version__}")
    
    with gr.Blocks(title="Smart Receipt Analyzer Pro") as app:
        
        # Header
        gr.Markdown("""
        # 🧾 Smart Receipt Analyzer System
        
        **Enterprise-grade receipt processing powered by YOLO + Tesseract OCR + LLM**
        
        | Module | Engine | Status |
        |-----------|-------|---------|
        | **Detection** | YOLOv8 | ✅ Active |
        | **OCR** | Tesseract OCR | ✅ Active |
        | **Intelligence** | Gemini LLM | ✅ Active |
        
        ---
        """)
        
        with gr.Row():
            # Left column - Input
            with gr.Column(scale=1):
                input_image = gr.Image(
                    label="Input Document",
                    type="numpy",
                    height=500
                )
                
                with gr.Row():
                    clear_btn = gr.ClearButton(components=[input_image], value="Clear")
                    process_btn = gr.Button(
                        "🚀 Process Receipt",
                        variant="primary",
                        size="lg"
                    )
                
                gr.Markdown("""
                ### System Status
                - **GPU Acceleration**: Enabled
                - **Model**: Custom Receipt Detector v1.0
                """)
            
            # Right column - Output
            with gr.Column(scale=1):
                with gr.Tabs():
                    with gr.TabItem("Visualization"):
                        output_image = gr.Image(
                            label="Processed Image",
                            height=500,
                            show_label=False
                        )
                    with gr.TabItem("Extracted Data"):
                        json_output = gr.JSON(
                            label="Structured Response"
                        )
        
        # Detailed results
        gr.Markdown("### 📊 Processing Analytics")
        
        with gr.Row():
            with gr.Column(scale=1):
                metrics_output = gr.Markdown(
                    label="Performance Metrics"
                )
            
            with gr.Column(scale=1):
                # REWRITE: generic textbox
                ocr_output = gr.Textbox(label="Raw OCR Text", lines=10)
        
        # Footer
        gr.Markdown("---")
        gr.Markdown("*Smart Receipt Analyzer v1.0 | Enterprise Edition*")
        
        # Event handler
        process_btn.click(
            fn=process_receipt,
            inputs=[input_image],
            outputs=[output_image, ocr_output, json_output, metrics_output]
        )
    
    return app


def main():
    """Run the application."""
    app = create_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        favicon_path=None,
        inbrowser=True  # Auto open browser
    )


if __name__ == "__main__":
    main()
