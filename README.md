# Smart Receipt Analyzer
AI-powered receipt analysis using YOLOv8 + Tesseract OCR + LLM.

## Features

- **Ensemble Detection**: Specialized YOLOv8m models for date (Recall: 0.838) and total (mAP50: 0.820) detection
- **OCR**: Tesseract for Vietnamese & English text extraction
- **LLM Analysis**: Gemini API for intelligent data structuring
- **Web Interface**: Gradio-based UI for easy deployment

## Quick Start

### Option 1: Docker (Recommended for Production)

**✅ Optimized Image: 2.4GB (CPU-only, minimal dependencies)**

```bash
# Quick start (auto-detect docker-compose version)
./docker-run.sh

# Or manually
make build && make run

# Access
open http://localhost:7860


**Docker Features:**
- ✅ CPU-only PyTorch (smaller, portable)
- ✅ No data folder (production ready)
- ✅ Auto-restart on failure
- ✅ Health checks included
- ✅ Memory limits (4GB max)

### Option 2: Local Installation

**1. Install Tesseract:**
```bash
sudo apt update && sudo apt install tesseract-ocr tesseract-ocr-vie


**2. Install Python dependencies:**
```bash
git clone https://github.com/yourusername/smart-receipt-analyzer.git
cd smart-receipt-analyzer
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**3. Configure (optional):**
```bash
echo "GOOGLE_API_KEY=your_key" > .env
```

**4. Run:**
```bash
python webapp/app_simple.py
# Open http://localhost:7860
```

**Python API:**
```python
from src.pipeline import SmartReceiptAnalyzer

analyzer = SmartReceiptAnalyzer(
    yolo_model_path="models/receipt_best.pt",
    use_gpu=True
)

result = analyzer.analyze("receipt.jpg")
print(result["extracted_data"])
```

## Project Structure

```
smart-receipt-analyzer/
├── src/
│   ├── detection/
│   │   ├── yolo_detector.py
│   │   └── ensemble_detector.py
│   ├── ocr/ocr_engine.py
│   ├── llm/analyzer.py
│   └── pipeline.py
├── webapp/app_simple.py
├── scripts/
│   ├── train_optimized.py
│   └── train_focus_date.py
├── data/
│   ├── combined_dataset/
│   └── augmented_dataset/
├── models/
└── runs/detect/
```

## Docker Commands

```bash
make build      # Build image
make run        # Start container
make stop       # Stop container
make logs       # View logs
make clean      # Remove container
```

## Training

```bash
# Local training
python scripts/train_optimized.py

# Google Colab (GPU)
# Open notebooks/colab_train.ipynb
```

## Performance

| Field | Model | Precision | Recall | mAP50 |
|-------|-------|-----------|--------|-------|
| Date  | Ensemble | 0.872 | 0.838 | 0.897 |
| Total | Ensemble | 0.805 | 0.734 | 0.820 |

## Tech Stack

- **Detection**: YOLOv8m (Ultralytics)
- **OCR**: Tesseract 4.x (Vietnamese + English)
- **LLM**: Google Gemini 2.5 Flash (optimized for speed)
- **Framework**: PyTorch, OpenCV
- **Web**: Gradio 5.0

## License

MIT License

## Requirements

- Python 3.8+
- CUDA 11.x+ (optional, for GPU)
- Tesseract OCR 4.x+

## Citation

```bibtex
@software{smart_receipt_analyzer,
  title={Smart Receipt Analyzer},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/smart-receipt-analyzer}
}
```
