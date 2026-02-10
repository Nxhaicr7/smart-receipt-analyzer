# Optimized single-stage build
FROM python:3.10-slim

# Install ALL dependencies in one layer to save space
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-vie \
    tesseract-ocr-eng \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

# Set working directory
WORKDIR /app

# Copy and install Python dependencies (minimal for deployment)
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt && rm -rf /root/.cache/pip /tmp/*

# Copy application code (no data needed)
COPY src/ /app/src/
COPY webapp/ /app/webapp/
COPY configs/ /app/configs/
COPY models/ /app/models/
COPY run_demo.py /app/
COPY .env /app/.env

# Create output directory
RUN mkdir -p /app/outputs

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860

# Expose port
EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:7860')" || exit 1

# Run webapp
CMD ["python", "webapp/app_simple.py"]
