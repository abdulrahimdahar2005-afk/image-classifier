# 1. Start with a lightweight official Python image
FROM python:3.10-slim

# 2. Prevent Python from writing .pyc files and force unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 3. Set up working directory
WORKDIR /app

# 4. Install system dependencies required for OpenCV and Ultralytics hooks
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 5. Install packages safely (PyTorch from CPU index, others from default PyPI)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir ultralytics Flask Pillow

# 6. Copy our model files, templates (UI), and Python server script into container workspace
COPY landscape_yolo.pt /app/
COPY app.py /app/
COPY templates /app/templates

# 7. Expose network port 5000
EXPOSE 5000

# 8. Run server on container launch
CMD ["python", "app.py"]