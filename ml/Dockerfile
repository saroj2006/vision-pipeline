FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir numpy opencv-python-headless onnxruntime confluent-kafka
COPY ml/detector.py ml/worker.py ./
COPY models/best.onnx models/best.onnx
CMD ["python", "worker.py"]
