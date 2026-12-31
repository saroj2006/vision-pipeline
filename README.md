# Vision Pipeline

Object detection service: a YOLOv8 model trained on a synthetic dataset, served by an
ONNX Runtime worker behind a NestJS gateway, connected with Apache Kafka.

```
client -> NestJS gateway -> Kafka "images" -> Python worker (ONNX) -> Kafka "detections" -> gateway -> client
```

## Run it (Windows PowerShell, from this folder)

Needs Python 3.11 or 3.12, plus Docker Desktop for step 5. No GPU needed.

1. Install the Python packages (a large download):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python -m pip install --upgrade pip
   .\.venv\Scripts\python -m pip install -r requirements.txt
   ```
2. Run the unit tests:
   ```powershell
   .\.venv\Scripts\python -m pytest ml
   ```
3. Create the dataset, then look at some files in `data/images` and `data/labels`:
   ```powershell
   .\.venv\Scripts\python ml/dataset.py
   ```
4. Train the model, then compare PyTorch and ONNX speed:
   ```powershell
   .\.venv\Scripts\python ml/train.py --epochs 20
   .\.venv\Scripts\python ml/benchmark.py
   ```
   If accuracy is low, train again with more epochs.
5. Start Kafka, the gateway and the worker, then test the whole system:
   ```powershell
   docker compose up --build -d
   .\.venv\Scripts\python ml/e2e.py
   docker compose down
   ```
   If the gateway is not ready yet, wait a few seconds and run the test again.

## My results

Fill in from `models/metrics.json` and `models/benchmark.json` after running.

| Measure | Result |
|---|---|
| Test mAP50 | |
| Test mAP50-95 | |
| PyTorch median latency (ms) | |
| ONNX median latency (ms) | |

## Code map

| File | What to understand |
|---|---|
| `ml/dataset.py` | Synthetic images, YOLO label format, label cleaning |
| `ml/train.py` | Training from scratch, held-out test set, ONNX export |
| `ml/detector.py` | OOP design, letterbox preprocessing, non-maximum suppression (NMS) |
| `ml/benchmark.py` | Fair latency comparison: warm-up, median and p95 |
| `ml/worker.py` | Kafka consumer, at-least-once delivery, handling bad messages |
| `gateway/src` | NestJS modules, dependency injection, async job API |

## Known limits

- The data is synthetic (circles, rectangles, triangles), so scores do not show real-world accuracy.
- Job results are kept in gateway memory: they are lost on restart, and only one gateway can run.

## Good next steps

- Photograph and annotate 100+ real objects (for example with CVAT or Label Studio) and retrain.
- Store jobs in a database instead of memory.
- Add a small React page to upload an image and draw the boxes.
