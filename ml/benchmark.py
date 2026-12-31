"""Compare end-to-end single-image latency: Ultralytics/PyTorch vs the ONNX engine."""
import json
import os
import time
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".ultralytics").resolve()))
import cv2
import numpy as np
import torch
from ultralytics import YOLO

from detector import OnnxDetector

torch.set_num_threads(4)
imgs = [cv2.imread(str(p)) for p in sorted(Path("data/images/test").glob("*.png"))[:100]]
pt, ox = YOLO("models/best.pt"), OnnxDetector(threads=4)
runs = {"pytorch": lambda i: pt.predict(i, imgsz=160, conf=0.25, iou=0.5, device="cpu", verbose=False),
        "onnx": ox.detect}
times = {k: [] for k in runs}
for f in runs.values():
    for i in imgs[:20]:
        f(i)
for _ in range(3):  # alternate engines so background load affects both
    for k, f in runs.items():
        for i in imgs:
            t = time.perf_counter()
            f(i)
            times[k].append((time.perf_counter() - t) * 1000)
res = {k: {"median_ms": round(float(np.median(v)), 2), "p95_ms": round(float(np.percentile(v, 95)), 2)}
       for k, v in times.items()}
res["speedup"] = round(res["pytorch"]["median_ms"] / res["onnx"]["median_ms"], 2)
same = sum(sorted(int(c) for c in runs["pytorch"](i)[0].boxes.cls) ==
           sorted(["circle", "rectangle", "triangle"].index(d.label) for d in ox.detect(i)) for i in imgs)
res["images_with_matching_classes"] = f"{same}/{len(imgs)}"
Path("models/benchmark.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
