"""Train YOLOv8n from scratch, export to ONNX and report held-out test metrics."""
import argparse
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".ultralytics").resolve()))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
from ultralytics import YOLO, settings  # noqa: E402

settings.update({"sync": False})

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--epochs", type=int, default=20)
    o = a.parse_args()
    model = YOLO("yolov8n.yaml")
    model.train(data="data/data.yaml", epochs=o.epochs, imgsz=160, batch=32, device="cpu", workers=0,
                cache="ram", seed=0, plots=False, close_mosaic=5, project=str(Path("runs").resolve()),
                name="shapes", exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    shutil.copy(model.trainer.best, "models/best.pt")
    best = YOLO("models/best.pt")
    m = best.val(data="data/data.yaml", split="test", imgsz=160, device="cpu", workers=0, plots=False)
    best.export(format="onnx", imgsz=160, simplify=False)
    result = {"epochs": o.epochs, "test_mAP50": round(float(m.box.map50), 4),
              "test_mAP50_95": round(float(m.box.map), 4), "test_precision": round(float(m.box.mp), 4),
              "test_recall": round(float(m.box.mr), 4)}
    Path("models/metrics.json").write_text(json.dumps(result, indent=2))
    print(result)
