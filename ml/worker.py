"""Kafka worker: consumes images, runs detection, publishes results."""
import base64
import json
import os

import cv2
import numpy as np

from detector import Detector, OnnxDetector


def process(raw: bytes, detector: Detector) -> dict:
    job_id = None
    try:
        msg = json.loads(raw)
        job_id = msg["id"]
        img = cv2.imdecode(np.frombuffer(base64.b64decode(msg["image"]), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("not a readable image")
        return {"id": job_id, "status": "done", "detections": [d.to_dict() for d in detector.detect(img)]}
    except Exception as e:  # a bad message must not stop the worker
        return {"id": job_id, "status": "failed", "error": str(e)}


def main():
    from confluent_kafka import Consumer, Producer
    broker = os.getenv("KAFKA_BROKER", "localhost:9092")
    detector = OnnxDetector(os.getenv("MODEL_PATH", "models/best.onnx"))
    consumer = Consumer({"bootstrap.servers": broker, "group.id": "inference-workers",
                         "auto.offset.reset": "earliest", "enable.auto.commit": False,
                         "allow.auto.create.topics": True})
    producer = Producer({"bootstrap.servers": broker})
    consumer.subscribe(["images"])
    print("worker ready", flush=True)
    try:
        while True:
            m = consumer.poll(1.0)
            if m is None:
                continue
            if m.error():
                print(m.error(), flush=True)
                continue
            result = process(m.value(), detector)
            if result["id"]:
                producer.produce("detections", key=result["id"], value=json.dumps(result))
                if producer.flush(10):
                    raise RuntimeError("result was not delivered")
            consumer.commit(m)  # at-least-once: commit only after the result is delivered
    finally:
        consumer.close()


if __name__ == "__main__":
    main()
