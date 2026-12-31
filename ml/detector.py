"""ONNX Runtime inference engine: preprocessing, inference and NMS without PyTorch."""
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass

import cv2
import numpy as np
import onnxruntime as ort

CLASSES = ["circle", "rectangle", "triangle"]


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple  # x1, y1, x2, y2 in source-image pixels

    def to_dict(self):
        return asdict(self)


class Detector(ABC):
    @abstractmethod
    def detect(self, image: np.ndarray) -> list[Detection]:
        ...


def letterbox(img, size):
    """Resize keeping aspect ratio and pad to a square. Returns image, scale and padding."""
    h, w = img.shape[:2]
    s = min(size / h, size / w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    dx, dy = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[dy:dy + nh, dx:dx + nw] = cv2.resize(img, (nw, nh)) if (nw, nh) != (w, h) else img
    return out, s, (dx, dy)


def nms(boxes, scores, iou=0.5):
    order, keep = scores.argsort()[::-1], []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(int(i))
        wh = np.clip(np.minimum(boxes[i, 2:], boxes[rest, 2:]) - np.maximum(boxes[i, :2], boxes[rest, :2]), 0, None)
        inter = wh[:, 0] * wh[:, 1]
        order = rest[inter / (area[i] + area[rest] - inter + 1e-9) <= iou]
    return keep


class OnnxDetector(Detector):
    def __init__(self, path="models/best.onnx", conf=0.25, iou=0.5, threads=4):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.name, self.size, self.conf, self.iou = inp.name, inp.shape[2], conf, iou

    def detect(self, image):
        h, w = image.shape[:2]
        x, s, (dx, dy) = letterbox(image, self.size)
        x = x[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        p = self.session.run(None, {self.name: x})[0][0].T  # anchors x (4 + classes)
        cls, score = p[:, 4:].argmax(1), p[:, 4:].max(1)
        m = score >= self.conf
        p, cls, score = p[m], cls[m], score[m]
        b = np.concatenate([p[:, :2] - p[:, 2:4] / 2, p[:, :2] + p[:, 2:4] / 2], 1)
        # Offsetting by class makes a single NMS pass act per class.
        keep = nms(b + cls[:, None] * 4 * self.size, score, self.iou)
        b = np.clip((b - [dx, dy, dx, dy]) / s, 0, [w, h, w, h])
        return [Detection(CLASSES[cls[i]], round(float(score[i]), 4), tuple(round(float(v), 1) for v in b[i]))
                for i in keep]
