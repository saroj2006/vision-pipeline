import base64
import json

import cv2
import numpy as np

from dataset import clean_labels, make_image
from detector import Detection, Detector, letterbox, nms
from worker import process


class Fake(Detector):
    def detect(self, image):
        return [Detection("circle", 0.9, (0, 0, 5, 5))]


def test_clean_labels_clips_and_drops():
    rows = [(0, 0.0, 0.5, 0.2, 0.2), (0, 0.0, 0.5, 0.2, 0.2), (9, 0.5, 0.5, 0.2, 0.2), (1, 0.5, 0.5, 0.001, 0.2)]
    assert clean_labels(rows) == [(0, 0.05, 0.5, 0.1, 0.2)]


def test_generated_labels_in_bounds():
    rng = np.random.default_rng(1)
    for _ in range(50):
        for c, x, y, w, h in make_image(rng)[1]:
            assert c in (0, 1, 2) and x - w / 2 >= -1e-5 and y + h / 2 <= 1 + 1e-5


def test_letterbox_keeps_ratio():
    out, s, pad = letterbox(np.zeros((100, 200, 3), np.uint8), 160)
    assert out.shape == (160, 160, 3) and s == 0.8 and pad == (0, 40)


def test_nms_removes_overlap():
    b = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], float)
    assert nms(b, np.array([0.8, 0.9, 0.7])) == [1, 2]


def test_worker_success_and_bad_input():
    png = cv2.imencode(".png", np.zeros((20, 20, 3), np.uint8))[1].tobytes()
    ok = process(json.dumps({"id": "a", "image": base64.b64encode(png).decode()}).encode(), Fake())
    assert ok["status"] == "done" and ok["detections"][0]["label"] == "circle"
    bad = process(json.dumps({"id": "b", "image": base64.b64encode(b"nope").decode()}).encode(), Fake())
    assert bad["id"] == "b" and bad["status"] == "failed"
    assert process(b"not json", Fake())["status"] == "failed"
