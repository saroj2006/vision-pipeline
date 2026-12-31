"""Generate a synthetic, auto-annotated detection dataset in YOLO format."""
import argparse
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["circle", "rectangle", "triangle"]


def clean_labels(rows, min_size=0.02):
    """Clip boxes to the image, then drop invalid classes, tiny boxes and duplicates."""
    out, seen = [], set()
    for c, x, y, w, h in rows:
        if int(c) not in range(len(CLASSES)):
            continue
        x1, y1 = max(0.0, x - w / 2), max(0.0, y - h / 2)
        x2, y2 = min(1.0, x + w / 2), min(1.0, y + h / 2)
        if x2 - x1 < min_size or y2 - y1 < min_size:
            continue
        row = (int(c), *(round(v, 6) for v in ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)))
        if row not in seen:
            seen.add(row)
            out.append(row)
    return out


def _polygon(cls, cx, cy, r, rng):
    if cls == 0:
        a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        p = np.stack([np.cos(a), np.sin(a)], 1)
    elif cls == 1:
        k = rng.uniform(0.5, 1.0)
        p = np.array([[-1, -k], [1, -k], [1, k], [-1, k]]) * 0.85
    else:
        a = np.array([-90, 30, 150]) * np.pi / 180
        p = np.stack([np.cos(a), np.sin(a)], 1)
    t = rng.uniform(0, 2 * np.pi)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return p @ rot.T * r + [cx, cy]


def make_image(rng, size=160):
    low = rng.integers(0, 256, (6, 6, 3), dtype=np.uint8)
    img = cv2.resize(low, (size, size), interpolation=cv2.INTER_CUBIC)
    rows, centres = [], []
    for _ in range(rng.integers(1, 5)):
        r = rng.uniform(0.08, 0.2) * size
        cx, cy = rng.uniform(0.1 * size, 0.9 * size, 2)
        if any(np.hypot(cx - a, cy - b) < 0.8 * (r + s) for a, b, s in centres):
            continue
        centres.append((cx, cy, r))
        cls = int(rng.integers(0, 3))
        p = _polygon(cls, cx, cy, r, rng)
        cv2.fillPoly(img, [p.round().astype(np.int32)], tuple(int(v) for v in rng.integers(0, 256, 3)))
        (x1, y1), (x2, y2) = p.min(0) / size, p.max(0) / size
        rows.append((cls, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    noise = rng.normal(0, rng.uniform(5, 25), img.shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return img, clean_labels(rows)


def generate(root, counts, seed=0):
    root = Path(root).resolve()
    for i, (split, n) in enumerate(counts.items()):
        rng = np.random.default_rng([seed, i])  # independent stream per split
        for kind in ("images", "labels"):
            (root / kind / split).mkdir(parents=True, exist_ok=True)
        for j in range(n):
            img, rows = make_image(rng)
            cv2.imwrite(str(root / "images" / split / f"{j:05d}.png"), img)
            (root / "labels" / split / f"{j:05d}.txt").write_text(
                "\n".join(" ".join(map(str, r)) for r in rows))
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    yaml = root / "data.yaml"
    yaml.write_text(f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")
    return yaml


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--train", type=int, default=1000)
    a.add_argument("--val", type=int, default=150)
    a.add_argument("--test", type=int, default=200)
    o = a.parse_args()
    print(generate("data", {"train": o.train, "val": o.val, "test": o.test}))
