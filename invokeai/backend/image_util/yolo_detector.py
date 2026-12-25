"""Single-class YOLOv8 ONNX exports from Bingsu's ADetailer detectors."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image


def load_detector(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def detect_regions(
    session: ort.InferenceSession, image: Image.Image, confidence: float, limit: int, min_area_ratio: float
) -> list[tuple[int, int, int, int, float]]:
    ratio = 640 / max(image.size)
    size = tuple(max(1, round(d * ratio)) for d in image.size)
    left, top = ((640 - d) // 2 for d in size)
    frame = Image.new("RGB", (640, 640), (114, 114, 114))
    frame.paste(image.resize(size, Image.Resampling.BILINEAR), (left, top))
    tensor = np.asarray(frame, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    predictions = session.run(None, {"images": tensor})[0]
    if predictions.shape != (1, 5, 8400):
        raise ValueError("Unexpected YOLO detection layout")
    rows = predictions[0].T
    rows = rows[np.isfinite(rows).all(axis=1) & (rows[:, 4] >= confidence)]
    centers = rows[:, :2] - (left, top)
    half = rows[:, 2:4] / 2
    lower = np.rint((centers - half) / ratio).clip(0, image.size).astype(np.int32)
    upper = np.rint((centers + half) / ratio).clip(0, image.size).astype(np.int32)
    sizes = upper - lower
    keep = (sizes > 0).all(axis=1) & (sizes.prod(axis=1) >= min_area_ratio * image.width * image.height)
    boxes = np.concatenate((lower[keep], sizes[keep]), axis=1).tolist()
    scores = rows[keep, 4].tolist()
    indices = cv2.dnn.NMSBoxes(boxes, scores, 0.0, 0.45)
    return [(x, y, x + w, y + h, scores[i]) for i in indices[:limit] for x, y, w, h in [boxes[i]]]
