"""YOLO pre/post-processing in plain NumPy (+cv2 for resize).

Kept independent of ultralytics/torch so the same code runs on the Jetson with
only TensorRT + NumPy, and so it can be unit-tested on any CPU.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Letterbox:
    ratio: float
    pad_x: float
    pad_y: float

    def to_original(self, xyxy):
        out = np.asarray(xyxy, dtype=np.float32).copy()
        out[..., [0, 2]] = (out[..., [0, 2]] - self.pad_x) / self.ratio
        out[..., [1, 3]] = (out[..., [1, 3]] - self.pad_y) / self.ratio
        return out


def letterbox(img, size=640, color=114):
    """Resize keeping aspect ratio, pad to size x size (ultralytics-compatible)."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    px, py = (size - nw) / 2, (size - nh) / 2
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
    top, bottom = int(round(py - 0.1)), int(round(py + 0.1))
    left, right = int(round(px - 0.1)), int(round(px + 0.1))
    out = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(color,) * 3)
    return out, Letterbox(r, left, top)


def preprocess(img_bgr, size=640, dtype=np.float32):
    """BGR uint8 HxWx3 -> NCHW RGB [0,1] contiguous tensor + letterbox info."""
    lb_img, lb = letterbox(img_bgr, size)
    x = lb_img[:, :, ::-1].transpose(2, 0, 1)[None]
    x = np.ascontiguousarray(x, dtype=dtype) / dtype(255.0)
    return x, lb


@dataclass
class Detection:
    xyxy: np.ndarray   # original-image pixels
    score: float
    cls: int

    @property
    def width(self):
        return float(self.xyxy[2] - self.xyxy[0])

    @property
    def height(self):
        return float(self.xyxy[3] - self.xyxy[1])

    def ground_point(self, mode="bottom_center"):
        """Pixel used for geolocation. For ground vehicles/personnel the box's
        bottom-centre is the terrain contact point; the box centre would put the
        ray above the ground and bias the fix *away* from the UAV."""
        x1, y1, x2, y2 = self.xyxy
        if mode == "center":
            return np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        return np.array([(x1 + x2) / 2, y2])

    def pixel_covariance(self, sigma0=1.0, k_w=0.05, k_h=0.05):
        """Heuristic 2x2 pixel covariance: a floor (quantisation, jitter) plus a
        term proportional to box size (box-regression error grows with size)."""
        return np.diag([sigma0 ** 2 + (k_w * self.width) ** 2, sigma0 ** 2 + (k_h * self.height) ** 2])


def nms(boxes, scores, iou_thr=0.45):
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return np.array(keep, dtype=int)


def postprocess(output, lb: Letterbox, conf_thr=0.25, iou_thr=0.45, max_det=100, classes=None):
    """Decode a YOLO head.

    Supports
      * YOLOv8/YOLO11 raw head: (1, 4 + nc, N) with (cx, cy, w, h, scores...)
      * end-to-end / NMS-free exports (YOLOv10, ultralytics nms=True): (1, K, 6)
        with (x1, y1, x2, y2, score, cls)
    """
    out = np.asarray(output)
    if out.ndim == 3:
        out = out[0]
    if out.shape[-1] == 6 and out.shape[0] != 6:  # end-to-end format
        boxes, scores, cls = out[:, :4], out[:, 4], out[:, 5].astype(int)
        m = scores >= conf_thr
        boxes, scores, cls = boxes[m], scores[m], cls[m]
    else:
        p = out.T  # (N, 4+nc)
        cls_scores = p[:, 4:]
        cls = cls_scores.argmax(1)
        scores = cls_scores[np.arange(len(p)), cls]
        m = scores >= conf_thr
        p, scores, cls = p[m], scores[m], cls[m]
        cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        if len(boxes):
            offset = cls[:, None] * 7680.0  # class-aware NMS in one pass
            keep = nms(boxes + offset, scores, iou_thr)[:max_det]
            boxes, scores, cls = boxes[keep], scores[keep], cls[keep]
    if classes is not None:
        m = np.isin(cls, classes)
        boxes, scores, cls = boxes[m], scores[m], cls[m]
    boxes = lb.to_original(boxes)
    return [Detection(b, float(s), int(c)) for b, s, c in zip(boxes, scores, cls)]
