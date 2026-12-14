"""Accuracy cost of quantisation: mAP of FP32 / FP16 / INT8 engines on the same
validation set (e.g. VisDrone-DET in YOLO format).

    python scripts/eval_accuracy.py --data configs/visdrone.yaml \
        --models models/yolo11s.pt models/yolo11s_fp16.engine models/yolo11s_int8.engine

Ultralytics' validator can drive TensorRT engines directly, so the metric code
is identical for all precisions and only the numerics change. Writes
outputs/benchmark/accuracy.json.
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="outputs/benchmark/accuracy.json")
    a = ap.parse_args()
    from ultralytics import YOLO

    rows = []
    for m in a.models:
        r = YOLO(m, task="detect").val(data=a.data, imgsz=a.imgsz, batch=1, verbose=False, plots=False)
        rows.append({"model": m, "mAP50": float(r.box.map50), "mAP50_95": float(r.box.map),
                     "speed_ms": {k: float(v) for k, v in r.speed.items()}})
        print(rows[-1])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
