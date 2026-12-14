"""Export a YOLO (ultralytics) .pt model to a static-shape ONNX for TensorRT.

    pip install ultralytics
    python scripts/export_onnx.py --weights yolo11s.pt --imgsz 640

Export on a workstation or on the Jetson; the *engine* must be built on the
Jetson (uavgeo.detection.build_engine or jetson/build_engines.sh).
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()
    from ultralytics import YOLO

    path = YOLO(a.weights).export(format="onnx", imgsz=a.imgsz, opset=a.opset, dynamic=False,
                                  simplify=True, half=False, batch=1)
    print("exported", path)


if __name__ == "__main__":
    main()
