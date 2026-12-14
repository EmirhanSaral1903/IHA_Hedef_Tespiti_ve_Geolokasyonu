"""End-to-end latency benchmark: capture -> preprocess -> TensorRT -> NMS ->
geolocation + covariance, per stage, with percentiles.

On the Jetson (after `sudo nvpmodel -m 0 && sudo jetson_clocks`):

    python scripts/benchmark_e2e.py --backend models/yolo11s_fp16.engine --video data/flight.mp4
    python scripts/benchmark_e2e.py --backend models/yolo11s_int8.engine --video data/flight.mp4 --tegrastats

Anywhere (no GPU) to profile the non-network part of the pipeline:

    python scripts/benchmark_e2e.py --backend synthetic

The UAV pose comes from a simulated orbit unless a telemetry CSV is given, so
the geolocation stage does real work on every detection.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavgeo import ErrorModel, GridDEM, PinholeCamera  # noqa: E402
from uavgeo.detection.backends import make_backend  # noqa: E402
from uavgeo.pipeline import Pipeline  # noqa: E402
from uavgeo.telemetry import TelemetrySample  # noqa: E402

LAT0, LON0 = 39.90, 32.80


def orbit_telemetry(t, radius=2000.0, h=2500.0, speed=30.0):
    """UAV orbiting (LAT0, LON0) with the gimbal kept on the orbit centre."""
    w = speed / radius
    a = w * t
    n, e = radius * np.cos(a), radius * np.sin(a)
    lat = LAT0 + np.degrees(n / 6.371e6)
    lon = LON0 + np.degrees(e / (6.371e6 * np.cos(np.radians(LAT0))))
    yaw = a + np.pi / 2
    bearing_to_centre = np.arctan2(-e, -n)
    pan = (bearing_to_centre - yaw + np.pi) % (2 * np.pi) - np.pi
    tilt = -np.arctan2(h - 900.0, radius)
    return TelemetrySample(t, lat, lon, h, np.radians(8.0), np.radians(2.0), yaw, pan, tilt,
                           vn=-speed * np.sin(a), ve=speed * np.cos(a))


def frames(args):
    if args.video:
        import cv2

        cap = cv2.VideoCapture(args.video)
        while True:
            t = time.perf_counter()
            ok, f = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            yield f, t
    else:
        rng = np.random.default_rng(0)
        base = rng.integers(0, 255, (args.height, args.width, 3), dtype=np.uint8)
        while True:
            yield base, time.perf_counter()


def stats(x):
    x = np.asarray(x)
    return {"mean": float(x.mean()), "std": float(x.std()), "p50": float(np.percentile(x, 50)),
            "p95": float(np.percentile(x, 95)), "p99": float(np.percentile(x, 99)), "max": float(x.max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="synthetic", help="*.engine | *.onnx | synthetic")
    ap.add_argument("--video", default=None)
    ap.add_argument("--camera", default=None, help="camera JSON from calibration")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--fps", type=float, default=30.0, help="simulated telemetry/frame rate")
    ap.add_argument("--tegrastats", action="store_true", help="log Jetson power/clock while running")
    ap.add_argument("--out", default="outputs/benchmark")
    args = ap.parse_args()

    cam = PinholeCamera.from_json(args.camera) if args.camera else PinholeCamera.from_fov(30, args.width, args.height)
    dem = GridDEM.synthetic_hills(LAT0, LON0, half_size_m=8000)
    backend = make_backend(args.backend)
    pipe = Pipeline(backend, cam, dem, ErrorModel.mems_ins(), conf_thr=0.35)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    teg = None
    if args.tegrastats:
        teg = subprocess.Popen(["tegrastats", "--interval", "100", "--logfile", str(out / "tegrastats.log")])

    rec, n_targets = [], []
    src = frames(args)
    for i in range(args.warmup + args.iters):
        frame, t_cap = next(src)
        tel = orbit_telemetry(i / args.fps)
        r = pipe.process(frame, tel, t_capture=t_cap)
        if i >= args.warmup:
            rec.append(r.timings_ms)
            n_targets.append(len(r.targets))
    if teg:
        teg.terminate()

    keys = rec[0].keys()
    summary = {
        "backend": args.backend, "backend_kind": backend.name, "frame": [args.width, args.height],
        "input_size": backend.input_size, "iters": args.iters, "host": platform.platform(),
        "machine": platform.machine(), "mean_targets_per_frame": float(np.mean(n_targets)),
        "stages_ms": {k: stats([r[k] for r in rec]) for k in keys},
    }
    e2e = summary["stages_ms"].get("end_to_end", summary["stages_ms"]["pipeline"])
    summary["throughput_fps_serial"] = 1000.0 / e2e["mean"]
    if backend.name == "synthetic":
        summary["note"] = ("synthetic backend: 'inference' is NOT a network latency; numbers profile "
                           "capture/pre/post-processing and geolocation only")
    tag = Path(args.backend).stem
    (out / f"latency_{tag}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
