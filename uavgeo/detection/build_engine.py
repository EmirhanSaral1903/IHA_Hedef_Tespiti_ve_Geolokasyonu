"""Build TensorRT engines (FP32 / FP16 / INT8) from a YOLO ONNX export.

Run this ON the Jetson: engines are specific to the GPU architecture and the
TensorRT version they were built with.

    python -m uavgeo.detection.build_engine yolo11s.onnx --precision fp16
    python -m uavgeo.detection.build_engine yolo11s.onnx --precision int8 \
        --calib-dir data/calib_images --calib-count 500

INT8 uses post-training quantisation with the entropy calibrator (KL
divergence) over representative *aerial* frames. Calibrating on COCO-style
ground-level photos and deploying on nadir/oblique UAV imagery is a common cause
of INT8 accuracy loss -- the activation statistics differ.
"""
from __future__ import annotations

import argparse
import glob
import os
import time
from pathlib import Path

import cv2
import numpy as np

from .yolo import preprocess


def _trt():
    import tensorrt as trt

    return trt


def make_calibrator(image_paths, input_shape, cache_file):
    trt = _trt()
    import pycuda.autoinit  # noqa: F401
    import pycuda.driver as cuda

    class ImageEntropyCalibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            trt.IInt8EntropyCalibrator2.__init__(self)
            self.paths = list(image_paths)
            self.batch, _, self.size, _ = input_shape
            self.index = 0
            self.cache_file = cache_file
            self.dev = cuda.mem_alloc(int(np.prod(input_shape)) * 4)

        def get_batch_size(self):
            return self.batch

        def get_batch(self, names):
            if self.index + self.batch > len(self.paths):
                return None
            imgs = []
            for p in self.paths[self.index:self.index + self.batch]:
                img = cv2.imread(p)
                x, _ = preprocess(img, self.size)
                imgs.append(x[0])
            self.index += self.batch
            if self.index % (50 * self.batch) == 0:
                print(f"  calibration batch {self.index}/{len(self.paths)}")
            cuda.memcpy_htod(self.dev, np.ascontiguousarray(np.stack(imgs), dtype=np.float32))
            return [int(self.dev)]

        def read_calibration_cache(self):
            if os.path.exists(self.cache_file):
                with open(self.cache_file, "rb") as f:
                    return f.read()
            return None

        def write_calibration_cache(self, cache):
            with open(self.cache_file, "wb") as f:
                f.write(cache)

    return ImageEntropyCalibrator()


def build_engine(onnx_path, engine_path, precision="fp16", workspace_gb=2.0, calib_dir=None,
                 calib_count=500, dla_core=None, verbose=False):
    trt = _trt()
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.INFO)
    builder = trt.Builder(logger)
    major = int(trt.__version__.split(".")[0])
    flags = 0 if major >= 10 else 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise RuntimeError("ONNX parse failed")
    inp = network.get_input(0)
    shape = tuple(inp.shape)
    print(f"input {inp.name} {shape}  outputs {[network.get_output(i).shape for i in range(network.num_outputs)]}")
    if any(d < 0 for d in shape):
        raise RuntimeError("export the ONNX with a static shape (dynamic=False) for Jetson deployment")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if precision in ("fp16", "int8"):
        if not builder.platform_has_fast_fp16:
            print("warning: platform reports no fast FP16")
        config.set_flag(trt.BuilderFlag.FP16)  # INT8 layers that can't quantise fall back to FP16
    if precision == "int8":
        if not builder.platform_has_fast_int8:
            print("warning: platform reports no fast INT8")
        config.set_flag(trt.BuilderFlag.INT8)
        paths = sorted(glob.glob(os.path.join(calib_dir, "*.jpg")) + glob.glob(os.path.join(calib_dir, "*.png")))
        if not paths:
            raise RuntimeError(f"no calibration images in {calib_dir}")
        rng = np.random.default_rng(0)
        paths = list(rng.permutation(paths)[:calib_count])
        cache = str(Path(engine_path).with_suffix(".calib.cache"))
        config.int8_calibrator = make_calibrator(paths, shape, cache)
    if dla_core is not None:
        config.default_device_type = trt.DeviceType.DLA
        config.DLA_core = int(dla_core)
        config.set_flag(trt.BuilderFlag.GPU_FALLBACK)

    t0 = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("engine build failed")
    Path(engine_path).write_bytes(bytes(serialized))
    print(f"wrote {engine_path} ({Path(engine_path).stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f} s")
    return engine_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx")
    ap.add_argument("--precision", choices=["fp32", "fp16", "int8"], default="fp16")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workspace-gb", type=float, default=2.0)
    ap.add_argument("--calib-dir", default="data/calib_images")
    ap.add_argument("--calib-count", type=int, default=500)
    ap.add_argument("--dla", type=int, default=None, help="DLA core (Orin AGX/NX only)")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    out = a.out or str(Path(a.onnx).with_suffix("")) + f"_{a.precision}.engine"
    build_engine(a.onnx, out, a.precision, a.workspace_gb, a.calib_dir, a.calib_count, a.dla, a.verbose)


if __name__ == "__main__":
    main()
