"""Inference backends with per-stage GPU timing.

TensorRTBackend targets TensorRT >= 8.5 (JetPack 5.1+/6.x, tensor-name API:
set_tensor_address + execute_async_v3) and uses PyCUDA for pinned host buffers,
async copies and CUDA events, so H2D / compute / D2H are timed separately on the
GPU clock rather than guessed from wall time.
"""
from __future__ import annotations

import time

import numpy as np


class Backend:
    name = "base"
    input_size = 640

    def infer(self, x):
        """Returns (outputs: list[np.ndarray], timings_ms: dict)."""
        raise NotImplementedError


class TensorRTBackend(Backend):
    name = "tensorrt"

    def __init__(self, engine_path):
        import pycuda.autoinit  # noqa: F401  (creates the CUDA context)
        import pycuda.driver as cuda
        import tensorrt as trt

        self.cuda = cuda
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"failed to deserialize {engine_path} (TensorRT/JetPack version mismatch?)")
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        self.inputs, self.outputs = [], []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            host = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
            dev = cuda.mem_alloc(host.nbytes)
            self.context.set_tensor_address(name, int(dev))
            entry = {"name": name, "shape": shape, "dtype": dtype, "host": host, "dev": dev}
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append(entry)
            else:
                self.outputs.append(entry)
        self.input_size = self.inputs[0]["shape"][-1]
        self.ev = [cuda.Event() for _ in range(4)]

    def infer(self, x):
        cuda, s, ev = self.cuda, self.stream, self.ev
        inp = self.inputs[0]
        np.copyto(inp["host"], x.ravel().astype(inp["dtype"], copy=False))
        ev[0].record(s)
        cuda.memcpy_htod_async(inp["dev"], inp["host"], s)
        ev[1].record(s)
        self.context.execute_async_v3(stream_handle=s.handle)
        ev[2].record(s)
        for o in self.outputs:
            cuda.memcpy_dtoh_async(o["host"], o["dev"], s)
        ev[3].record(s)
        s.synchronize()
        t = {
            "h2d": ev[1].time_since(ev[0]),
            "infer": ev[2].time_since(ev[1]),
            "d2h": ev[3].time_since(ev[2]),
        }
        return [o["host"].reshape(o["shape"]).copy() for o in self.outputs], t


class OnnxRuntimeBackend(Backend):
    name = "onnxruntime"

    def __init__(self, onnx_path, providers=None):
        import onnxruntime as ort

        providers = providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]
        avail = ort.get_available_providers()
        self.sess = ort.InferenceSession(str(onnx_path), providers=[p for p in providers if p in avail])
        self.inp = self.sess.get_inputs()[0]
        self.input_size = self.inp.shape[-1] if isinstance(self.inp.shape[-1], int) else 640

    def infer(self, x):
        t0 = time.perf_counter()
        out = self.sess.run(None, {self.inp.name: x})
        return out, {"infer": (time.perf_counter() - t0) * 1e3}


class SyntheticBackend(Backend):
    """Stand-in for the network: emits a YOLOv8-shaped head with a few planted
    boxes. Lets the *rest* of the pipeline (pre/post-processing, geolocation,
    covariance) be profiled on a machine without a GPU. Its 'infer' time is not
    a network latency and is reported as such."""

    name = "synthetic"

    def __init__(self, input_size=640, n_classes=80, n_anchors=8400, n_targets=3, seed=0):
        self.input_size = input_size
        rng = np.random.default_rng(seed)
        head = rng.uniform(0, 0.05, (1, 4 + n_classes, n_anchors)).astype(np.float32)
        head[0, :4] = rng.uniform(0, input_size, (4, n_anchors))
        for k in range(n_targets):
            a = 100 + 50 * k
            head[0, :4, a] = [160 + 150 * k, 380 + 20 * k, 40, 24]
            head[0, 4 + 2, a] = 0.9 - 0.1 * k  # class 2 ("car" in COCO)
        self.head = head

    def infer(self, x):
        t0 = time.perf_counter()
        out = [self.head.copy()]
        return out, {"infer": (time.perf_counter() - t0) * 1e3}


def make_backend(spec: str, **kw) -> Backend:
    if spec == "synthetic":
        return SyntheticBackend(**kw)
    if spec.endswith(".engine") or spec.endswith(".plan"):
        return TensorRTBackend(spec)
    if spec.endswith(".onnx"):
        return OnnxRuntimeBackend(spec, **kw)
    raise ValueError(f"unknown backend spec: {spec}")
