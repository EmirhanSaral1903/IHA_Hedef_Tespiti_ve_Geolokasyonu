"""End-to-end per-frame pipeline: detect -> geolocate -> covariance -> report."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .camera import PinholeCamera
from .covariance import ErrorModel, propagate
from .dem import DEM
from .detection.backends import Backend
from .detection.yolo import Detection, postprocess, preprocess
from .ellipse import circular_error
from .geolocation import IDX, GeolocationError, Geolocator, Scenario
from .telemetry import TelemetrySample


@dataclass
class TargetReport:
    det: Detection
    lat: float
    lon: float
    h: float
    cov_ned: np.ndarray
    ellipse95: dict
    ce90_m: float
    slant_range_m: float

    def as_dict(self):
        return {
            "cls": self.det.cls, "score": self.det.score, "box": self.det.xyxy.tolist(),
            "lat": self.lat, "lon": self.lon, "h": self.h, "ce90_m": self.ce90_m,
            "ellipse95": self.ellipse95, "slant_range_m": self.slant_range_m,
        }


@dataclass
class FrameResult:
    t_frame: float
    targets: list
    timings_ms: dict = field(default_factory=dict)


class Pipeline:
    def __init__(self, backend: Backend, camera: PinholeCamera, dem: DEM, error_model: ErrorModel,
                 conf_thr=0.35, classes=None, ground_point="bottom_center"):
        self.backend = backend
        self.camera = camera
        self.dem = dem
        self.err = error_model
        self.conf_thr = conf_thr
        self.classes = classes
        self.ground_point = ground_point
        self._Sigma = error_model.covariance()

    def scenario(self, tel: TelemetrySample, rates: dict | None = None) -> Scenario:
        rates = rates or {}
        return Scenario(
            tel.lat, tel.lon, tel.h, tel.roll, tel.pitch, tel.yaw, tel.gimbal_pan, tel.gimbal_tilt,
            self.camera, self.dem, gimbal_roll=tel.gimbal_roll,
            velocity_ned=(tel.vn, tel.ve, tel.vd),
            attitude_rates=tuple(rates.get(k, 0.0) for k in ("roll", "pitch", "yaw")),
            gimbal_rates=tuple(rates.get(k, 0.0) for k in ("gimbal_pan", "gimbal_tilt", "gimbal_roll")),
        )

    def process(self, frame_bgr, tel: TelemetrySample, rates=None, t_capture=None) -> FrameResult:
        """t_capture: perf_counter() when the frame was grabbed (for
        end-to-end latency, including any queueing before this call)."""
        T = {}
        t0 = time.perf_counter()
        x, lb = preprocess(frame_bgr, self.backend.input_size)
        t1 = time.perf_counter()
        outs, gpu_t = self.backend.infer(x)
        t2 = time.perf_counter()
        dets = postprocess(outs[0], lb, self.conf_thr, classes=self.classes)
        t3 = time.perf_counter()

        reports = []
        sc = self.scenario(tel, rates)
        geo = Geolocator(sc)
        for d in dets:
            th, pix_cov = sc.theta_from_raw_pixel(d.ground_point(self.ground_point), d.pixel_covariance())
            Sigma = self._Sigma.copy()
            i = IDX["u"]
            Sigma[i:i + 2, i:i + 2] = pix_cov
            try:
                est = propagate(geo, th, Sigma)
            except (GeolocationError, ValueError):
                continue  # LOS above horizon / off the DEM
            reports.append(TargetReport(d, est.lat, est.lon, est.h, est.cov_ned, est.ellipse(0.95).as_dict(),
                                        circular_error(est.cov_ne, 0.9), est.slant_range))
        t4 = time.perf_counter()

        T["preprocess"] = (t1 - t0) * 1e3
        T["inference_wall"] = (t2 - t1) * 1e3
        for k, v in gpu_t.items():
            T[f"gpu_{k}"] = v
        T["postprocess"] = (t3 - t2) * 1e3
        T["geolocation"] = (t4 - t3) * 1e3
        T["pipeline"] = (t4 - t0) * 1e3
        if t_capture is not None:
            T["end_to_end"] = (t4 - t_capture) * 1e3
        return FrameResult(tel.t, reports, T)
