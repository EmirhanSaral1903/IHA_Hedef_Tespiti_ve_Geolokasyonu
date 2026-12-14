"""Telemetry buffer: interpolate the UAV/gimbal state at an image timestamp.

Telemetry (e.g. MAVLink GLOBAL_POSITION_INT ~10-50 Hz, ATTITUDE ~50-100 Hz,
GIMBAL_DEVICE_ATTITUDE_STATUS) and video frames arrive on different clocks.
Pose is interpolated at the frame's exposure time; whatever residual offset
remains is the `time_offset` term of the error model, and its effect on the
target is v*dt + (angular rate)*dt*range.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class TelemetrySample:
    t: float
    lat: float
    lon: float
    h: float
    roll: float
    pitch: float
    yaw: float
    gimbal_pan: float
    gimbal_tilt: float
    gimbal_roll: float = 0.0
    vn: float = 0.0
    ve: float = 0.0
    vd: float = 0.0


ANGLES = ("roll", "pitch", "yaw", "gimbal_pan", "gimbal_tilt", "gimbal_roll")
LINEAR = ("lat", "lon", "h", "vn", "ve", "vd")


class TelemetryBuffer:
    def __init__(self, maxlen=2000):
        self.buf: deque[TelemetrySample] = deque(maxlen=maxlen)

    def push(self, s: TelemetrySample):
        if self.buf and s.t <= self.buf[-1].t:
            return  # drop out-of-order / duplicate samples
        self.buf.append(s)

    def at(self, t: float):
        """Interpolated state at t plus attitude/gimbal rates (rad/s)."""
        if len(self.buf) < 2:
            raise LookupError("not enough telemetry")
        ts = [s.t for s in self.buf]
        k = bisect_left(ts, t)
        k = min(max(k, 1), len(ts) - 1)
        a, b = self.buf[k - 1], self.buf[k]
        dt = b.t - a.t
        w = (t - a.t) / dt
        if w < -0.5 or w > 1.5:
            raise LookupError(f"frame time {t:.3f} outside telemetry window")
        out, rates = {"t": t}, {}
        for f in LINEAR:
            out[f] = getattr(a, f) + w * (getattr(b, f) - getattr(a, f))
        for f in ANGLES:
            d = (getattr(b, f) - getattr(a, f) + np.pi) % (2 * np.pi) - np.pi  # shortest arc
            out[f] = getattr(a, f) + w * d
            rates[f] = d / dt
        return TelemetrySample(**out), rates
