"""Pinhole camera with Brown-Conrady distortion (OpenCV 5-parameter model)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class PinholeCamera:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))  # k1 k2 p1 p2 k3
    # 1-sigma of (fx, fy, cx, cy) from calibration, optional
    intrinsics_std: np.ndarray | None = None

    def __post_init__(self):
        self.dist = np.zeros(5) if self.dist is None else np.asarray(self.dist, dtype=float).ravel()
        if self.dist.size < 5:
            self.dist = np.pad(self.dist, (0, 5 - self.dist.size))
        if self.intrinsics_std is not None:
            self.intrinsics_std = np.asarray(self.intrinsics_std, dtype=float)

    # ------------------------------------------------------------------ ctor
    @classmethod
    def from_fov(cls, hfov_deg: float, width: int, height: int, dist=None):
        fx = 0.5 * width / np.tan(np.deg2rad(hfov_deg) / 2.0)
        return cls(fx, fx, (width - 1) / 2.0, (height - 1) / 2.0, width, height, dist)

    @classmethod
    def from_json(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        K = np.asarray(d["K"], dtype=float)
        return cls(
            K[0, 0], K[1, 1], K[0, 2], K[1, 2], int(d["width"]), int(d["height"]),
            np.asarray(d.get("dist", np.zeros(5))), d.get("intrinsics_std"),
        )

    def to_json(self, path, **extra):
        d = {
            "K": self.K.tolist(),
            "dist": self.dist.tolist(),
            "width": self.width,
            "height": self.height,
            "intrinsics_std": None if self.intrinsics_std is None else self.intrinsics_std.tolist(),
        }
        d.update(extra)
        Path(path).write_text(json.dumps(d, indent=2), encoding="utf-8")

    @property
    def K(self):
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @property
    def hfov_deg(self):
        return float(np.rad2deg(2 * np.arctan(self.width / (2 * self.fx))))

    # ------------------------------------------------------------ distortion
    def distort_normalized(self, xy):
        xy = np.asarray(xy, dtype=float)
        x, y = xy[..., 0], xy[..., 1]
        k1, k2, p1, p2, k3 = self.dist
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        return np.stack([xd, yd], axis=-1)

    def undistort_normalized(self, xyd, iterations: int = 30):
        """Iterative inverse of distort_normalized (same scheme as OpenCV)."""
        xyd = np.asarray(xyd, dtype=float)
        if not np.any(self.dist):
            return xyd.copy()
        k1, k2, p1, p2, k3 = self.dist
        x, y = xyd[..., 0].copy(), xyd[..., 1].copy()
        for _ in range(iterations):
            r2 = x * x + y * y
            radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
            dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
            dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
            x = (xyd[..., 0] - dx) / radial
            y = (xyd[..., 1] - dy) / radial
        return np.stack([x, y], axis=-1)

    # ------------------------------------------------------------ projection
    def pixel_to_normalized(self, uv, undistort: bool = True):
        uv = np.asarray(uv, dtype=float)
        xy = np.stack([(uv[..., 0] - self.cx) / self.fx, (uv[..., 1] - self.cy) / self.fy], axis=-1)
        return self.undistort_normalized(xy) if undistort else xy

    def normalized_to_pixel(self, xy, distort: bool = True):
        xy = np.asarray(xy, dtype=float)
        if distort:
            xy = self.distort_normalized(xy)
        return np.stack([self.fx * xy[..., 0] + self.cx, self.fy * xy[..., 1] + self.cy], axis=-1)

    def undistort_pixel(self, uv):
        """Distorted pixel -> ideal (distortion-free) pixel with the same K."""
        return self.normalized_to_pixel(self.pixel_to_normalized(uv, True), distort=False)

    def project_camera_points(self, p_c, distort: bool = True):
        """Camera-frame 3D points -> pixels (points must have z > 0)."""
        p_c = np.asarray(p_c, dtype=float)
        xy = p_c[..., :2] / p_c[..., 2:3]
        return self.normalized_to_pixel(xy, distort)
