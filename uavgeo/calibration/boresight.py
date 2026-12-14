"""Boresight (sensor-to-gimbal misalignment) calibration from ground control points.

Intrinsics tell where a pixel looks *inside* the camera; boresight tells how the
camera is mounted on the gimbal. A 0.1 deg residual misalignment at 3 km slant
range is ~5 m on the ground, so it must be estimated, not assumed zero.

Model: for each observation k, collinearity predicts the pixel of a surveyed
GCP from the recorded pose; the three small boresight angles b are shared by all
observations. Solved by Gauss-Newton / LM (scipy least_squares) with the
covariance (J^T J)^-1 * s^2 of the estimate, which then becomes the boresight
term of the geolocation error model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from ..geolocation import IDX, Geolocator


@dataclass
class BoresightObservation:
    geolocator: Geolocator     # carries the recorded UAV pose for that frame
    theta: np.ndarray          # nominal parameter vector of that frame
    gcp_ned: np.ndarray        # GCP in the frame's local NED (m)
    uv: np.ndarray             # measured (undistorted) pixel of the GCP


@dataclass
class BoresightResult:
    angles_rad: np.ndarray     # (bx, by, bz)
    cov: np.ndarray            # 3x3
    rms_px: float
    residuals: np.ndarray

    @property
    def sigma_deg(self):
        return np.degrees(np.sqrt(np.diag(self.cov)))


def _residuals(b, obs):
    res = []
    for o in obs:
        th = o.theta.copy()
        th[IDX["boresight_x"]:IDX["boresight_z"] + 1] = b
        res.append(o.geolocator.project(th, o.gcp_ned)[0] - o.uv)
    return np.concatenate(res)


def estimate_boresight(observations, x0=(0.0, 0.0, 0.0)) -> BoresightResult:
    sol = least_squares(_residuals, np.asarray(x0, float), args=(observations,), method="lm",
                        x_scale=1e-3)
    r = sol.fun
    dof = max(1, r.size - 3)
    s2 = float(r @ r) / dof
    JtJ = sol.jac.T @ sol.jac
    cov = s2 * np.linalg.inv(JtJ)
    return BoresightResult(sol.x, cov, float(np.sqrt(np.mean(r ** 2))), r.reshape(-1, 2))
