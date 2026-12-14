"""Uncertainty propagation for target geolocation.

Three estimators of the target covariance, all driven by the same nonlinear
model `Geolocator.geolocate(theta)`:

1. First-order (law of propagation of variances): C_T = J Sigma J^T with the
   analytic Jacobian -- cheap enough to run per detection in real time.
2. Unscented transform -- 2n+1 deterministic sigma points, captures
   second-order effects (curvature of the LOS/terrain intersection).
3. Monte Carlo -- the reference; used offline to validate 1 and 2.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ellipse import circular_error, error_ellipse, vertical_error
from .geodesy import LocalFrame
from .geolocation import IDX, N_PARAMS, PARAM_GROUPS, PARAM_NAMES, GeolocationError, Geolocator


@dataclass
class ErrorModel:
    """1-sigma input uncertainties. Angles in degrees here for readability."""

    pos_horizontal_m: float = 2.0
    pos_vertical_m: float = 3.0
    roll_deg: float = 0.10
    pitch_deg: float = 0.10
    yaw_deg: float = 0.50
    gimbal_pan_deg: float = 0.05
    gimbal_tilt_deg: float = 0.05
    gimbal_roll_deg: float = 0.05
    boresight_deg: tuple = (0.03, 0.03, 0.03)
    pixel_px: float = 2.0
    fx_px: float = 3.0
    fy_px: float = 3.0
    cx_px: float = 2.0
    cy_px: float = 2.0
    dem_m: float = 5.0
    time_offset_s: float = 0.010
    # optional full override of selected 2x2 / 3x3 blocks, e.g. pixel covariance
    pixel_cov: np.ndarray | None = field(default=None, repr=False)

    # Presets ---------------------------------------------------------
    @classmethod
    def mems_ins(cls, **kw):
        """Small tactical UAV: MEMS AHRS + single-frequency GNSS."""
        base = dict(pos_horizontal_m=2.5, pos_vertical_m=4.0, roll_deg=0.2, pitch_deg=0.2,
                    yaw_deg=1.0, time_offset_s=0.02)
        base.update(kw)
        return cls(**base)

    @classmethod
    def tactical_ins(cls, **kw):
        """FOG/RLG tactical-grade INS + GNSS (MALE-class payload)."""
        base = dict(pos_horizontal_m=1.0, pos_vertical_m=1.5, roll_deg=0.02, pitch_deg=0.02,
                    yaw_deg=0.05, gimbal_pan_deg=0.01, gimbal_tilt_deg=0.01, gimbal_roll_deg=0.01,
                    boresight_deg=(0.01, 0.01, 0.01), time_offset_s=0.002)
        base.update(kw)
        return cls(**base)

    def sigmas(self) -> np.ndarray:
        d2r = np.deg2rad
        s = np.zeros(N_PARAMS)
        s[IDX["pos_n"]] = s[IDX["pos_e"]] = self.pos_horizontal_m
        s[IDX["pos_d"]] = self.pos_vertical_m
        s[IDX["roll"]], s[IDX["pitch"]], s[IDX["yaw"]] = d2r([self.roll_deg, self.pitch_deg, self.yaw_deg])
        s[IDX["gimbal_pan"]], s[IDX["gimbal_tilt"]], s[IDX["gimbal_roll"]] = d2r(
            [self.gimbal_pan_deg, self.gimbal_tilt_deg, self.gimbal_roll_deg])
        s[IDX["boresight_x"]:IDX["boresight_z"] + 1] = d2r(np.asarray(self.boresight_deg, float))
        s[IDX["u"]] = s[IDX["v"]] = self.pixel_px
        s[IDX["fx"]], s[IDX["fy"]], s[IDX["cx"]], s[IDX["cy"]] = self.fx_px, self.fy_px, self.cx_px, self.cy_px
        s[IDX["dem_bias"]] = self.dem_m
        s[IDX["time_offset"]] = self.time_offset_s
        return s

    def covariance(self) -> np.ndarray:
        C = np.diag(self.sigmas() ** 2)
        if self.pixel_cov is not None:
            i = IDX["u"]
            C[i:i + 2, i:i + 2] = np.asarray(self.pixel_cov, float)
        return C


@dataclass
class TargetEstimate:
    lat: float
    lon: float
    h: float
    cov_ned: np.ndarray            # 3x3, in the target's local NED frame
    jacobian: np.ndarray           # 3 x N_PARAMS, reference (UAV) NED frame
    slant_range: float
    depression_deg: float
    incidence_deg: float

    @property
    def cov_ne(self):
        return self.cov_ned[:2, :2]

    def ellipse(self, confidence=0.95):
        return error_ellipse(self.cov_ne, confidence)

    def summary(self):
        e95 = self.ellipse(0.95)
        return {
            "lat": self.lat, "lon": self.lon, "h": self.h,
            "slant_range_m": self.slant_range, "depression_deg": self.depression_deg,
            "incidence_deg": self.incidence_deg,
            "sigma_n_m": float(np.sqrt(self.cov_ned[0, 0])),
            "sigma_e_m": float(np.sqrt(self.cov_ned[1, 1])),
            "sigma_d_m": float(np.sqrt(self.cov_ned[2, 2])),
            "corr_ne": float(self.cov_ned[0, 1] / np.sqrt(self.cov_ned[0, 0] * self.cov_ned[1, 1])),
            "ellipse95": e95.as_dict(),
            "CEP50_m": circular_error(self.cov_ne, 0.5),
            "CE90_m": circular_error(self.cov_ne, 0.9),
            "LE90_m": vertical_error(self.cov_ned[2, 2], 0.9),
        }


def to_target_frame(geo: Geolocator, lat, lon):
    return geo.frame.rotation_to_local(lat, lon)


def propagate(geo: Geolocator, theta, Sigma) -> TargetEstimate:
    """First-order covariance propagation with the analytic Jacobian."""
    J, res = geo.jacobian(theta)
    C_ref = J @ Sigma @ J.T
    Rt = to_target_frame(geo, res.lat, res.lon)
    return TargetEstimate(res.lat, res.lon, res.h, Rt @ C_ref @ Rt.T, J,
                          res.slant_range, res.depression_deg, res.incidence_deg)


def error_budget(J, Sigma, groups=PARAM_GROUPS, R_target=None):
    """Per-group contribution J_g Sigma_gg J_g^T (valid for block-diagonal Sigma).

    Returns {group: 3x3 covariance} in the target frame (if R_target given)."""
    out = {}
    for name, members in groups.items():
        idx = [IDX[m] for m in members]
        others = np.setdiff1d(np.arange(N_PARAMS), idx)
        if np.any(np.abs(Sigma[np.ix_(idx, others)]) > 0):
            raise ValueError(f"Sigma couples group '{name}' with other groups; budget is not additive")
        C = J[:, idx] @ Sigma[np.ix_(idx, idx)] @ J[:, idx].T
        out[name] = C if R_target is None else R_target @ C @ R_target.T
    return out


def monte_carlo(geo: Geolocator, theta, Sigma, n=5000, seed=0, return_failures=False):
    """Samples of the target position, in the nominal target's local NED frame,
    relative to the nominal solution."""
    rng = np.random.default_rng(seed)
    nominal = geo.geolocate(theta)
    Rt = to_target_frame(geo, nominal.lat, nominal.lon)
    L = np.linalg.cholesky(Sigma + 1e-30 * np.eye(N_PARAMS))
    out, fails = [], 0
    for _ in range(n):
        th = theta + L @ rng.standard_normal(N_PARAMS)
        try:
            out.append(Rt @ (geo.geolocate(th).ned - nominal.ned))
        except (GeolocationError, ValueError):
            fails += 1
    out = np.array(out)
    return (out, fails) if return_failures else out


def unscented(geo: Geolocator, theta, Sigma, alpha=1.0, beta=2.0, kappa=0.0):
    """Scaled unscented transform. Returns (mean offset, covariance) in the
    nominal target frame, relative to the nominal solution."""
    n = N_PARAMS
    lam = alpha ** 2 * (n + kappa) - n
    S = np.linalg.cholesky((n + lam) * Sigma + 1e-30 * np.eye(n))
    pts = [theta] + [theta + S[:, i] for i in range(n)] + [theta - S[:, i] for i in range(n)]
    Wm = np.full(2 * n + 1, 1.0 / (2 * (n + lam)))
    Wc = Wm.copy()
    Wm[0] = lam / (n + lam)
    Wc[0] = Wm[0] + (1 - alpha ** 2 + beta)
    nominal = geo.geolocate(theta)
    Rt = to_target_frame(geo, nominal.lat, nominal.lon)
    Y = np.array([Rt @ (geo.geolocate(p).ned - nominal.ned) for p in pts])
    mu = Wm @ Y
    D = Y - mu
    return mu, (Wc[:, None] * D).T @ D


def sample_covariance(samples):
    return np.cov(samples.T)


__all__ = [
    "ErrorModel", "TargetEstimate", "propagate", "error_budget", "monte_carlo",
    "unscented", "sample_covariance", "PARAM_NAMES", "LocalFrame",
]
