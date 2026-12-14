"""Error ellipses / ellipsoids and circular error measures."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import chi2, norm

_GL = np.polynomial.legendre.leggauss(96)
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


@dataclass
class ErrorEllipse:
    semi_major: float      # m
    semi_minor: float      # m
    azimuth_deg: float     # major axis, clockwise from north, [0, 180)
    confidence: float
    sigma_major: float     # 1-sigma along the major axis
    sigma_minor: float

    def as_dict(self):
        return {k: float(v) for k, v in self.__dict__.items()}


def error_ellipse(cov_ne, confidence: float = 0.95) -> ErrorEllipse:
    """Confidence ellipse of a 2D Gaussian given its (N, E) covariance.

    The scale factor is sqrt(chi2_2(p)) = sqrt(-2 ln(1-p)), i.e. 2.448 for
    95 %, *not* 1.96 (that is the 1D value)."""
    cov = np.asarray(cov_ne, dtype=float)[:2, :2]
    w, V = np.linalg.eigh(0.5 * (cov + cov.T))
    w = np.clip(w, 0, None)
    k = np.sqrt(chi2.ppf(confidence, 2))
    major = V[:, 1]
    az = np.degrees(np.arctan2(major[1], major[0])) % 180.0
    return ErrorEllipse(k * np.sqrt(w[1]), k * np.sqrt(w[0]), az, confidence, np.sqrt(w[1]), np.sqrt(w[0]))


def circular_error(cov_ne, p: float = 0.5) -> float:
    """Exact radius R with P(|x| <= R) = p for x ~ N(0, cov_ne).

    CEP = circular_error(cov, 0.5), CE90 = circular_error(cov, 0.9).
    In the eigen-frame x = (s_big Z1, s_small Z2), condition on Z2:
      P(R) = 2 int_0^{R/s_small} phi(z) [2 Phi(sqrt(R^2 - s_small^2 z^2) / s_big) - 1] dz
    which stays accurate from the circular case to the degenerate 1-D limit
    (avoids the common 0.59(s1+s2) approximation, which is poor for
    elongated ellipses -- exactly the oblique-imaging case)."""
    w = np.clip(np.linalg.eigvalsh(np.asarray(cov_ne, float)[:2, :2]), 0.0, None)
    s_small, s_big = np.sqrt(w)
    if s_big == 0:
        return 0.0

    # z = zmax sin(phi) removes the sqrt end-point singularity -> smooth
    # integrand, so a fixed 96-node Gauss-Legendre rule is accurate to ~1e-10
    x, wq = _GL
    phi = 0.25 * np.pi * (x + 1.0)
    wphi = 0.25 * np.pi * wq

    def prob(R):
        zmax = 8.5 if s_small == 0 else min(R / s_small, 8.5)
        z = zmax * np.sin(phi)
        inner = np.sqrt(np.clip(R * R - (s_small * z) ** 2, 0.0, None)) / s_big
        f = np.exp(-0.5 * z * z) * _INV_SQRT_2PI * (2 * ndtr(inner) - 1) * zmax * np.cos(phi)
        return 2 * float(wphi @ f) - p

    return brentq(prob, 1e-12 * s_big, 10 * (s_big + s_small), xtol=1e-9 * s_big, rtol=1e-10)


def vertical_error(var_d: float, p: float = 0.9) -> float:
    """LE90-style two-sided linear error."""
    return float(norm.ppf(0.5 + p / 2) * np.sqrt(var_d))


def ellipsoid_axes(cov3, confidence: float = 0.95):
    w, V = np.linalg.eigh(0.5 * (cov3 + cov3.T))
    k = np.sqrt(chi2.ppf(confidence, 3))
    return k * np.sqrt(np.clip(w, 0, None))[::-1], V[:, ::-1]


def ellipse_polygon(cov_ne, center_ne=(0.0, 0.0), confidence: float = 0.95, n: int = 90):
    """Boundary points (N, E) of the confidence ellipse."""
    cov = np.asarray(cov_ne, float)[:2, :2]
    k = np.sqrt(chi2.ppf(confidence, 2))
    L = np.linalg.cholesky(cov + 1e-12 * np.eye(2))
    t = np.linspace(0, 2 * np.pi, n + 1)
    circle = np.stack([np.cos(t), np.sin(t)])
    return (np.asarray(center_ne, float)[:, None] + k * L @ circle).T


def mahalanobis_inside(samples_ne, cov_ne, confidence: float = 0.95):
    """Fraction of samples inside the ellipse (empirical coverage)."""
    inv = np.linalg.inv(np.asarray(cov_ne, float)[:2, :2])
    d2 = np.einsum("ni,ij,nj->n", samples_ne, inv, samples_ne)
    return float(np.mean(d2 <= chi2.ppf(confidence, 2)))


def ellipse_geojson(frame_target, lat, lon, h, cov_ne, confidence=0.95, properties=None):
    """GeoJSON polygon of the ellipse around (lat, lon), using the target's
    own tangent frame (frame_target: LocalFrame at the target)."""
    pts = ellipse_polygon(cov_ne, confidence=confidence)
    ned = np.column_stack([pts, np.zeros(len(pts))])
    la, lo, _ = frame_target.ned_to_geodetic(ned)
    coords = [[float(b), float(a)] for a, b in zip(la, lo)]
    feat = {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [coords]},
        "properties": {"lat": lat, "lon": lon, "h": h, "confidence": confidence, **(properties or {})},
    }
    return json.dumps({"type": "FeatureCollection", "features": [feat]}, indent=1)
