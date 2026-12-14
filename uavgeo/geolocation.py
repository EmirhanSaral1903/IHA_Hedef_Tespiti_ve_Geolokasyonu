"""Collinearity-based target geolocation (monoplotting) with a DEM.

The whole measurement model is written as a single function of a parameter
vector theta, so the *same* code path is used for the nominal solution, the
analytic Jacobian (first-order covariance propagation), Monte Carlo and the
unscented transform.

Collinearity (photogrammetric form). With camera centre X0 = (N0, E0, D0) in the
local NED frame and M = R_nc^T (rows m_i), a ground point X maps to the ideal
(distortion-free) pixel

    u = cx + fx * m_1 . (X - X0) / m_3 . (X - X0)
    v = cy + fy * m_2 . (X - X0) / m_3 . (X - X0)

Inverting it for a single image leaves one degree of freedom (the scale along
the ray), so the ground point is X = X0 + s * R_nc @ [(u-cx)/fx, (v-cy)/fy, 1]^T
and s is fixed by intersecting the ray with the terrain h_ellipsoid(X) = DEM(X).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

from .camera import PinholeCamera
from .dem import DEM, GridDEM
from .geodesy import LocalFrame, ecef_to_ned_matrix
from .rotations import R_GC, chain_with_derivatives

PARAM_NAMES = [
    "pos_n", "pos_e", "pos_d",                     # GNSS antenna/camera centre (m, NED)
    "roll", "pitch", "yaw",                         # platform attitude (rad)
    "gimbal_pan", "gimbal_tilt", "gimbal_roll",     # gimbal encoder angles (rad)
    "boresight_x", "boresight_y", "boresight_z",    # sensor mounting misalignment (rad)
    "u", "v",                                       # ideal (undistorted) target pixel
    "fx", "fy", "cx", "cy",                         # interior orientation (px)
    "dem_bias",                                     # terrain height error (m)
    "time_offset",                                  # image/telemetry sync error (s)
]
IDX = {n: i for i, n in enumerate(PARAM_NAMES)}
N_PARAMS = len(PARAM_NAMES)

PARAM_GROUPS = {
    "GNSS konumu": ["pos_n", "pos_e", "pos_d"],
    "Platform yönelimi (INS)": ["roll", "pitch", "yaw"],
    "Gimbal açıları": ["gimbal_pan", "gimbal_tilt", "gimbal_roll"],
    "Boresight": ["boresight_x", "boresight_y", "boresight_z"],
    "Piksel (tespit)": ["u", "v"],
    "İç yöneltme (kalibrasyon)": ["fx", "fy", "cx", "cy"],
    "DEM": ["dem_bias"],
    "Zaman senkronu": ["time_offset"],
}


class GeolocationError(RuntimeError):
    pass


@dataclass
class Scenario:
    """Nominal platform / sensor state at the image timestamp."""

    uav_lat: float
    uav_lon: float
    uav_h: float  # ellipsoidal height of the camera centre (m)
    roll: float
    pitch: float
    yaw: float
    gimbal_pan: float
    gimbal_tilt: float
    camera: PinholeCamera
    dem: DEM
    gimbal_roll: float = 0.0
    boresight: tuple = (0.0, 0.0, 0.0)
    velocity_ned: tuple = (0.0, 0.0, 0.0)      # m/s, for the time-sync term
    attitude_rates: tuple = (0.0, 0.0, 0.0)    # d(roll, pitch, yaw)/dt  rad/s
    gimbal_rates: tuple = (0.0, 0.0, 0.0)      # d(pan, tilt, roll)/dt   rad/s
    frame: LocalFrame = field(init=False, repr=False)

    def __post_init__(self):
        self.frame = LocalFrame(self.uav_lat, self.uav_lon, self.uav_h)

    def theta(self, u: float, v: float) -> np.ndarray:
        """Nominal parameter vector for an *ideal* pixel (u, v)."""
        c = self.camera
        th = np.zeros(N_PARAMS)
        th[IDX["roll"]], th[IDX["pitch"]], th[IDX["yaw"]] = self.roll, self.pitch, self.yaw
        th[IDX["gimbal_pan"]], th[IDX["gimbal_tilt"]], th[IDX["gimbal_roll"]] = (
            self.gimbal_pan, self.gimbal_tilt, self.gimbal_roll)
        th[IDX["boresight_x"]:IDX["boresight_z"] + 1] = self.boresight
        th[IDX["u"]], th[IDX["v"]] = u, v
        th[IDX["fx"]], th[IDX["fy"]], th[IDX["cx"]], th[IDX["cy"]] = c.fx, c.fy, c.cx, c.cy
        return th

    def theta_from_raw_pixel(self, uv_raw, pixel_cov_raw=None):
        """Undistort a detector pixel and (optionally) push its 2x2 covariance
        through the undistortion Jacobian. Returns (theta, pixel_cov_ideal)."""
        uv_raw = np.asarray(uv_raw, dtype=float)
        uv = self.camera.undistort_pixel(uv_raw)
        cov = None
        if pixel_cov_raw is not None:
            h = 0.5
            Ju = np.empty((2, 2))
            for k in range(2):
                d = np.zeros(2)
                d[k] = h
                Ju[:, k] = (self.camera.undistort_pixel(uv_raw + d) - self.camera.undistort_pixel(uv_raw - d)) / (2 * h)
            cov = Ju @ np.asarray(pixel_cov_raw) @ Ju.T
        return self.theta(*uv), cov


@dataclass
class GeoResult:
    ned: np.ndarray          # target in the UAV-anchored NED frame (m)
    lat: float
    lon: float
    h: float
    slant_range: float
    ray_unit: np.ndarray     # line of sight, NED
    normal: np.ndarray       # gradient of the terrain constraint, NED
    depression_deg: float    # LOS angle below the local horizontal
    incidence_deg: float     # angle between LOS and terrain normal


class Geolocator:
    def __init__(self, scenario: Scenario, max_range: float = 40000.0):
        self.sc = scenario
        self.frame = scenario.frame
        self.max_range = max_range
        dem = scenario.dem
        if isinstance(dem, GridDEM):
            self.step = max(5.0, 0.5 * np.deg2rad(dem.dlat) * 6.37e6)
        else:
            self.step = 100.0

    # ------------------------------------------------------------ helpers
    def effective(self, th):
        """Apply the time-synchronisation offset to pose and gimbal angles."""
        th = np.array(th, dtype=float)
        dt = th[IDX["time_offset"]]
        if dt != 0.0:
            th[0:3] += np.asarray(self.sc.velocity_ned) * dt
            th[3:6] += np.asarray(self.sc.attitude_rates) * dt
            th[6:9] += np.asarray(self.sc.gimbal_rates) * dt
        return th

    @staticmethod
    def rotation(th):
        """R_nc and its derivatives w.r.t. the 9 angular parameters."""
        g = lambda n: th[IDX[n]]  # noqa: E731
        factors = [
            ("z", g("yaw"), "yaw"), ("y", g("pitch"), "pitch"), ("x", g("roll"), "roll"),
            ("z", g("gimbal_pan"), "gimbal_pan"), ("y", g("gimbal_tilt"), "gimbal_tilt"),
            ("x", g("gimbal_roll"), "gimbal_roll"),
            (None, R_GC, None),
            ("z", g("boresight_z"), "boresight_z"), ("y", g("boresight_y"), "boresight_y"),
            ("x", g("boresight_x"), "boresight_x"),
        ]
        return chain_with_derivatives(factors)

    @staticmethod
    def ray_camera(th):
        return np.array([
            (th[IDX["u"]] - th[IDX["cx"]]) / th[IDX["fx"]],
            (th[IDX["v"]] - th[IDX["cy"]]) / th[IDX["fy"]],
            1.0,
        ])

    # ------------------------------------------------------ collinearity
    def project(self, th, ground_ned):
        """Forward collinearity: NED ground point(s) -> ideal pixel(s)."""
        th = self.effective(th)
        R, _ = self.rotation(th)
        p_c = (np.atleast_2d(ground_ned) - th[0:3]) @ R  # = (R^T (X-X0))^T
        if np.any(p_c[:, 2] <= 0):
            raise GeolocationError("point behind the camera")
        u = th[IDX["cx"]] + th[IDX["fx"]] * p_c[:, 0] / p_c[:, 2]
        v = th[IDX["cy"]] + th[IDX["fy"]] * p_c[:, 1] / p_c[:, 2]
        return np.stack([u, v], axis=-1)

    def _terrain_gap(self, pts, dem_bias):
        lat, lon, h = self.frame.ned_to_geodetic(pts)
        return h - (self.sc.dem.height(lat, lon) + dem_bias)

    def intersect(self, origin, ray, dem_bias=0.0):
        """First intersection of origin + s*ray_unit with the DEM.

        Coarse march at ~half the DEM posting starting from a guaranteed lower
        bound on s, then Brent's method on the bracketing interval. Earth
        curvature is handled exactly because heights are computed through
        ECEF -> geodetic conversion, not in a flat tangent plane.
        """
        d = ray / np.linalg.norm(ray)
        g0 = float(self._terrain_gap(origin[None], dem_bias)[0])
        if g0 <= 0:
            raise GeolocationError("camera is below the terrain surface")
        _, hmax = self.sc.dem.height_range
        _, _, h0 = self.frame.ned_to_geodetic(origin[None])
        s_lo = 0.0
        if d[2] > 1e-9:
            s_lo = max(0.0, (float(h0[0]) - (hmax + dem_bias)) / d[2] - 1.0)
        s_prev, g_prev = s_lo, float(self._terrain_gap((origin + s_lo * d)[None], dem_bias)[0])
        if g_prev <= 0:  # numerical corner case: restart from the camera
            s_prev, g_prev = 0.0, g0
        chunk = 256
        while s_prev < self.max_range:
            s = s_prev + self.step * np.arange(1, chunk + 1)
            g = self._terrain_gap(origin + s[:, None] * d, dem_bias)
            hit = np.nonzero(g <= 0)[0]
            if hit.size:
                k = hit[0]
                a, ga = (s_prev, g_prev) if k == 0 else (s[k - 1], g[k - 1])
                b = s[k]
                f = lambda t: float(self._terrain_gap((origin + t * d)[None], dem_bias)[0])  # noqa: E731
                s_hit = brentq(f, a, b, xtol=1e-6, rtol=1e-12)
                return s_hit, d
            s_prev, g_prev = s[-1], g[-1]
        raise GeolocationError("line of sight does not intersect the terrain within max_range")

    def geolocate(self, th) -> GeoResult:
        th_e = self.effective(th)
        R, _ = self.rotation(th_e)
        r = R @ self.ray_camera(th_e)
        origin = th_e[0:3]
        s, d = self.intersect(origin, r, th_e[IDX["dem_bias"]])
        T = origin + s * d
        lat, lon, h = (float(x[0]) for x in self.frame.ned_to_geodetic(T[None]))
        n = self.constraint_normal(lat, lon)
        # local vertical at the target, expressed in the reference frame
        up_ref = -self.frame.rotation_to_local(lat, lon).T[:, 2]
        depression = np.degrees(np.arcsin(np.clip(-d @ up_ref, -1, 1)))
        incidence = np.degrees(np.arccos(np.clip(-d @ n / np.linalg.norm(n), -1, 1)))
        return GeoResult(T, lat, lon, h, float(s), d, n, float(depression), float(incidence))

    def constraint_normal(self, lat, lon):
        """Gradient of g(X) = h_ell(X) - DEM(X) in the reference NED frame.

        grad h_ell is the ellipsoid normal at X (exact); the DEM part is the
        terrain slope along the target's local north/east axes."""
        R_T = ecef_to_ned_matrix(lat, lon)
        n_T, e_T, d_T = R_T
        gn, ge = self.sc.dem.gradient(lat, lon)
        grad_ecef = -d_T - float(gn) * n_T - float(ge) * e_T
        return self.frame.R @ grad_ecef

    # ---------------------------------------------------------- Jacobians
    def jacobian(self, th):
        """Analytic Jacobian dT/dtheta (3 x N_PARAMS) in the reference NED frame.

        Implicit differentiation of T = X0 + s r subject to g(T) = b_dem:
            dT = P (dX0 + s dr) + r / (n.r) db_dem,   P = I - r n^T / (n.r)
        where P is the oblique projection onto the terrain tangent plane along
        the line of sight. As n.r -> 0 (grazing LOS) P blows up: that is the
        geometric reason geolocation degrades at shallow depression angles.
        """
        res = self.geolocate(th)
        th_e = self.effective(th)
        R, dR = self.rotation(th_e)
        rc = self.ray_camera(th_e)
        r = R @ rc
        X0 = th_e[0:3]
        s = (res.ned - X0) @ r / (r @ r)  # scale along the *unnormalised* ray
        n = res.normal
        nr = n @ r
        P = np.eye(3) - np.outer(r, n) / nr
        J = np.zeros((3, N_PARAMS))
        J[:, 0:3] = P
        for name, dRm in dR.items():
            J[:, IDX[name]] = P @ (s * (dRm @ rc))
        u, v = th_e[IDX["u"]], th_e[IDX["v"]]
        fx, fy, cx, cy = (th_e[IDX[k]] for k in ("fx", "fy", "cx", "cy"))
        drc = {
            "u": [1 / fx, 0, 0], "v": [0, 1 / fy, 0],
            "fx": [-(u - cx) / fx ** 2, 0, 0], "fy": [0, -(v - cy) / fy ** 2, 0],
            "cx": [-1 / fx, 0, 0], "cy": [0, -1 / fy, 0],
        }
        for name, dv in drc.items():
            J[:, IDX[name]] = P @ (s * (R @ np.asarray(dv, float)))
        J[:, IDX["dem_bias"]] = r / nr
        J[:, IDX["time_offset"]] = (
            J[:, 0:3] @ np.asarray(self.sc.velocity_ned, float)
            + J[:, 3:6] @ np.asarray(self.sc.attitude_rates, float)
            + J[:, 6:9] @ np.asarray(self.sc.gimbal_rates, float)
        )
        return J, res

    def jacobian_numeric(self, th, steps=None):
        """Central finite differences through the full nonlinear model."""
        if steps is None:
            steps = np.full(N_PARAMS, 1e-6)
            steps[0:3] = 1e-3
            steps[IDX["u"]:IDX["cy"] + 1] = 1e-3
            steps[IDX["dem_bias"]] = 1e-3
            steps[IDX["time_offset"]] = 1e-5
        J = np.zeros((3, N_PARAMS))
        for k in range(N_PARAMS):
            tp, tm = th.copy(), th.copy()
            tp[k] += steps[k]
            tm[k] -= steps[k]
            J[:, k] = (self.geolocate(tp).ned - self.geolocate(tm).ned) / (2 * steps[k])
        return J

    def image_footprint(self, th, n_edge=20):
        """Ground footprint of the image border (for plotting)."""
        c = self.sc.camera
        W, H = c.width - 1, c.height - 1
        t = np.linspace(0, 1, n_edge)
        border = np.concatenate([
            np.stack([t * W, 0 * t], 1), np.stack([W + 0 * t, t * H], 1),
            np.stack([(1 - t) * W, H + 0 * t], 1), np.stack([0 * t, (1 - t) * H], 1),
        ])
        pts = []
        for uv in border:
            tt = th.copy()
            tt[IDX["u"]], tt[IDX["v"]] = uv
            try:
                pts.append(self.geolocate(tt).ned)
            except (GeolocationError, ValueError):
                continue
        return np.array(pts)
