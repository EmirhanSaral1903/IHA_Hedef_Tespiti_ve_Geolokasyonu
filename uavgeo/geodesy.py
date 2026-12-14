"""WGS-84 geodesy: geodetic <-> ECEF <-> local NED.

All angles in the public API are degrees for latitude/longitude, heights are
ellipsoidal (metres above the WGS-84 ellipsoid). Functions are vectorised over
leading array dimensions.
"""
from __future__ import annotations

import numpy as np

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
WGS84_B = WGS84_A * (1.0 - WGS84_F)


def prime_vertical_radius(lat_rad):
    """N(phi): radius of curvature in the prime vertical."""
    s = np.sin(lat_rad)
    return WGS84_A / np.sqrt(1.0 - WGS84_E2 * s * s)


def meridian_radius(lat_rad):
    """M(phi): radius of curvature in the meridian."""
    s = np.sin(lat_rad)
    return WGS84_A * (1.0 - WGS84_E2) / (1.0 - WGS84_E2 * s * s) ** 1.5


def geodetic_to_ecef(lat_deg, lon_deg, h):
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    n = prime_vertical_radius(lat)
    cl = np.cos(lat)
    x = (n + h) * cl * np.cos(lon)
    y = (n + h) * cl * np.sin(lon)
    z = (n * (1.0 - WGS84_E2) + h) * np.sin(lat)
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def ecef_to_geodetic(xyz):
    """Bowring-style fixed-point iteration; sub-millimetre after 5 iterations
    for any terrestrial/airborne point."""
    xyz = np.asarray(xyz, dtype=float)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - WGS84_E2))
    for _ in range(5):
        n = prime_vertical_radius(lat)
        h = p * np.cos(lat) + z * np.sin(lat) - WGS84_A * np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
        lat = np.arctan2(z, p * (1.0 - WGS84_E2 * n / (n + h)))
    h = p * np.cos(lat) + z * np.sin(lat) - WGS84_A * np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
    return np.rad2deg(lat), np.rad2deg(lon), h


def ecef_to_ned_matrix(lat_deg, lon_deg):
    """Rotation R such that v_ned = R @ v_ecef (rows are N, E, D unit vectors)."""
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    sp, cp = np.sin(lat), np.cos(lat)
    sl, cl = np.sin(lon), np.cos(lon)
    return np.array(
        [
            [-sp * cl, -sp * sl, cp],
            [-sl, cl, 0.0],
            [-cp * cl, -cp * sl, -sp],
        ]
    )


class LocalFrame:
    """Local NED tangent frame anchored at a geodetic reference point."""

    def __init__(self, lat_deg: float, lon_deg: float, h: float):
        self.lat = float(lat_deg)
        self.lon = float(lon_deg)
        self.h = float(h)
        self.origin_ecef = geodetic_to_ecef(self.lat, self.lon, self.h)
        self.R = ecef_to_ned_matrix(self.lat, self.lon)  # ecef -> ned

    def ned_to_ecef(self, ned):
        return self.origin_ecef + np.asarray(ned, dtype=float) @ self.R

    def ecef_to_ned(self, xyz):
        return (np.asarray(xyz, dtype=float) - self.origin_ecef) @ self.R.T

    def ned_to_geodetic(self, ned):
        return ecef_to_geodetic(self.ned_to_ecef(ned))

    def geodetic_to_ned(self, lat_deg, lon_deg, h):
        return self.ecef_to_ned(geodetic_to_ecef(lat_deg, lon_deg, h))

    def rotation_to_local(self, lat_deg, lon_deg):
        """Rotation taking vectors from this frame's NED to the NED frame at
        (lat, lon). Used to express covariances in the target's own frame."""
        return ecef_to_ned_matrix(lat_deg, lon_deg) @ self.R.T
