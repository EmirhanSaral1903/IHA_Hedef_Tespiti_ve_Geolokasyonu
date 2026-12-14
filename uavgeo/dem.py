"""Digital elevation models.

Every DEM returns *ellipsoidal* heights (WGS-84). Most public DEMs (SRTM,
Copernicus GLO-30, ASTER) are orthometric heights referenced to EGM96/EGM2008;
add the geoid undulation N (h = H + N) when loading them. In Turkey N is
about +30 to +40 m, so forgetting it is a ~35 m vertical bias that maps into a
horizontal error of 35 m / tan(depression angle) -- a classic monoplotting bug.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geodesy import meridian_radius, prime_vertical_radius


class DEM:
    sigma: float = 0.0  # 1-sigma vertical accuracy (m)

    def height(self, lat_deg, lon_deg):
        raise NotImplementedError

    def gradient(self, lat_deg, lon_deg):
        """Terrain slope (dh/dNorth, dh/dEast) in metres per metre."""
        raise NotImplementedError

    @property
    def height_range(self):
        raise NotImplementedError


@dataclass
class FlatDEM(DEM):
    h: float = 0.0
    sigma: float = 0.0

    def height(self, lat_deg, lon_deg):
        return np.full(np.broadcast(np.asarray(lat_deg), np.asarray(lon_deg)).shape, self.h, dtype=float)

    def gradient(self, lat_deg, lon_deg):
        return 0.0, 0.0

    @property
    def height_range(self):
        return self.h, self.h


class GridDEM(DEM):
    """Regular lat/lon grid with bilinear interpolation.

    heights[i, j] is the height at (lat0 + i*dlat, lon0 + j*dlon).
    """

    def __init__(self, lat0, lon0, dlat, dlon, heights, sigma=0.0):
        self.lat0, self.lon0 = float(lat0), float(lon0)
        self.dlat, self.dlon = float(dlat), float(dlon)
        self.heights = np.asarray(heights, dtype=float)
        self.sigma = float(sigma)
        self._hmin = float(np.nanmin(self.heights))
        self._hmax = float(np.nanmax(self.heights))

    @property
    def height_range(self):
        return self._hmin, self._hmax

    @property
    def lats(self):
        return self.lat0 + self.dlat * np.arange(self.heights.shape[0])

    @property
    def lons(self):
        return self.lon0 + self.dlon * np.arange(self.heights.shape[1])

    def _cell(self, lat_deg, lon_deg):
        fi = (np.asarray(lat_deg, dtype=float) - self.lat0) / self.dlat
        fj = (np.asarray(lon_deg, dtype=float) - self.lon0) / self.dlon
        ni, nj = self.heights.shape
        if np.any((fi < 0) | (fi > ni - 1) | (fj < 0) | (fj > nj - 1)):
            raise ValueError("point outside DEM extent")
        i = np.clip(np.floor(fi).astype(int), 0, ni - 2)
        j = np.clip(np.floor(fj).astype(int), 0, nj - 2)
        return i, j, fi - i, fj - j

    def height(self, lat_deg, lon_deg):
        i, j, a, b = self._cell(lat_deg, lon_deg)
        H = self.heights
        return (
            H[i, j] * (1 - a) * (1 - b)
            + H[i + 1, j] * a * (1 - b)
            + H[i, j + 1] * (1 - a) * b
            + H[i + 1, j + 1] * a * b
        )

    def gradient(self, lat_deg, lon_deg):
        i, j, a, b = self._cell(lat_deg, lon_deg)
        H = self.heights
        dh_da = (H[i + 1, j] - H[i, j]) * (1 - b) + (H[i + 1, j + 1] - H[i, j + 1]) * b
        dh_db = (H[i, j + 1] - H[i, j]) * (1 - a) + (H[i + 1, j + 1] - H[i + 1, j]) * a
        lat = np.deg2rad(lat_deg)
        h = self.height(lat_deg, lon_deg)
        m_per_dlat = np.deg2rad(self.dlat) * (meridian_radius(lat) + h)
        m_per_dlon = np.deg2rad(self.dlon) * (prime_vertical_radius(lat) + h) * np.cos(lat)
        return dh_da / m_per_dlat, dh_db / m_per_dlon

    # ------------------------------------------------------------ factories
    @classmethod
    def from_function(cls, center_lat, center_lon, fn, half_size_m=6000.0, spacing_m=30.0,
                      ref_height=900.0, sigma=5.0):
        """Grid sampled from fn(north_m, east_m) -> height around a centre."""
        lat_c = np.deg2rad(center_lat)
        dlat = np.rad2deg(spacing_m / (meridian_radius(lat_c) + ref_height))
        dlon = np.rad2deg(spacing_m / ((prime_vertical_radius(lat_c) + ref_height) * np.cos(lat_c)))
        n = int(2 * half_size_m / spacing_m) + 1
        y = (np.arange(n) - n // 2) * spacing_m  # north
        x = (np.arange(n) - n // 2) * spacing_m  # east
        X, Y = np.meshgrid(x, y)
        Z = fn(Y, X)
        return cls(center_lat - dlat * (n // 2), center_lon - dlon * (n // 2), dlat, dlon, Z, sigma)

    @classmethod
    def synthetic_hills(cls, center_lat, center_lon, half_size_m=6000.0, spacing_m=30.0,
                        base_height=850.0, n_hills=14, max_hill=350.0, seed=7, sigma=5.0):
        """Smooth, reproducible relief (Gaussian hills + gentle ramp) on a
        ~30 m grid, i.e. SRTM/GLO-30-like sampling."""
        rng = np.random.default_rng(seed)
        hills = [(*rng.uniform(-half_size_m, half_size_m, 2), rng.uniform(500, 1800),
                  rng.uniform(-0.3, 1.0) * max_hill) for _ in range(n_hills)]

        def fn(N, E):
            Z = base_height + 0.01 * E + 0.006 * N
            for cx, cy, s, amp in hills:
                Z = Z + amp * np.exp(-((E - cx) ** 2 + (N - cy) ** 2) / (2 * s * s))
            return Z

        return cls.from_function(center_lat, center_lon, fn, half_size_m, spacing_m, base_height, sigma)

    @classmethod
    def plane(cls, center_lat, center_lon, slope_deg, uphill_azimuth_deg, base_height=900.0,
              half_size_m=15000.0, spacing_m=60.0, sigma=5.0):
        """Inclined plane rising towards `uphill_azimuth_deg` (clockwise from N)."""
        g = np.tan(np.deg2rad(slope_deg))
        a = np.deg2rad(uphill_azimuth_deg)
        fn = lambda N, E: base_height + g * (N * np.cos(a) + E * np.sin(a))  # noqa: E731
        return cls.from_function(center_lat, center_lon, fn, half_size_m, spacing_m, base_height, sigma)

    @classmethod
    def from_geotiff(cls, path, geoid_undulation=0.0, sigma=5.0):
        """Load a north-up EPSG:4326 GeoTIFF (e.g. SRTM / Copernicus GLO-30).

        geoid_undulation: N in metres (EGM96/EGM2008), added to convert
        orthometric to ellipsoidal heights. Requires `rasterio`.
        """
        import rasterio  # optional dependency

        with rasterio.open(path) as ds:
            if ds.crs is not None and ds.crs.to_epsg() != 4326:
                raise ValueError("reproject the DEM to EPSG:4326 first (gdalwarp -t_srs EPSG:4326)")
            data = ds.read(1).astype(float)
            if ds.nodata is not None:
                data[data == ds.nodata] = np.nan
            t = ds.transform
            # pixel centres; rows go north->south in GeoTIFFs -> flip
            lon0 = t.c + 0.5 * t.a
            lat_top = t.f + 0.5 * t.e
            dlat = -t.e
            lat0 = lat_top - dlat * (data.shape[0] - 1)
            return cls(lat0, lon0, dlat, t.a, data[::-1] + geoid_undulation, sigma)
