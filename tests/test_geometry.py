import numpy as np
import pytest

from uavgeo import FlatDEM, Geolocator, GridDEM, PinholeCamera, Scenario
from uavgeo.geodesy import LocalFrame, ecef_to_geodetic, geodetic_to_ecef
from uavgeo.geolocation import IDX, N_PARAMS
from uavgeo.rotations import chain_with_derivatives, euler_zyx, matrix_to_euler_zyx

D2R = np.deg2rad
LAT0, LON0 = 39.9, 32.8


def test_geodetic_ecef_roundtrip():
    lat = np.array([0.0, 39.9, -45.0, 89.0])
    lon = np.array([0.0, 32.8, 170.0, -60.0])
    h = np.array([0.0, 2500.0, -50.0, 10000.0])
    la, lo, hh = ecef_to_geodetic(geodetic_to_ecef(lat, lon, h))
    assert np.allclose(la, lat, atol=1e-10)
    assert np.allclose(lo, lon, atol=1e-10)
    assert np.allclose(hh, h, atol=1e-4)


def test_local_frame_axes():
    f = LocalFrame(LAT0, LON0, 1000.0)
    # 1 km north -> latitude increases, ~same longitude; down -> lower height
    la, lo, h = f.ned_to_geodetic(np.array([[1000.0, 0, 0], [0, 0, 100.0]]))
    assert la[0] > LAT0 and abs(lo[0] - LON0) < 1e-9
    assert abs(h[1] - 900.0) < 1e-6
    ned = f.geodetic_to_ned(la, lo, h)
    assert np.allclose(ned, [[1000.0, 0, 0], [0, 0, 100.0]], atol=1e-6)


def test_euler_roundtrip_and_derivatives():
    y, p, r = 0.7, -0.3, 0.2
    assert np.allclose(matrix_to_euler_zyx(euler_zyx(y, p, r)), (y, p, r))
    factors = [("z", y, "y"), ("y", p, "p"), ("x", r, "r")]
    R, dR = chain_with_derivatives(factors)
    eps = 1e-7
    for name, k in (("y", 0), ("p", 1), ("r", 2)):
        a = [y, p, r]
        a[k] += eps
        Rp = euler_zyx(*a)
        assert np.allclose((Rp - R) / eps, dR[name], atol=1e-6)


def test_distortion_roundtrip():
    cam = PinholeCamera.from_fov(60, 1280, 720, dist=[-0.25, 0.08, 0.001, -0.0005, -0.01])
    uv = np.array([[10.0, 10.0], [640, 360], [1270, 700], [300, 600]])
    back = cam.normalized_to_pixel(cam.pixel_to_normalized(uv))
    assert np.allclose(back, uv, atol=1e-6)


def _scenario(dem, tilt=-35.0):
    cam = PinholeCamera.from_fov(30, 1920, 1080)
    return Scenario(LAT0, LON0, 2500.0, D2R(2), D2R(-1), D2R(40), D2R(10), D2R(tilt), cam, dem,
                    boresight=(D2R(0.1), D2R(-0.05), D2R(0.2)),
                    velocity_ned=(25, 20, -1), attitude_rates=(0.02, 0.01, 0.03), gimbal_rates=(0.01, -0.02, 0))


@pytest.mark.parametrize("dem", [FlatDEM(900.0), GridDEM.synthetic_hills(LAT0, LON0, half_size_m=8000)])
@pytest.mark.parametrize("uv", [(960, 540), (100, 80), (1800, 1000)])
def test_collinearity_inverse_is_exact(dem, uv):
    """Monoplotting then forward collinearity must give the pixel back, and
    the point must lie on the DEM."""
    sc = _scenario(dem)
    g = Geolocator(sc)
    th = sc.theta(*uv)
    th[IDX["time_offset"]] = 0.004
    r = g.geolocate(th)
    assert np.allclose(g.project(th, r.ned)[0], uv, atol=1e-6)
    assert abs(r.h - float(dem.height(r.lat, r.lon))) < 1e-4


def test_nadir_flat_simple_geometry():
    """Straight down over flat ground: target directly below, offset pixel maps
    to h_agl * x_n metres (pinhole similar triangles)."""
    cam = PinholeCamera.from_fov(40, 1000, 1000)
    sc = Scenario(LAT0, LON0, 1500.0, 0, 0, 0, 0, D2R(-90), cam, FlatDEM(500.0))
    g = Geolocator(sc)
    r = g.geolocate(sc.theta(cam.cx, cam.cy))
    assert np.allclose(r.ned[:2], 0, atol=1e-3)
    assert abs(r.slant_range - 1000.0) < 0.1  # curvature: sub-decimetre at nadir
    du = 100.0
    r2 = g.geolocate(sc.theta(cam.cx + du, cam.cy))
    # image right = body right = east for yaw 0 looking down
    assert abs(r2.ned[1] - 1000.0 * du / cam.fx) < 0.05
    assert abs(r2.ned[0]) < 0.05


def test_analytic_jacobian_matches_numeric():
    dem = GridDEM.synthetic_hills(LAT0, LON0, half_size_m=8000)
    sc = _scenario(dem)
    g = Geolocator(sc)
    th = sc.theta(1300, 300)
    Ja, _ = g.jacobian(th)
    Jn = g.jacobian_numeric(th)
    assert Ja.shape == (3, N_PARAMS)
    scale = np.abs(Jn).max(axis=0) + 1e-9
    assert np.all(np.abs(Ja - Jn).max(axis=0) / scale < 1e-4)


def test_upward_ray_raises():
    from uavgeo import GeolocationError

    sc = _scenario(FlatDEM(900.0), tilt=+10.0)
    with pytest.raises(GeolocationError):
        Geolocator(sc, max_range=5000).geolocate(sc.theta(960, 540))
