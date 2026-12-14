import numpy as np
import pytest

from uavgeo import ErrorModel, FlatDEM, Geolocator, GridDEM, PinholeCamera, Scenario
from uavgeo.covariance import error_budget, monte_carlo, propagate, unscented
from uavgeo.ellipse import circular_error, error_ellipse, mahalanobis_inside, vertical_error
from uavgeo.geolocation import IDX

D2R = np.deg2rad
LAT0, LON0 = 39.9, 32.8


def test_ellipse_axes_and_azimuth():
    # sigma 10 m along azimuth 30 deg, 4 m across
    a = D2R(30)
    v1 = np.array([np.cos(a), np.sin(a)])
    v2 = np.array([-np.sin(a), np.cos(a)])
    C = 100 * np.outer(v1, v1) + 16 * np.outer(v2, v2)
    e = error_ellipse(C, 0.95)
    k = np.sqrt(-2 * np.log(0.05))
    assert e.semi_major == pytest.approx(10 * k)
    assert e.semi_minor == pytest.approx(4 * k)
    assert e.azimuth_deg == pytest.approx(30.0)


def test_circular_error_exact_values():
    s = 3.0
    # circular Gaussian: Rayleigh -> CEP = s*sqrt(2 ln 2), CE90 = s*sqrt(2 ln 10)
    assert circular_error(np.eye(2) * s * s, 0.5) == pytest.approx(s * np.sqrt(2 * np.log(2)), rel=1e-6)
    assert circular_error(np.eye(2) * s * s, 0.9) == pytest.approx(s * np.sqrt(2 * np.log(10)), rel=1e-6)
    # degenerate (1D) limit: CE90 -> 1.645 sigma
    assert circular_error(np.diag([25.0, 1e-8]), 0.9) == pytest.approx(1.6449 * 5, rel=1e-3)
    assert vertical_error(4.0, 0.9) == pytest.approx(1.6449 * 2, rel=1e-4)


def test_circular_error_vs_sampling():
    rng = np.random.default_rng(0)
    C = np.array([[400.0, 150.0], [150.0, 100.0]])
    x = rng.multivariate_normal([0, 0], C, 200000)
    emp = np.percentile(np.linalg.norm(x, axis=1), 90)
    assert circular_error(C, 0.9) == pytest.approx(emp, rel=0.01)


@pytest.fixture(scope="module")
def setup():
    dem = GridDEM.synthetic_hills(LAT0, LON0, half_size_m=8000)
    cam = PinholeCamera.from_fov(30, 1920, 1080)
    sc = Scenario(LAT0, LON0, 2500.0, D2R(3), D2R(-1.5), D2R(40), D2R(10), D2R(-40), cam, dem,
                  velocity_ned=(23, 19, 0), attitude_rates=(0.03, 0.01, 0.02))
    geo = Geolocator(sc)
    th = sc.theta(1100, 650)
    return geo, th, ErrorModel.mems_ins().covariance()


def test_linear_covariance_matches_monte_carlo(setup):
    geo, th, S = setup
    est = propagate(geo, th, S)
    mc = monte_carlo(geo, th, S, n=3000, seed=2)
    C_mc = np.cov(mc.T)
    # sampling error of a variance with n=3000 is ~2.6 % (1 sigma)
    assert np.allclose(np.sqrt(np.diag(C_mc)), np.sqrt(np.diag(est.cov_ned)), rtol=0.08)
    cov = mahalanobis_inside(mc[:, :2] - mc[:, :2].mean(0), est.cov_ne, 0.95)
    assert 0.93 < cov < 0.97


def test_unscented_matches_linear_in_benign_geometry(setup):
    geo, th, S = setup
    est = propagate(geo, th, S)
    _, C_ut = unscented(geo, th, S)
    assert np.allclose(np.sqrt(np.diag(C_ut)), np.sqrt(np.diag(est.cov_ned)), rtol=0.05)


def test_budget_sums_to_total(setup):
    geo, th, S = setup
    J, res = geo.jacobian(th)
    b = error_budget(J, S)
    assert np.allclose(sum(b.values()), J @ S @ J.T)


def test_dem_bias_maps_through_depression_angle():
    """On flat ground a DEM bias db shifts the target horizontally by
    db / tan(depression) along the LOS azimuth (away from the UAV if the terrain
    is assumed too low)."""
    cam = PinholeCamera.from_fov(30, 1920, 1080)
    sc = Scenario(LAT0, LON0, 2000.0, 0, 0, 0, 0, D2R(-30), cam, FlatDEM(500.0))
    g = Geolocator(sc)
    th = sc.theta(cam.cx, cam.cy)
    r0 = g.geolocate(th)
    th[IDX["dem_bias"]] = -10.0
    r1 = g.geolocate(th)
    dN = r1.ned[0] - r0.ned[0]
    assert dN == pytest.approx(10.0 / np.tan(D2R(r0.depression_deg)), rel=2e-3)


def test_flat_dem_error_grows_at_grazing():
    cam = PinholeCamera.from_fov(30, 1920, 1080)
    S = ErrorModel().covariance()
    ce = []
    for tilt in (-80, -45, -15):
        sc = Scenario(LAT0, LON0, 2000.0, 0, 0, 0, 0, D2R(tilt), cam, FlatDEM(500.0, sigma=5.0))
        ce.append(circular_error(propagate(Geolocator(sc), sc.theta(cam.cx, cam.cy), S).cov_ne, 0.9))
    assert ce[0] < ce[1] < ce[2]
