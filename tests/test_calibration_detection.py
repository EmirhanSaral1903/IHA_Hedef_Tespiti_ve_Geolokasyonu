import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from uavgeo import GridDEM, Geolocator, PinholeCamera, Scenario  # noqa: E402
from uavgeo.calibration.boresight import BoresightObservation, estimate_boresight  # noqa: E402
from uavgeo.calibration.intrinsics import calibrate, synthetic_views  # noqa: E402
from uavgeo.detection.backends import SyntheticBackend  # noqa: E402
from uavgeo.detection.yolo import Detection, letterbox, nms, postprocess, preprocess  # noqa: E402
from uavgeo.geolocation import IDX  # noqa: E402
from uavgeo.telemetry import TelemetryBuffer, TelemetrySample  # noqa: E402

D2R = np.deg2rad


def test_intrinsic_calibration_recovers_truth():
    truth = PinholeCamera.from_fov(50, 1280, 720, dist=[-0.2, 0.06, 0.0008, -0.0004, 0.0])
    objs, imgs = synthetic_views(truth, n_views=20, pixel_noise=0.15, seed=1)
    res = calibrate(objs, imgs, (truth.width, truth.height), flags=cv2.CALIB_FIX_K3)
    assert res.rms_px < 0.4
    c = res.camera
    for k, s in zip(("fx", "fy", "cx", "cy"), res.std_intrinsics[:4]):
        assert abs(getattr(c, k) - getattr(truth, k)) < 4 * s + 1e-3
    assert c.dist[0] == pytest.approx(-0.2, abs=0.01)


def test_boresight_estimation():
    lat0, lon0 = 39.9, 32.8
    dem = GridDEM.synthetic_hills(lat0, lon0, half_size_m=8000)
    cam = PinholeCamera.from_fov(40, 1920, 1080)
    true_b = D2R(np.array([0.2, -0.1, 0.3]))
    rng = np.random.default_rng(0)
    obs = []
    for k in range(10):
        sc = Scenario(lat0, lon0, 2400.0, 0.0, 0.0, D2R(36 * k), 0.0, D2R(-45), cam, dem)
        g = Geolocator(sc)
        th = sc.theta(cam.cx, cam.cy)
        tt = th.copy()
        tt[IDX["boresight_x"]:IDX["boresight_z"] + 1] = true_b
        for uv in [(300, 200), (1600, 300), (960, 540), (400, 900), (1500, 950)]:
            gcp = g.geolocate(sc.theta(*uv)).ned  # GCP somewhere in view
            pix = g.project(tt, gcp)[0] + rng.normal(0, 0.3, 2)
            obs.append(BoresightObservation(g, th, gcp, pix))
    res = estimate_boresight(obs)
    assert np.allclose(res.angles_rad, true_b, atol=4 * np.sqrt(np.diag(res.cov)) + 1e-6)
    assert res.rms_px < 0.5


def test_letterbox_roundtrip():
    img = np.zeros((1080, 1920, 3), np.uint8)
    x, lb = preprocess(img, 640)
    assert x.shape == (1, 3, 640, 640) and x.dtype == np.float32
    box_orig = np.array([[100.0, 200.0, 300.0, 400.0]])
    box_in = box_orig * lb.ratio + [lb.pad_x, lb.pad_y, lb.pad_x, lb.pad_y]
    assert np.allclose(lb.to_original(box_in), box_orig, atol=1e-3)
    out, _ = letterbox(img, 640)
    assert out.shape == (640, 640, 3)


def test_nms_suppresses_overlaps():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5)
    assert list(keep) == [0, 2]


def test_postprocess_synthetic_head():
    be = SyntheticBackend(n_targets=3)
    img = np.zeros((1080, 1920, 3), np.uint8)
    x, lb = preprocess(img, be.input_size)
    outs, _ = be.infer(x)
    dets = postprocess(outs[0], lb, conf_thr=0.5)
    assert len(dets) == 3
    assert all(d.cls == 2 for d in dets)
    assert dets[0].score == pytest.approx(0.9)


def test_postprocess_end_to_end_format():
    lb = letterbox(np.zeros((640, 640, 3), np.uint8), 640)[1]
    out = np.zeros((1, 300, 6), np.float32)
    out[0, 0] = [10, 20, 50, 60, 0.8, 3]
    dets = postprocess(out, lb, conf_thr=0.5)
    assert len(dets) == 1 and dets[0].cls == 3


def test_ground_point_and_pixel_cov():
    d = Detection(np.array([100.0, 100.0, 140.0, 120.0]), 0.9, 2)
    assert np.allclose(d.ground_point(), [120, 120])
    C = d.pixel_covariance(sigma0=1.0, k_w=0.1, k_h=0.1)
    assert np.allclose(np.diag(C), [1 + 16, 1 + 4])


def test_telemetry_interpolation_wraps_yaw():
    buf = TelemetryBuffer()
    buf.push(TelemetrySample(0.0, 39.9, 32.8, 2000, 0, 0, D2R(359), 0, 0))
    buf.push(TelemetrySample(0.1, 39.9, 32.8, 2010, 0, 0, D2R(1), 0, 0))
    s, rates = buf.at(0.05)
    assert s.h == pytest.approx(2005)
    assert (np.rad2deg(s.yaw) % 360) == pytest.approx(0.0, abs=1e-9) or np.rad2deg(s.yaw) == pytest.approx(360.0)
    assert rates["yaw"] == pytest.approx(D2R(20))
