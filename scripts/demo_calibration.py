"""Calibration demo: (1) camera intrinsics from chessboard views,
(2) boresight misalignment from ground control points, and the effect of each
on geolocation.

With real data:
    python scripts/demo_calibration.py --images data/calib/*.jpg --pattern 9 6 --square 0.025
Without arguments it runs on synthetic views generated from a known camera, so
the recovered parameters can be compared against the truth.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uavgeo import Geolocator, GridDEM, PinholeCamera, Scenario  # noqa: E402
from uavgeo.calibration.boresight import BoresightObservation, estimate_boresight  # noqa: E402
from uavgeo.calibration.intrinsics import calibrate, calibrate_from_images, synthetic_views  # noqa: E402
from uavgeo.geolocation import IDX  # noqa: E402

FIG = ROOT / "outputs" / "figures"
D2R = np.deg2rad
LAT0, LON0 = 39.90, 32.80


def intrinsics_step(args):
    if args.images:
        paths = sorted(p for g in args.images for p in glob.glob(g))
        res = calibrate_from_images(paths, tuple(args.pattern), args.square, flags=cv2.CALIB_FIX_K3)
        truth = None
    else:
        truth = PinholeCamera.from_fov(30.0, 1920, 1080, dist=[-0.12, 0.05, 0.0005, -0.0003, 0.0])
        truth.cx += 7.3
        truth.cy -= 4.1
        objs, imgs = synthetic_views(truth, n_views=25, pixel_noise=0.2, seed=3)
        # narrow (30 deg) FOV: k3 is not observable (sigma >> value), so fix it
        res = calibrate(objs, imgs, (truth.width, truth.height), flags=cv2.CALIB_FIX_K3)
    print(res.report())
    cam = res.camera
    cam.to_json(ROOT / "outputs" / "camera_calibrated.json", rms_px=res.rms_px,
                std_dist=res.std_intrinsics[4:].tolist())
    out = {"rms_px": res.rms_px, "n_views": res.n_views,
           "estimate": {"fx": cam.fx, "fy": cam.fy, "cx": cam.cx, "cy": cam.cy, "dist": cam.dist.tolist()},
           "std": dict(zip(["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"], res.std_intrinsics.tolist()))}
    if truth is not None:
        out["truth"] = {"fx": truth.fx, "fy": truth.fy, "cx": truth.cx, "cy": truth.cy, "dist": truth.dist.tolist()}
        out["error_in_sigmas"] = {
            k: (getattr(cam, k) - getattr(truth, k)) / s
            for k, s in zip(["fx", "fy", "cx", "cy"], res.std_intrinsics[:4])
        }
    return res, out


def boresight_step(camera, rng):
    """Simulated flight lines over 6 surveyed GCPs; the true sensor is mounted
    with a small misalignment that the telemetry knows nothing about."""
    dem = GridDEM.synthetic_hills(LAT0, LON0, half_size_m=8000)
    true_b = D2R(np.array([0.15, -0.10, 0.25]))
    gcps = [(LAT0 + dlat, LON0 + dlon) for dlat, dlon in
            [(0.010, 0.012), (0.014, 0.020), (0.006, 0.022), (0.018, 0.010), (0.012, 0.028), (0.004, 0.015)]]
    obs, frames = [], []
    for k in range(12):
        # UAV on different headings/positions, gimbal pointed at a GCP
        g_lat, g_lon = gcps[k % len(gcps)]
        yaw = D2R(rng.uniform(0, 360))
        sc = Scenario(LAT0 + rng.uniform(-0.01, 0.0), LON0 + rng.uniform(-0.005, 0.01), 2400 + rng.uniform(-100, 100),
                      D2R(rng.normal(0, 2)), D2R(rng.normal(0, 2)), yaw, 0.0, D2R(-40), camera, dem)
        geo = Geolocator(sc)
        h = float(dem.height(g_lat, g_lon))
        tgt_ned = sc.frame.geodetic_to_ned(g_lat, g_lon, h)
        # aim the gimbal at the GCP (pan/tilt from the LOS in body frame)
        from uavgeo.rotations import euler_zyx
        los_b = euler_zyx(sc.yaw, sc.pitch, sc.roll).T @ tgt_ned
        sc.gimbal_pan = float(np.arctan2(los_b[1], los_b[0]))
        sc.gimbal_tilt = float(-np.arctan2(los_b[2], np.hypot(los_b[0], los_b[1])))
        th_nom = sc.theta(camera.cx, camera.cy)
        # what the camera really sees: true boresight + small offset in the image
        th_true = th_nom.copy()
        th_true[IDX["boresight_x"]:IDX["boresight_z"] + 1] = true_b
        for g_lat2, g_lon2 in gcps:
            ned = sc.frame.geodetic_to_ned(g_lat2, g_lon2, float(dem.height(g_lat2, g_lon2)))
            try:
                uv = geo.project(th_true, ned)[0]
            except Exception:  # noqa: BLE001
                continue
            if not (0 <= uv[0] < camera.width and 0 <= uv[1] < camera.height):
                continue
            uv_meas = uv + rng.normal(0, 0.7, 2)  # GCP marking noise
            obs.append(BoresightObservation(geo, th_nom, ned, uv_meas))
            frames.append((geo, th_nom, ned, uv_meas))
    est = estimate_boresight(obs)

    def gcp_errors(b):
        errs = []
        for geo, th, ned, uv in frames:
            t = th.copy()
            t[IDX["u"]], t[IDX["v"]] = uv
            t[IDX["boresight_x"]:IDX["boresight_z"] + 1] = b
            errs.append(np.linalg.norm((geo.geolocate(t).ned - ned)[:2]))
        return np.array(errs)

    before, after = gcp_errors(np.zeros(3)), gcp_errors(est.angles_rad)
    return {
        "true_deg": np.degrees(true_b).tolist(), "est_deg": np.degrees(est.angles_rad).tolist(),
        "sigma_deg": est.sigma_deg.tolist(), "rms_px": est.rms_px, "n_obs": len(obs),
        "gcp_horizontal_error_m": {"before_mean": float(before.mean()), "after_mean": float(after.mean()),
                                   "before_max": float(before.max()), "after_max": float(after.max())},
    }, before, after


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="*", default=None)
    ap.add_argument("--pattern", nargs=2, type=int, default=[9, 6])
    ap.add_argument("--square", type=float, default=0.025)
    args = ap.parse_args()
    rng = np.random.default_rng(11)

    res, intr = intrinsics_step(args)
    bs, before, after = boresight_step(res.camera, rng)
    print(json.dumps(bs, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(np.arange(res.n_views), res.per_view_rms_px, color="C0")
    axes[0].axhline(res.rms_px, color="k", ls="--", lw=1, label=f"toplam RMS = {res.rms_px:.3f} px")
    axes[0].set_xlabel("Görüntü #")
    axes[0].set_ylabel("Geri izdüşüm RMS (px)")
    axes[0].set_title("İç yöneltme kalibrasyonu (satranç tahtası)")
    axes[0].legend()
    bins = np.linspace(0, max(before.max(), 1) * 1.05, 25)
    axes[1].hist(before, bins=bins, alpha=0.7, label=f"boresight yok (ort. {before.mean():.1f} m)")
    axes[1].hist(after, bins=bins, alpha=0.7, label=f"boresight kalibreli (ort. {after.mean():.1f} m)")
    axes[1].set_xlabel("YKN yatay geolokasyon hatası (m)")
    axes[1].set_ylabel("Gözlem sayısı")
    axes[1].set_title("Boresight kalibrasyonu (YKN ile)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG / "calibration.png", dpi=150)
    (ROOT / "outputs" / "calibration_results.json").write_text(
        json.dumps({"intrinsics": intr, "boresight": bs}, indent=2, default=float))


if __name__ == "__main__":
    main()
