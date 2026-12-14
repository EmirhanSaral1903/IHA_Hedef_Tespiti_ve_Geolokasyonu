"""Geolocation + uncertainty demo on a synthetic 30 m DEM.

Produces outputs/figures/*.png and outputs/demo_results.json:
  scenario_map.png        footprint, line of sight, 95 % ellipses on the terrain
  linear_vs_mc.png        first-order vs unscented vs Monte Carlo for one target
  error_budget.png        which input dominates (MEMS vs tactical INS)
  ce90_vs_depression.png  where linearisation breaks down (grazing geometry)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uavgeo import (ErrorModel, FlatDEM, Geolocator, GridDEM, PinholeCamera, Scenario,  # noqa: E402
                    circular_error, ellipse_polygon, error_budget, monte_carlo, propagate, unscented)
from uavgeo.covariance import sample_covariance  # noqa: E402
from uavgeo.ellipse import ellipse_geojson, mahalanobis_inside  # noqa: E402
from uavgeo.geodesy import LocalFrame  # noqa: E402
from uavgeo.geolocation import IDX  # noqa: E402

FIG = ROOT / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
D2R = np.deg2rad
LAT0, LON0 = 39.90, 32.80


def make_scenario(dem, tilt_deg=-35.0, **kw):
    cam = PinholeCamera.from_fov(30.0, 1920, 1080, dist=[-0.12, 0.05, 0.0005, -0.0003, 0.0])
    base = dict(uav_lat=LAT0, uav_lon=LON0, uav_h=2500.0, roll=D2R(3.0), pitch=D2R(-1.5), yaw=D2R(40.0),
                gimbal_pan=D2R(10.0), gimbal_tilt=D2R(tilt_deg), camera=cam, dem=dem,
                velocity_ned=(30.0 * np.cos(D2R(40)), 30.0 * np.sin(D2R(40)), 0.0),
                attitude_rates=(D2R(2.0), D2R(0.5), D2R(1.5)), gimbal_rates=(D2R(1.0), D2R(1.0), 0.0))
    base.update(kw)
    return Scenario(**base)


def fig_scenario(geo, sc, Sigma, results):
    dem = sc.dem
    fr = sc.frame
    la, lo = np.meshgrid(dem.lats, dem.lons, indexing="ij")
    ned = fr.geodetic_to_ned(la, lo, dem.heights)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    cs = ax.contourf(ned[..., 1] / 1e3, ned[..., 0] / 1e3, dem.heights, levels=25, cmap="terrain", alpha=0.85)
    ax.contour(ned[..., 1] / 1e3, ned[..., 0] / 1e3, dem.heights, levels=25, colors="k", linewidths=0.2, alpha=0.5)
    plt.colorbar(cs, ax=ax, label="Elipsoidal yükseklik (m)")
    th0 = sc.theta(sc.camera.cx, sc.camera.cy)
    fp = geo.image_footprint(th0)
    ax.fill(fp[:, 1] / 1e3, fp[:, 0] / 1e3, fc="none", ec="crimson", lw=1.5, label="Görüntü izdüşümü")
    ax.plot(0, 0, marker=(3, 0, -40), ms=14, color="k", ls="none", label="İHA (2500 m)")
    scale = 4.0
    for k, (uv, est) in enumerate(results):
        e = est["ned_ref"]
        ax.plot([0, e[1] / 1e3], [0, e[0] / 1e3], "k--", lw=0.6, alpha=0.6)
        poly = ellipse_polygon(np.array(est["cov_ne"]), center_ne=e[:2], confidence=0.95)
        poly = e[:2] + scale * (poly - e[:2])
        ax.plot(poly[:, 1] / 1e3, poly[:, 0] / 1e3, color="navy", lw=1.4,
                label=f"%95 elips (×{scale:.0f} büyütülmüş)" if k == 0 else None)
        ax.annotate(f"CE90 {est['CE90_m']:.0f} m", (e[1] / 1e3, e[0] / 1e3), xytext=(8, -12 if k % 2 else 6),
                    textcoords="offset points", fontsize=8, color="navy")
    ax.set_xlabel("Doğu (km)")
    ax.set_ylabel("Kuzey (km)")
    ax.set_aspect("equal")
    lo = np.minimum(fp.min(0), 0) / 1e3 - 0.4
    hi = fp.max(0) / 1e3 + 0.6
    ax.set_xlim(lo[1], hi[1])
    ax.set_ylim(lo[0], hi[0])
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Eğik görüntü: DEM ile kolinearite kesişimi ve hedef belirsizlikleri")
    fig.tight_layout()
    fig.savefig(FIG / "scenario_map.png", dpi=150)
    plt.close(fig)


def fig_linear_vs_mc(est, mc, ut_cov):
    C_lin = est.cov_ne
    C_mc = sample_covariance(mc[:, :2])
    fig, ax = plt.subplots(figsize=(6.5, 6.2))
    ax.scatter(mc[:, 1], mc[:, 0], s=2, alpha=0.25, color="gray", label=f"Monte Carlo (n={len(mc)})")
    for C, lab, st in [(C_lin, "Doğrusal (analitik Jacobian)", "-"), (ut_cov[:2, :2], "Unscented", "--"),
                       (C_mc, "MC örnek kovaryansı", ":")]:
        p = ellipse_polygon(C, confidence=0.95)
        ax.plot(p[:, 1], p[:, 0], st, lw=2, label=lab)
    cov_in = mahalanobis_inside(mc[:, :2] - mc[:, :2].mean(0), C_lin, 0.95)
    ax.set_title(f"%95 güven elipsi — doğrusal elips içinde kalan MC oranı: {cov_in:.3f}")
    ax.set_xlabel("Doğu hatası (m)")
    ax.set_ylabel("Kuzey hatası (m)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "linear_vs_mc.png", dpi=150)
    plt.close(fig)
    return cov_in, C_mc


def fig_budget(geo, th):
    rows = {}
    for name, em in [("MEMS AHRS + GNSS", ErrorModel.mems_ins()), ("Taktik sınıf INS + GNSS", ErrorModel.tactical_ins())]:
        S = em.covariance()
        J, res = geo.jacobian(th)
        Rt = geo.frame.rotation_to_local(res.lat, res.lon)
        b = error_budget(J, S, R_target=Rt)
        rows[name] = {g: float(np.trace(C[:2, :2])) for g, C in b.items()}
    groups = list(next(iter(rows.values())).keys())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (name, r) in zip(axes, rows.items()):
        tot = sum(r.values())
        vals = [100 * r[g] / tot for g in groups]
        ax.barh(groups, vals, color=[f"C{i}" for i in range(len(groups))])
        for i, v in enumerate(vals):
            ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8)
        ax.set_title(f"{name}\nyatay σ_rss = {np.sqrt(tot):.1f} m")
        ax.set_xlabel("Yatay varyansa katkı (%)")
        ax.set_xlim(0, 105)
        ax.grid(axis="x", alpha=0.3)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG / "error_budget.png", dpi=150)
    plt.close(fig)
    return rows


def fig_depression():
    """CE90 vs depression on flat ground and on 10 deg planes facing towards /
    away from the UAV. The LOS azimuth is 40 deg (yaw 40, pan 0)."""
    tilts = np.array([-85, -70, -60, -50, -40, -32, -26, -22, -19, -16, -14, -13, -12])
    S = ErrorModel.mems_ins().covariance()
    dems = {
        "flat": ("Düz arazi", FlatDEM(900.0, sigma=5.0)),
        "facing": ("10° eğim, İHA'ya bakan", GridDEM.plane(LAT0, LON0, 10.0, 40.0, half_size_m=60000.0, spacing_m=200.0)),
        "away": ("10° eğim, İHA'dan uzaklaşan", GridDEM.plane(LAT0, LON0, 10.0, 220.0, half_size_m=60000.0, spacing_m=200.0)),
    }
    out = {k: [] for k in dems}
    n_mc = 1500
    for key, (_, dem) in dems.items():
        for t in tilts:
            sc = make_scenario(dem, tilt_deg=t, roll=0.0, pitch=0.0, gimbal_pan=0.0)
            g = Geolocator(sc, max_range=120000.0)
            th = sc.theta(sc.camera.cx, sc.camera.cy)
            try:
                est = propagate(g, th, S)
                mc, fails = monte_carlo(g, th, S, n=n_mc, seed=1, return_failures=True)
            except Exception as ex:  # noqa: BLE001
                print("skip", key, t, ex)
                continue
            out[key].append({
                "tilt": float(t), "depression": est.depression_deg, "incidence": est.incidence_deg,
                "range": est.slant_range,
                "ce90_lin": circular_error(est.cov_ne, 0.9),
                "ce90_mc_emp": float(np.percentile(np.linalg.norm(mc[:, :2], axis=1), 90)),
                "fail_rate": fails / n_mc,
            })
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for c, (key, (lab, _)) in enumerate(dems.items()):
        d = out[key]
        x = [r["depression"] for r in d]
        ax.semilogy(x, [r["ce90_lin"] for r in d], "-o", color=f"C{c}", ms=4, label=f"{lab} — doğrusal")
        ax.semilogy(x, [r["ce90_mc_emp"] for r in d], "--s", color=f"C{c}", ms=5, mfc="none",
                    label=f"{lab} — Monte Carlo")
    ax.set_xlabel("Görüş hattı depresyon açısı (°)")
    ax.set_ylabel("CE90 (m)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7.5)
    ax.set_title("Yatay belirsizlik vs. bakış geometrisi ve arazi eğimi (MEMS INS, 2500 m)")
    fig.tight_layout()
    fig.savefig(FIG / "ce90_vs_depression.png", dpi=150)
    plt.close(fig)
    return out


def main():
    t_start = time.time()
    dem = GridDEM.synthetic_hills(LAT0, LON0, half_size_m=8000)
    sc = make_scenario(dem)
    geo = Geolocator(sc)
    S = ErrorModel.mems_ins().covariance()

    # --- Jacobian check -------------------------------------------------
    th = sc.theta(1100.0, 650.0)
    Ja, _ = geo.jacobian(th)
    Jn = geo.jacobian_numeric(th)
    jac_rel = float(np.max(np.abs(Ja - Jn)) / np.max(np.abs(Jn)))
    t0 = time.perf_counter()
    for _ in range(50):
        propagate(geo, th, S)
    t_prop = (time.perf_counter() - t0) / 50 * 1e3

    # --- several targets across the image ---------------------------------
    results = []
    for uv in [(300, 250), (960, 540), (1600, 300), (500, 900), (1500, 950)]:
        t_raw = np.array(uv, float)
        th_k, pix_cov = sc.theta_from_raw_pixel(t_raw, np.diag([2.0 ** 2, 2.0 ** 2]))
        Sk = S.copy()
        Sk[IDX["u"]:IDX["u"] + 2, IDX["u"]:IDX["u"] + 2] = pix_cov
        est = propagate(geo, th_k, Sk)
        res = geo.geolocate(th_k)
        d = est.summary()
        d.update({"pixel_raw": list(uv), "ned_ref": res.ned, "cov_ne": est.cov_ne.tolist()})
        results.append((uv, d))
    fig_scenario(geo, sc, S, results)

    # --- one target: linear vs UT vs MC ------------------------------------
    est = propagate(geo, th, S)
    t0 = time.perf_counter()
    mc = monte_carlo(geo, th, S, n=5000, seed=0)
    t_mc = time.perf_counter() - t0
    _, ut_cov = unscented(geo, th, S)
    coverage, C_mc = fig_linear_vs_mc(est, mc, ut_cov)

    budget = fig_budget(geo, th)
    sweep = fig_depression()

    frT = LocalFrame(est.lat, est.lon, est.h)
    (ROOT / "outputs" / "target_ellipse.geojson").write_text(
        ellipse_geojson(frT, est.lat, est.lon, est.h, est.cov_ne, 0.95, {"source": "demo"}))

    summary = {
        "jacobian_max_rel_error_vs_numeric": jac_rel,
        "propagate_ms_per_target": t_prop,
        "monte_carlo_s_for_5000": t_mc,
        "reference_target": est.summary(),
        "mc_sigma_ne_m": np.sqrt(np.diag(C_mc)).tolist(),
        "unscented_sigma_ne_m": np.sqrt(np.diag(ut_cov[:2, :2])).tolist(),
        "mc_coverage_of_linear_95pct_ellipse": coverage,
        "targets": [{k: v for k, v in d.items() if k not in ("ned_ref",)} for _, d in results],
        "error_budget_horizontal_var_m2": budget,
        "depression_sweep": sweep,
        "runtime_s": time.time() - t_start,
    }
    (ROOT / "outputs" / "demo_results.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in ("jacobian_max_rel_error_vs_numeric", "propagate_ms_per_target",
                                               "mc_coverage_of_linear_95pct_ellipse", "mc_sigma_ne_m",
                                               "unscented_sigma_ne_m", "runtime_s")}, indent=2, default=float))
    print(json.dumps(summary["reference_target"], indent=2, default=float))


if __name__ == "__main__":
    main()
