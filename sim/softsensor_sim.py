#!/usr/bin/env python3
"""Can humidity sensors replace the load cells? A Monte Carlo test of a soft sensor.

In a cross-flow cabinet every gap between two clothes is its own air channel.
Water evaporating from the two faces next to a gap raises that gap's outlet
humidity, so a T/RH sensor at each gap outlet measures evaporation by mass balance:

    E_g = m_air,g * (x_out,g - x_in)            (kg water / s)
    x   = 0.622 * p_v / (P - p_v)               (humidity ratio)

Each cloth face feeds one gap, so E = M r, with M the face-to-gap matrix, and the
drying rate of every cloth r follows by least squares. A cloth is called dry when
its rate falls to X_end / X_c of its constant-rate value, since r / r_c = X / X_c in
the falling-rate period. No scale is needed.

This script makes synthetic "true" drying, adds realistic sensor errors, runs the
estimator, and reports how close the estimated drying times are to the truth.

Run:  python softsensor_sim.py                   (defaults)
      python softsensor_sim.py --runs 500 --offset-cal 0.1 --plot out/softsensor.png
"""
import argparse
import json

import numpy as np

P_ATM = 101.325  # kPa


def p_sat(T):
    """Saturation vapour pressure (kPa), Tetens equation."""
    return 0.6108 * np.exp(17.27 * T / (T + 237.3))


def x_from_rh(T, rh):
    pv = rh * p_sat(T)
    return 0.622 * pv / (P_ATM - pv)


def rh_from_x(T, x):
    pv = x * P_ATM / (0.622 + x)
    return pv / p_sat(T)


def face_matrix(n_cloth):
    """Gap g (0..n) receives half the evaporation of each neighbouring cloth."""
    M = np.zeros((n_cloth + 1, n_cloth))
    for j in range(n_cloth):
        M[j, j] += 0.5
        M[j + 1, j] += 0.5
    return M


def one_run(a, rng):
    n = a.clothes
    dt = a.dt
    steps = int(a.hours * 3600 / dt)
    gap_w = np.array(a.gap_weights, float)
    gap_w = gap_w / gap_w.sum()
    Q_air = a.airflow * 1.18 * gap_w  # kg dry air / s through each gap
    # true cloths: dry mass (kg), initial water ratio, mass-transfer factor
    m_dry = a.dry_mass * (1 + 0.1 * rng.standard_normal(n))
    X = a.x0 * (1 + 0.08 * rng.standard_normal(n))
    k = 1 + 0.15 * rng.standard_normal(n)  # fabric differences
    # local air speed factor from the CFD gap weights: h ~ u^0.5 (laminar boundary layer)
    face_u = 0.5 * (gap_w[:-1] + gap_w[1:]) / gap_w.mean()
    rc_true = a.rate * k * np.sqrt(face_u) / 1000 / 60  # kg/s, constant-rate value
    M = face_matrix(n)
    Mp = np.linalg.pinv(M)
    # sensor errors
    off_in = rng.normal(0, a.offset_cal / 100)
    off_out = rng.normal(0, a.offset_cal / 100, n + 1)
    q_err = 1 + rng.normal(0, a.flow_err, n + 1)  # error in the per-gap airflow estimate
    x_in = x_from_rh(a.T, a.rh)

    true_dry = np.full(n, np.nan)
    est_dry = np.full(n, np.nan)
    rc_est = np.zeros(n)
    learn = []
    hist_r, hist_true = [], []
    win = max(1, int(a.window * 60 / dt))
    for s in range(steps):
        t = s * dt
        r = rc_true * np.minimum(1, X / a.xc)  # falling rate below X_c
        X = np.maximum(X - r * dt / m_dry, 0)
        newly = np.isnan(true_dry) & (X <= a.x_end)
        true_dry[newly] = t / 60
        E = M @ r
        x_out = x_in + E / Q_air
        rh_meas_out = rh_from_x(a.T, x_out) + off_out + rng.normal(0, a.noise / 100, n + 1)
        rh_meas_in = a.rh + off_in + rng.normal(0, a.noise / 100)
        E_hat = Q_air * q_err * (x_from_rh(a.T, rh_meas_out) - x_from_rh(a.T, rh_meas_in))
        hist_r.append(Mp @ E_hat)
        hist_true.append(r)
        if len(hist_r) >= win:
            r_hat = np.mean(hist_r[-win:], axis=0)
            if t < a.learn_min * 60:  # learn the constant-rate value early on
                learn.append(r_hat)
                rc_est = np.mean(learn, axis=0)
            else:
                done = np.isnan(est_dry) & (r_hat <= rc_est * a.x_end / a.xc)
                est_dry[done] = t / 60
        if not np.isnan(true_dry).any() and not np.isnan(est_dry).any():
            break
    return true_dry, est_dry, np.array(hist_r), np.array(hist_true), x_out, x_in


def main():
    ap = argparse.ArgumentParser(description="Soft sensor test: humidity sensors in place of load cells")
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--clothes", type=int, default=5)
    ap.add_argument("--gap-weights", type=float, nargs="+", default=[0.79, 0.87, 0.86, 0.86, 0.87, 0.79],
                    help="relative airflow through each gap (from the CFD run of the chosen cabinet)")
    ap.add_argument("--airflow", type=float, default=0.02, help="total airflow through the cloth zone (m3/s)")
    ap.add_argument("--T", type=float, default=30.0, help="inlet air temperature (C)")
    ap.add_argument("--rh", type=float, default=0.65, help="inlet relative humidity (0-1)")
    ap.add_argument("--dry-mass", type=float, default=0.10, help="dry mass of one cloth (kg)")
    ap.add_argument("--x0", type=float, default=0.55, help="initial water / dry mass")
    ap.add_argument("--xc", type=float, default=0.30, help="critical water ratio, falling rate below it")
    ap.add_argument("--x-end", type=float, default=0.02, help="dry when water ratio <= this")
    ap.add_argument("--rate", type=float, default=0.25, help="constant drying rate of one cloth (g/min)")
    ap.add_argument("--noise", type=float, default=0.1, help="RH sensor random noise, 1 sigma (%%RH)")
    ap.add_argument("--offset-cal", type=float, default=0.2,
                    help="RH offset left after side-by-side calibration, 1 sigma (%%RH); about 2 if not calibrated")
    ap.add_argument("--flow-err", type=float, default=0.05, help="error of each gap airflow estimate (fraction)")
    ap.add_argument("--window", type=float, default=5.0, help="averaging window (min)")
    ap.add_argument("--learn-min", type=float, default=20.0, help="minutes used to learn the constant rate")
    ap.add_argument("--dt", type=float, default=10.0, help="sample interval (s)")
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--plot", help="save a figure of one run and the error histogram")
    ap.add_argument("--json", help="save the summary as JSON")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    errs, keep, dx = [], None, []
    for i in range(a.runs):
        tr, es, hr, ht, x_out, x_in = one_run(a, rng)
        errs.append(es - tr)
        if i == 0:
            keep = (tr, es, hr, ht)
    errs = np.array(errs)
    ok = ~np.isnan(errs)
    e = errs[ok]
    last_true = keep[0]
    summary = dict(
        runs=a.runs, detected_fraction=float(ok.mean()),
        mean_error_min=float(e.mean()), mae_min=float(np.abs(e).mean()),
        p95_abs_error_min=float(np.percentile(np.abs(e), 95)),
        mean_true_dry_time_min=float(np.nanmean(last_true)),
        settings={k: v for k, v in vars(a).items() if k not in ("plot", "json")})
    # expected outlet humidity rise at the start, to check the signal is measurable
    gw = np.array(a.gap_weights) / np.sum(a.gap_weights)
    E0 = face_matrix(a.clothes) @ np.full(a.clothes, a.rate / 1000 / 60)
    xin = x_from_rh(a.T, a.rh)
    drh = (rh_from_x(a.T, xin + E0 / (a.airflow * 1.18 * gw)) - a.rh) * 100
    summary["start_rh_rise_per_gap_pct"] = [round(float(v), 2) for v in drh]
    print(json.dumps({k: v for k, v in summary.items() if k != "settings"}, indent=2))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        tr, es, hr, ht = keep
        t = np.arange(len(hr)) * a.dt / 60
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
        cols = plt.cm.viridis(np.linspace(0.05, 0.85, a.clothes))
        w = max(1, int(a.window * 60 / a.dt))
        ker = np.ones(w) / w
        for j in range(a.clothes):
            a1.plot(t, ht[:, j] * 6e4, color=cols[j], lw=2, label=f"P{j + 1} true")
            a1.plot(t, np.convolve(hr[:, j], ker, "same") * 6e4, color=cols[j], lw=1, ls="--")
            if not np.isnan(es[j]):
                a1.axvline(es[j], color=cols[j], lw=0.8, ls=":")
        a1.set_xlabel("time (min)")
        a1.set_ylabel("drying rate (g/min)")
        a1.set_title("one run: true (solid) vs from humidity sensors (dashed)")
        a1.legend(fontsize=8, ncol=2)
        a1.grid(alpha=0.3)
        a2.hist(e, bins=30, color="#1f4fd1")
        a2.set_xlabel("estimated - true drying time (min)")
        a2.set_ylabel("count (cloths)")
        a2.set_title(f"{a.runs} runs: MAE {summary['mae_min']:.1f} min, 95% within {summary['p95_abs_error_min']:.1f} min")
        a2.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=130)
        print("figure:", a.plot)


if __name__ == "__main__":
    main()
