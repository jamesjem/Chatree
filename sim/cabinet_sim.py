#!/usr/bin/env python3
"""Airflow simulator for the drying cabinet (2D side view).

One program, many designs: every geometry lives in a JSON config, and each
entry in "cases" overrides part of the base design. The solver is a D2Q9
lattice Boltzmann method with a Smagorinsky sub-grid model for stability.

Run:  python cabinet_sim.py configs/cabinet_example.json
      python cabinet_sim.py configs/cabinet_example.json --quick
      python cabinet_sim.py configs/cabinet_example.json --case D_deflector --sweep

The model is 2D and runs at a reduced Reynolds number, so read its output
as a comparison between designs, and check it against anemometer readings.
"""
import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

# D2Q9 lattice: direction vectors, weights and opposite directions
CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
WT = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])

DEFAULTS = {
    "grid_cm": 0.5,
    "cabinet": {"width": 70, "height": 50, "wall": 1.0},
    "inlet": {"y_bottom": 3, "y_top": 9, "duct_length": 10, "shape": "straight",
              "nozzle_mouth": 12, "louver_angle_deg": 45, "louver_count": 2,
              "louver_length": 2.0, "louver_thickness": 0.4},
    "outlet": {"y_bottom": 38, "y_top": 46, "duct_length": 6},
    "deflector": {"enabled": False, "points": [[0.5, 2], [9, 2], [12, 12]],
                  "thickness": 0.6},
    "clothes": {"x": [20, 30, 40, 50, 60], "top": 44, "length": 30,
                "thickness": 1.0, "strip": 1.5},
    "flow": {"throat_speed_mps": 0.8, "reynolds": 200, "u_lattice": 0.08,
             "smagorinsky": 0.15, "warmup_steps": 15000, "average_steps": 5000,
             "sample_every": 10},
    "obstacles": [],
    "probes": {"heights": "auto", "columns": "auto"},
    "output_dir": "out",
}


def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


# ---------------------------------------------------------------- geometry
def bezier(points, n=200):
    """Curve through control points (any degree), by de Casteljau."""
    p = np.asarray(points, float)
    t = np.linspace(0, 1, n)[:, None, None]
    pts = np.repeat(p[None], n, axis=0)
    while pts.shape[1] > 1:
        pts = (1 - t) * pts[:, :-1] + t * pts[:, 1:]
    return pts[:, 0]


def near_polyline(X, Y, poly, half):
    """Cells whose centre lies within `half` of a polyline."""
    mask = np.zeros(X.shape, bool)
    for (x0, y0), (x1, y1) in zip(poly[:-1], poly[1:]):
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy or 1e-12
        t = np.clip(((X - x0) * dx + (Y - y0) * dy) / L2, 0, 1)
        mask |= (X - x0 - t * dx) ** 2 + (Y - y0 - t * dy) ** 2 <= half * half
    return mask


def connected(fluid, rin, rout):
    """Flood fill (4-neighbour) from the inlet column; True if it reaches the outlet."""
    reach = np.zeros_like(fluid)
    reach[rin, 0] = True
    while True:
        grow = reach.copy()
        grow[1:] |= reach[:-1]
        grow[:-1] |= reach[1:]
        grow[:, 1:] |= reach[:, :-1]
        grow[:, :-1] |= reach[:, 1:]
        grow &= fluid
        if grow[rout, -1].any():
            return True
        if (grow == reach).all():
            return False
        reach = grow


def build_geometry(cfg):
    dx = cfg["grid_cm"]
    cab, inl, out = cfg["cabinet"], cfg["inlet"], cfg["outlet"]
    Wc, Hc, wall = cab["width"], cab["height"], cab["wall"]
    throat = inl["y_top"] - inl["y_bottom"]
    mid = (inl["y_top"] + inl["y_bottom"]) / 2
    mouth = inl["nozzle_mouth"] if inl["shape"] == "nozzle" else throat

    x0 = -wall - inl["duct_length"]
    x1 = Wc + wall + out["duct_length"]
    y0 = min(-wall, mid - mouth / 2 - wall) - dx
    y1 = Hc + wall + dx
    nx = int(round((x1 - x0) / dx))
    ny = int(round((y1 - y0) / dx))
    xs = x0 + (np.arange(nx) + 0.5) * dx
    ys = y0 + (np.arange(ny) + 0.5) * dx
    X, Y = np.meshgrid(xs, ys)  # arrays indexed [row=y, col=x], row 0 at bottom

    fluid = (X > 0) & (X < Wc) & (Y > 0) & (Y < Hc)
    # inlet duct: straight, or a nozzle that narrows from `mouth` to `throat`
    in_x = (X <= 0) & (X >= x0)
    frac = np.clip((X - x0) / max(inl["duct_length"], 1e-9), 0, 1)
    half = (mouth + (throat - mouth) * frac) / 2
    half = np.where(X >= -wall, throat / 2, half)
    fluid |= in_x & (np.abs(Y - mid) < half)
    # outlet duct (the exhaust fan sits at its far end)
    fluid |= (X >= Wc) & (Y > out["y_bottom"]) & (Y < out["y_top"])

    solid = ~fluid
    minhalf = 0.75 * dx  # keep thin parts at least one cell thick
    d = cfg["deflector"]
    if d.get("enabled"):
        solid |= near_polyline(X, Y, bezier(d["points"]), max(d["thickness"] / 2, minhalf))
    if inl["shape"] == "louver":
        a = np.radians(inl["louver_angle_deg"])
        n = inl["louver_count"]
        for i in range(n):
            cy = inl["y_bottom"] + throat * (i + 0.5) / n
            L = inl["louver_length"] / 2
            seg = np.array([[-L * np.cos(a), cy - L * np.sin(a)],
                            [L * np.cos(a), cy + L * np.sin(a)]])
            solid |= near_polyline(X, Y, seg, max(inl.get("louver_thickness", 0.4) / 2, minhalf))
    for ob in cfg.get("obstacles", []):  # extra parts: plates, baffles, perforated floors
        kind = ob["type"]
        if kind == "rect":
            solid |= (X >= ob["x0"]) & (X <= ob["x1"]) & (Y >= ob["y0"]) & (Y <= ob["y1"])
        elif kind == "curve":
            solid |= near_polyline(X, Y, bezier(ob["points"]), max(ob.get("thickness", 0.6) / 2, minhalf))
        elif kind == "perforated":
            th = max(ob.get("thickness", 0.6) / 2, minhalf)
            if ob.get("axis", "x") == "x":  # horizontal plate at height y, holes given as x ranges
                plate = (X >= ob["x0"]) & (X <= ob["x1"]) & (np.abs(Y - ob["y"]) <= th)
                along = X
            else:  # vertical plate at x, holes given as y ranges
                plate = (Y >= ob["y0"]) & (Y <= ob["y1"]) & (np.abs(X - ob["x"]) <= th)
                along = Y
            for h0, h1 in ob["holes"]:
                plate &= ~((along >= h0) & (along <= h1))
            solid |= plate
        else:
            sys.exit(f"Unknown obstacle type: {kind}")
    cl = cfg["clothes"]
    half_c = max(cl["thickness"] / 2, minhalf)
    if cl.get("orientation", "vertical") == "horizontal":  # top view, cloth faces parallel to x
        for cyp in cl["y"]:
            solid |= (np.abs(Y - cyp) <= half_c) & (X >= cl["x0"]) & (X <= cl["x1"])
    else:
        bottom = cl["top"] - cl["length"]
        for cxp in cl["x"]:
            solid |= (np.abs(X - cxp) <= half_c) & (Y >= bottom) & (Y <= cl["top"])

    # frame the domain so nothing leaks through the wrap-around
    solid[0, :] = solid[-1, :] = True
    inlet_rows = np.where(~solid[:, 0])[0]
    outlet_rows = np.where(~solid[:, -1])[0]
    if len(inlet_rows) == 0 or len(outlet_rows) == 0 or not connected(~solid, inlet_rows, outlet_rows):
        sys.exit("Geometry error: no open path from inlet to outlet. A louver, deflector or cloth "
                 "blocks the flow at this grid size: use a smaller grid_cm or thinner parts.")
    return dict(X=X, Y=Y, xs=xs, ys=ys, nx=nx, ny=ny, dx=dx, solid=solid,
                inlet_rows=inlet_rows, outlet_rows=outlet_rows,
                throat_cells=throat / dx, mouth_ratio=throat / mouth)


# ------------------------------------------------------------------ solver
def equilibrium(rho, ux, uy):
    cu = 3 * (CX[:, None, None] * ux + CY[:, None, None] * uy)
    usq = 1.5 * (ux * ux + uy * uy)
    return rho * WT[:, None, None] * (1 + cu + 0.5 * cu * cu - usq)


def simulate(geo, flow, label=""):
    ny, nx, solid = geo["ny"], geo["nx"], geo["solid"]
    u0 = flow["u_lattice"]
    nu = u0 * geo["throat_cells"] / flow["reynolds"]
    tau0 = 3 * nu + 0.5
    cs2 = flow["smagorinsky"] ** 2
    u_in = u0 * geo["mouth_ratio"]  # same flow rate whatever the inlet shape
    rin, rout = geo["inlet_rows"], geo["outlet_rows"]

    f = equilibrium(np.ones((ny, nx)), np.zeros((ny, nx)), np.zeros((ny, nx)))
    sum_ux = np.zeros((ny, nx))
    sum_uy = np.zeros((ny, nx))
    samples = 0
    total = flow["warmup_steps"] + flow["average_steps"]
    t0 = time.time()
    for step in range(total):
        for i in range(9):  # streaming
            f[i] = np.roll(np.roll(f[i], CX[i], axis=1), CY[i], axis=0)
        bounce = f[:, solid][OPP]  # full-way bounce-back on walls, cloth, vanes
        # inlet: Zou-He velocity boundary, so the set flow rate really enters
        g = f[:, rin, 0]
        rho_in = (g[0] + g[2] + g[4] + 2 * (g[3] + g[6] + g[7])) / (1 - u_in)
        g[1] = g[3] + (2 / 3) * rho_in * u_in
        g[5] = g[7] - 0.5 * (g[2] - g[4]) + (1 / 6) * rho_in * u_in
        g[8] = g[6] + 0.5 * (g[2] - g[4]) + (1 / 6) * rho_in * u_in
        f[:, rin, 0] = g
        # outlet: Zou-He pressure boundary (rho = 1), so air leaves as fast as it enters
        h = f[:, rout, -1]
        u_out = -1 + (h[0] + h[2] + h[4] + 2 * (h[1] + h[5] + h[8]))
        h[3] = h[1] - (2 / 3) * u_out
        h[7] = h[5] + 0.5 * (h[2] - h[4]) - (1 / 6) * u_out
        h[6] = h[8] - 0.5 * (h[2] - h[4]) - (1 / 6) * u_out
        f[:, rout, -1] = h
        rho = f.sum(0)
        ux = (f * CX[:, None, None]).sum(0) / rho
        uy = (f * CY[:, None, None]).sum(0) / rho
        feq = equilibrium(rho, ux, uy)
        neq = f - feq
        pxx = (neq * (CX * CX)[:, None, None]).sum(0)
        pyy = (neq * (CY * CY)[:, None, None]).sum(0)
        pxy = (neq * (CX * CY)[:, None, None]).sum(0)
        q = np.sqrt(2 * (pxx * pxx + pyy * pyy + 2 * pxy * pxy))
        tau = 0.5 * (tau0 + np.sqrt(tau0 * tau0 + 18 * cs2 * q / rho))
        f -= neq / tau
        f[:, solid] = bounce
        if step >= flow["warmup_steps"] and step % flow["sample_every"] == 0:
            sum_ux += ux
            sum_uy += uy
            samples += 1
        if step % 2000 == 0:
            if not np.isfinite(rho).all():
                sys.exit("Unstable run: lower 'reynolds' or 'u_lattice', or use a finer grid.")
            print(f"  {label} step {step}/{total}  {time.time() - t0:.0f}s", flush=True)
    ux_m = np.where(solid, 0, sum_ux / max(samples, 1))
    uy_m = np.where(solid, 0, sum_uy / max(samples, 1))
    return ux_m / u0, uy_m / u0, dict(tau0=tau0, steps=total, seconds=time.time() - t0)


# ---------------------------------------------------------------- analysis
def cloth_axes(cfg, geo):
    """Rail coordinate R, span coordinate S, cloth positions and span limits."""
    cl = cfg["clothes"]
    if cl.get("orientation", "vertical") == "horizontal":
        return dict(horiz=True, R=geo["Y"], S=geo["X"], pos=sorted(cl["y"]), s0=cl["x0"], s1=cl["x1"],
                    rail=geo["ys"], rail_len=cfg["cabinet"]["height"])
    return dict(horiz=False, R=geo["X"], S=geo["Y"], pos=sorted(cl["x"]), s0=cl["top"] - cl["length"],
                s1=cl["top"], rail=geo["xs"], rail_len=cfg["cabinet"]["width"])


def analyse(cfg, geo, ux, uy):
    scale = cfg["flow"]["throat_speed_mps"]
    speed = np.hypot(ux, uy) * scale  # m/s
    solid = geo["solid"]
    cl = cfg["clothes"]
    ax = cloth_axes(cfg, geo)
    R, S, pos, s0, s1 = ax["R"], ax["S"], ax["pos"], ax["s0"], ax["s1"]

    # probe grid: before the first cloth, every gap, after the last cloth; 3 points across the cloth
    pr = cfg["probes"]
    if pr.get("columns", "auto") == "auto":
        edges = [0] + pos + [ax["rail_len"]]
        rails = [(a + b) / 2 for a, b in zip(edges[:-1], edges[1:])]
    else:
        rails = pr["columns"]
    if pr.get("heights", "auto") == "auto":
        spans = [s0 + (s1 - s0) * k for k in (0.2, 0.5, 0.8)]
    else:
        spans = pr["heights"]
    probes = []
    for r in rails:
        for sp in spans:
            x, y = (sp, r) if ax["horiz"] else (r, sp)
            j = int(np.argmin(np.abs(geo["xs"] - x)))
            i = int(np.argmin(np.abs(geo["ys"] - y)))
            probes.append(dict(x_cm=round(x, 2), y_cm=round(y, 2), speed_mps=float(speed[i, j]),
                               ux_mps=float(ux[i, j] * scale), uy_mps=float(uy[i, j] * scale)))
    pv = np.array([p["speed_mps"] for p in probes])

    # exposure of each cloth: mean speed in thin strips on both faces
    band = (S >= s0) & (S <= s1) & ~solid
    cloths = []
    for k, pc in enumerate(pos):
        strip = band & (np.abs(R - pc) <= cl["thickness"] / 2 + cl["strip"])
        cloths.append(dict(position=f"P{k + 1}", pos_cm=pc,
                           exposure_mps=float(speed[strip].mean()) if strip.any() else 0.0))

    # where the air is fastest across the cloth band, step by step along the rail
    bandT = band.T if ax["horiz"] else band
    spT = speed.T if ax["horiz"] else speed
    prof = np.array([spT[bandT[:, j], j].mean() if bandT[:, j].any() else np.nan
                     for j in range(bandT.shape[1])])
    prof[~((ax["rail"] > 0) & (ax["rail"] < ax["rail_len"]))] = np.nan
    order = np.argsort(np.nan_to_num(prof, nan=-1))[::-1]
    hot = []
    for j in order:  # top three spots at least 4 cm apart
        if np.isnan(prof[j]) or any(abs(ax["rail"][j] - h["pos_cm"]) < 4 for h in hot):
            continue
        hot.append(dict(pos_cm=round(float(ax["rail"][j]), 2), band_speed_mps=float(prof[j])))
        if len(hot) == 3:
            break
    ex = np.array([c["exposure_mps"] for c in cloths])
    summary = dict(
        probe_mean_mps=float(pv.mean()), probe_cv=float(pv.std() / pv.mean()) if pv.mean() else None,
        cloth_exposure_min_mps=float(ex.min()), cloth_exposure_max_mps=float(ex.max()),
        cloth_exposure_spread=float((ex.max() - ex.min()) / ex.mean()) if ex.mean() else None,
        hot_spots=hot)
    return speed, probes, cloths, prof, summary


# ------------------------------------------------------------------ output
def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot_case(path, title, cfg, geo, ux, uy, speed, probes, cloths, prof, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X, Y, solid = geo["X"], geo["Y"], geo["solid"]
    ax = cloth_axes(cfg, geo)
    ext = [X.min() - geo["dx"] / 2, X.max() + geo["dx"] / 2, Y.min() - geo["dx"] / 2, Y.max() + geo["dx"] / 2]
    if ax["horiz"]:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 9), gridspec_kw=dict(width_ratios=[3, 1.1]), sharey=True)
    else:
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 9), gridspec_kw=dict(height_ratios=[3, 1.1]), sharex=True)
    im = a1.imshow(np.ma.masked_where(solid, speed), origin="lower", extent=ext, cmap="viridis", interpolation="bilinear")
    a1.imshow(np.ma.masked_where(~solid, solid), origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.4, interpolation="nearest")
    a1.streamplot(geo["xs"], geo["ys"], np.where(solid, np.nan, ux), np.where(solid, np.nan, uy),
                  color="white", linewidth=0.6, density=1.6, arrowsize=0.7)
    a1.scatter([p["x_cm"] for p in probes], [p["y_cm"] for p in probes], s=14, c="#ff5a36", zorder=5, label="probe points")
    box = dict(boxstyle="round,pad=0.2", fc="black", alpha=0.55, lw=0)
    for c in cloths:
        lab = f'{c["position"]} {c["exposure_mps"]:.2f}'
        if ax["horiz"]:
            a1.text(ax["s1"] + 0.8, c["pos_cm"], lab, ha="left", va="center", fontsize=8, color="white", bbox=box)
        else:
            a1.text(c["pos_cm"], ax["s1"] + 1.2, lab.replace(" ", "\n"), ha="center", va="bottom", fontsize=8, color="white", bbox=box)
    line = a1.axhline if ax["horiz"] else a1.axvline
    for h in summary["hot_spots"]:
        line(h["pos_cm"], color="#ff5a36", lw=1, ls="--")
    a1.set_title(title)
    a1.set_xlabel("x (cm)" if ax["horiz"] else "")
    a1.set_ylabel("y (cm)" if ax["horiz"] else "height (cm)")
    a1.set_aspect("equal")
    a1.legend(loc="upper left", fontsize=8)
    fig.colorbar(im, ax=a1, label="mean speed (m/s)", shrink=0.8)
    if ax["horiz"]:
        a2.plot(prof, ax["rail"], color="#1f4fd1")
        for h in summary["hot_spots"]:
            a2.axhline(h["pos_cm"], color="#ff5a36", lw=1, ls="--")
        a2.set_xlabel("mean speed across\ncloth width (m/s)")
    else:
        a2.plot(ax["rail"], prof, color="#1f4fd1")
        for h in summary["hot_spots"]:
            a2.axvline(h["pos_cm"], color="#ff5a36", lw=1, ls="--")
            a2.annotate(f'{h["pos_cm"]:.0f} cm', (h["pos_cm"], h["band_speed_mps"]), textcoords="offset points",
                        xytext=(4, 4), fontsize=8, color="#ff5a36")
        a2.set_xlabel("distance from inlet wall (cm)")
        a2.set_ylabel("mean speed in\ncloth band (m/s)")
    a2.grid(alpha=0.3)
    note = (f'probe mean {summary["probe_mean_mps"]:.2f} m/s, CV {summary["probe_cv"]:.2f} | '
            f'2D model, Re={cfg["flow"]["reynolds"]}: compare designs, then check with measurements')
    fig.text(0.01, 0.005, note, fontsize=8, color="0.35")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_case(cfg, name, outdir):
    geo = build_geometry(cfg)
    print(f"[{name}] grid {geo['nx']} x {geo['ny']} cells")
    ux, uy, info = simulate(geo, cfg["flow"], name)
    speed, probes, cloths, prof, summary = analyse(cfg, geo, ux, uy)
    d = outdir / name
    d.mkdir(parents=True, exist_ok=True)
    write_csv(d / "probes.csv", probes)
    write_csv(d / "cloths.csv", cloths)
    summary.update(case=name, solver=info)
    (d / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (d / "config_used.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(d / "field.npz", ux=ux, uy=uy, speed=speed, solid=geo["solid"], xs=geo["xs"], ys=geo["ys"])
    plot_case(d / "speed.png", name, cfg, geo, ux, uy, speed, probes, cloths, prof, summary)
    print(f"[{name}] done in {info['seconds']:.0f}s -> {d}")
    return summary, cloths


def main():
    ap = argparse.ArgumentParser(description="2D airflow simulator for the drying cabinet")
    ap.add_argument("config", help="JSON config file")
    ap.add_argument("--case", action="append", help="run only this case (repeatable)")
    ap.add_argument("--sweep", action="store_true", help="also shift the clothes by sweep.shift_cm")
    ap.add_argument("--quick", action="store_true", help="coarse grid and short run, for checking a config")
    ap.add_argument("--out", help="output folder (default from config)")
    ap.add_argument("--jobs", type=int, default=1, help="run this many cases at once (one per CPU core)")
    args = ap.parse_args()

    raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
    base = deep_merge(DEFAULTS, {k: v for k, v in raw.items() if k not in ("cases", "sweep")})
    if args.quick:
        base = deep_merge(base, {"grid_cm": 0.75, "flow": {"warmup_steps": 4000, "average_steps": 1000}})
    cases = raw.get("cases") or [{"name": raw.get("name", "base")}]
    if args.case:
        cases = [c for c in cases if c["name"] in args.case]
        if not cases:
            sys.exit("No case with that name in the config.")
    outdir = Path(args.out or base["output_dir"])
    outdir.mkdir(parents=True, exist_ok=True)

    # build every run first, so they can go to several processes at once
    tasks = []  # (config, run name, case name, shift or None)
    for c in cases:
        cfg = deep_merge(base, c.get("override"))
        tasks.append((cfg, c["name"], c["name"], None))
        if args.sweep:
            key = "y" if cfg["clothes"].get("orientation") == "horizontal" else "x"
            wc = cfg["cabinet"]["height" if key == "y" else "width"]
            for s in raw.get("sweep", {}).get("shift_cm", []):
                xs_new = [x + s for x in cfg["clothes"][key]]
                if min(xs_new) <= 1 or max(xs_new) >= wc - 1:
                    print(f"  skip shift {s} cm: a cloth would leave the cabinet")
                    continue
                tasks.append((deep_merge(cfg, {"clothes": {key: xs_new}}), f'{c["name"]}_shift{s:+g}', c["name"], s))
    jobs = max(1, min(args.jobs, len(tasks)))
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(jobs) as ex:
            results = list(ex.map(run_case, [t[0] for t in tasks], [t[1] for t in tasks], [outdir] * len(tasks)))
    else:
        results = [run_case(t[0], t[1], outdir) for t in tasks]

    rows, sweep_rows = [], []
    for (cfg, run, case, shift), (summary, cl) in zip(tasks, results):
        if shift is None:
            rows.append(dict(case=case, probe_mean_mps=round(summary["probe_mean_mps"], 4),
                             probe_cv=round(summary["probe_cv"], 4),
                             slowest_cloth_mps=round(summary["cloth_exposure_min_mps"], 4),
                             exposure_spread=round(summary["cloth_exposure_spread"], 4),
                             hot_spots_cm=" ".join(f'{h["pos_cm"]:.0f}' for h in summary["hot_spots"])))
        else:
            row = dict(case=case, shift_cm=shift)
            row.update({f'{k["position"]}_mps': round(k["exposure_mps"], 4) for k in cl})
            row["slowest_mps"] = round(min(k["exposure_mps"] for k in cl), 4)
            sweep_rows.append(row)
    comp = outdir / "comparison.csv"
    if comp.exists():  # keep results of cases not run this time
        with open(comp, encoding="utf-8") as fh:
            old = [r for r in csv.DictReader(fh) if r["case"] not in {x["case"] for x in rows}]
        rows = old + rows
    write_csv(comp, rows)
    write_csv(outdir / "sweep.csv", sweep_rows)
    print("\n" + "\n".join(f'{r["case"]:<24} mean {float(r["probe_mean_mps"]):.3f}  CV {float(r["probe_cv"]):.3f}  '
                           f'slowest cloth {float(r["slowest_cloth_mps"]):.3f}  hot spots {r["hot_spots_cm"]}' for r in rows))
    if sweep_rows:
        best = max(sweep_rows, key=lambda r: r["slowest_mps"])
        print(f'best shift for the slowest cloth: {best["case"]} {best["shift_cm"]:+g} cm')


if __name__ == "__main__":
    main()
