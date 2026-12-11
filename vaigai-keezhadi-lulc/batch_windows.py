"""All-class validation of one predicted year in SEVERAL windows of the basin, plus the pooled result over all of them.

Windows are fixed in advance and every one is reported (no picking by outcome):
  * NAMED  - places chosen for what they are (city edge, growing town, reservoir, forest, cropland valley, delta, mixed peri-urban)
  * RANDOM - N further windows placed at random (fixed --seed) anywhere inside the basin, non-overlapping
Windows with less than --min_inside of their cells inside the basin are skipped and listed.

  python batch_windows.py --pred outputs\\suite_2025\\built_only\\lulc_msca_2025.tif --obs outputs\\map_2025_s8.tif ^
      --prev outputs\\map_2024_s8.tif --earlier outputs\\map_2022_s8.tif outputs\\map_2023_s8.tif --dw data\\dw_2025.tif ^
      --year 2025 --prev_year 2024 --random 5 --out_dir outputs\\windows_2025
Add --stack data\\rasters28\\vaigai_2025.tif to also write the satellite picture and the full per-window figures/CSVs
(class_window.py) for every window into out_dir\\<window name>.
Own windows:  --windows my.csv  with columns name,lon0,lat0,lon1,lat1   (replaces the NAMED list)
"""
import argparse
import csv
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.windows import from_bounds

import project_lulc as P
import validate_prediction as V

K, NODATA = 7, P.NODATA
NAMED = {   # name: (lon0, lat0, lon1, lat1)  - 5 km boxes (the mixed window is 10 km); centres from landmarks, check on the figure
    "Madurai north-east (city edge)": (78.1300, 9.9400, 78.1756, 9.9850),
    "Theni-Allinagaram (growing town)": (77.4540, 9.9879, 77.4996, 10.0329),
    "Vaigai Dam (reservoir)": (77.5598, 10.0311, 77.6054, 10.0761),
    "Mixed peri-urban (10 km)": (78.0882, 10.0115, 78.1795, 10.1028),
    "South-west forest (Ghats side)": (77.3300, 9.6800, 77.3756, 9.7250),
    "Cumbum valley cropland": (77.3400, 9.7800, 77.3856, 9.8250),
    "Eastern delta cropland": (78.6300, 9.4300, 78.6756, 9.4750),
}


def slug(s):
    return "".join(c if c.isalnum() else "_" for c in s).strip("_")[:40]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--obs", required=True)
    ap.add_argument("--prev", required=True)
    ap.add_argument("--earlier", nargs="+", default=[])
    ap.add_argument("--dw")
    ap.add_argument("--camarkov", help="CA-Markov map of the target year (make_camarkov_map.py): added as a competing method")
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--prev_year", type=int, default=2024)
    ap.add_argument("--smooth", type=int, default=3)
    ap.add_argument("--win_km", type=float, default=5.0, help="size of the random windows")
    ap.add_argument("--random", type=int, default=5, help="number of random windows")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--min_inside", type=float, default=0.9)
    ap.add_argument("--windows", help="CSV name,lon0,lat0,lon1,lat1 - replaces the NAMED list")
    ap.add_argument("--no_named", action="store_true")
    ap.add_argument("--stack", help="28-band stack: also write per-window satellite picture, figures and CSVs")
    ap.add_argument("--out_dir", default=os.path.join("outputs", "windows"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    with rasterio.open(a.pred) as s:
        shape, tr, pred = s.shape, s.transform, s.read(1)
    obs, prev = V.read_on_grid(a.obs, shape, a.smooth), V.read_on_grid(a.prev, shape, a.smooth)
    mode3 = P.mode_map([V.read_on_grid(p, shape, a.smooth) for p in a.earlier] + [prev]) if a.earlier else None
    dw = V.read_on_grid(a.dw, shape, 1) if a.dw else None
    cam = V.read_on_grid(a.camarkov, shape, 1) if a.camarkov else None
    valid_all = (pred < K) & (obs < K) & (prev < K)
    H, W = shape
    lat_c = tr.f + tr.e * H / 2
    mx, my = 111320 * np.cos(np.radians(lat_c)), 110570.0
    px_km2 = (abs(tr.a) * mx / 1000) * (abs(tr.e) * my / 1000)

    # ---- window list
    wins = []
    if a.windows:
        for r in csv.DictReader(open(a.windows)):
            wins.append((r["name"], tuple(float(r[k]) for k in ("lon0", "lat0", "lon1", "lat1")), "named"))
    elif not a.no_named:
        wins += [(n, b, "named") for n, b in NAMED.items()]
    cells = max(8, int(round(a.win_km * 1000 / (abs(tr.a) * mx))))
    rng = np.random.default_rng(a.seed)
    centres = []
    tries = 0
    nrand = 0
    ys, xs = np.nonzero(valid_all)
    while nrand < a.random and tries < 20000 and len(ys):
        tries += 1
        i = rng.integers(len(ys))
        r0, c0 = int(ys[i]) - cells // 2, int(xs[i]) - cells // 2
        if r0 < 0 or c0 < 0 or r0 + cells > H or c0 + cells > W:
            continue
        if valid_all[r0:r0 + cells, c0:c0 + cells].mean() < a.min_inside:
            continue
        if any(abs(r0 - r1) < cells and abs(c0 - c1) < cells for r1, c1 in centres):
            continue
        centres.append((r0, c0))
        nrand += 1
        lon0, lat1 = tr * (c0, r0)
        lon1, lat0 = tr * (c0 + cells, r0 + cells)
        wins.append((f"Random {nrand}", (lon0, lat0, lon1, lat1), "random"))

    cms_all = {"MSCA": np.zeros((K, K)), "no-change": np.zeros((K, K)), "mode of 3 maps": np.zeros((K, K))}
    if cam is not None:
        cms_all["CA-Markov"] = np.zeros((K, K))
    rows, skipped = [], []
    areas_all = {k: np.zeros(K) for k in ("prev", "obs", "pred", "mode", "cam")}
    for name, (lon0, lat0, lon1, lat1), kind in wins:
        wn = from_bounds(lon0, lat0, lon1, lat1, tr).round_offsets().round_lengths()
        r0, c0, h, w = int(wn.row_off), int(wn.col_off), int(wn.height), int(wn.width)
        if r0 < 0 or c0 < 0 or r0 + h > H or c0 + w > W:
            skipped.append((name, "outside the map"))
            continue
        sl = (slice(r0, r0 + h), slice(c0, c0 + w))
        inside = valid_all[sl].mean()
        if inside < a.min_inside:
            skipped.append((name, f"only {100 * inside:.0f} % inside the basin"))
            continue
        va = valid_all[sl]
        o, p, q = obs[sl], pred[sl], prev[sl]
        m3 = mode3[sl] if mode3 is not None else q
        cm = {"MSCA": V.confusion(o, p, va), "no-change": V.confusion(o, q, va), "mode of 3 maps": V.confusion(o, m3, va)}
        cw = cam[sl] if cam is not None else q
        if cam is not None:
            cm["CA-Markov"] = V.confusion(o, cw, va)
        for k in cm:
            cms_all[k] += cm[k]
        A = lambda m, k: float(((m == k) & va).sum() * px_km2)
        for key, m in (("prev", q), ("obs", o), ("pred", p), ("mode", m3), ("cam", cw)):
            areas_all[key] += np.array([A(m, k) for k in range(K)])
        row = dict(name=name, kind=kind, lon0=lon0, lat0=lat0, lon1=lon1, lat1=lat1, inside=100 * inside, km2=va.sum() * px_km2)
        for k, c in cm.items():
            row[f"agree {k}"] = 100 * np.trace(c) / c.sum()
            row[f"kappa {k}"] = V.kappa(c)
        row["built obs"], row["built pred"], row["built prev"], row["built mode"] = A(o, 4), A(p, 4), A(q, 4), A(m3, 4)
        row["built cam"] = A(cw, 4)
        if dw is not None:
            vd = va & (dw[sl] < K)
            row["DW agree MSCA"] = 100 * (p[vd] == dw[sl][vd]).mean()
        rows.append(row)
        if a.stack:
            d = os.path.join(a.out_dir, slug(name))
            os.makedirs(d, exist_ok=True)
            img = os.path.join(d, "satellite.png")
            subprocess.run([sys.executable, "make_sat_png.py", "--stack", a.stack, "--bbox", *map(str, (lon0, lat0, lon1, lat1)), "--out", img],
                           check=False, stdout=subprocess.DEVNULL)
            cmd = [sys.executable, "class_window.py", "--bbox", *map(str, (lon0, lat0, lon1, lat1)), "--pred", a.pred, "--obs", a.obs, "--prev", a.prev,
                   "--year", str(a.year), "--prev_year", str(a.prev_year), "--smooth", str(a.smooth), "--out_dir", d, "--sat_label", name]
            if a.earlier:
                cmd += ["--earlier", *a.earlier]
            if a.dw:
                cmd += ["--dw", a.dw]
            if os.path.exists(img):
                cmd += ["--image", img]
            subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL)

    if not rows:
        raise SystemExit("no window was usable: " + "; ".join(f"{n}: {r}" for n, r in skipped))

    # ---- tables
    meths = [k for k in cms_all if k != "mode of 3 maps" or mode3 is not None]
    n_extra = len(meths)
    hdr = ["window", "type", "lon0", "lat0", "lon1", "lat1", "inside_basin_pct", "area_km2"] + \
          [f"agreement_{k}_pct" for k in meths] + [f"kappa_{k}" for k in meths] + \
          [f"built_{a.prev_year}_km2", f"built_observed_{a.year}_km2", f"built_predicted_{a.year}_km2"] + \
          (["built_mode_of_3_km2"] if mode3 is not None else []) + (["built_camarkov_km2"] if cam is not None else []) + \
          (["DW_agreement_MSCA_pct"] if dw is not None else [])
    out = []
    for r in rows:
        line = [r["name"], r["kind"], f"{r['lon0']:.4f}", f"{r['lat0']:.4f}", f"{r['lon1']:.4f}", f"{r['lat1']:.4f}", f"{r['inside']:.0f}", f"{r['km2']:.1f}"]
        line += [f"{r[f'agree {k}']:.1f}" for k in meths] + [f"{r[f'kappa {k}']:.3f}" for k in meths]
        line += [f"{r['built prev']:.2f}", f"{r['built obs']:.2f}", f"{r['built pred']:.2f}"]
        if mode3 is not None:
            line.append(f"{r['built mode']:.2f}")
        if cam is not None:
            line.append(f"{r['built cam']:.2f}")
        if dw is not None:
            line.append(f"{r['DW agree MSCA']:.1f}")
        out.append(line)
    V.write_csv(os.path.join(a.out_dir, "windows_summary.csv"), hdr, out)

    pa = {k: np.diag(c) / np.maximum(c.sum(1), 1) for k, c in cms_all.items()}
    ua = {k: np.diag(c) / np.maximum(c.sum(0), 1) for k, c in cms_all.items()}
    f1 = {k: 2 * pa[k] * ua[k] / np.maximum(pa[k] + ua[k], 1e-12) for k in cms_all}
    prow = []
    for k in range(K):
        n_obs = cms_all["MSCA"].sum(1)[k]
        prow.append([P.NAMES[k], int(n_obs), f"{areas_all['obs'][k]:.2f}", f"{areas_all['pred'][k]:.2f}",
                     f"{100 * pa['MSCA'][k]:.1f}", f"{100 * ua['MSCA'][k]:.1f}"] + [f"{100 * f1[m][k]:.1f}" for m in meths])
    V.write_csv(os.path.join(a.out_dir, "pooled_per_class.csv"),
                ["class", "observed_cells", f"observed_{a.year}_km2", f"predicted_{a.year}_km2", "producers_accuracy_MSCA_pct",
                 "users_accuracy_MSCA_pct"] + [f"f1_{m}_pct" for m in meths], prow)
    pooled_built = [f"{areas_all['prev'][4]:.2f}", f"{areas_all['obs'][4]:.2f}", f"{areas_all['pred'][4]:.2f}", f"{areas_all['mode'][4]:.2f}"] + \
                   ([f"{areas_all['cam'][4]:.2f}"] if cam is not None else [])
    pooled = [[f"pooled agreement: {k} (%)", f"{100 * np.trace(c) / c.sum():.1f}"] for k, c in cms_all.items()] + \
             [[f"pooled kappa: {k}", f"{V.kappa(c):.3f}"] for k, c in cms_all.items()] + \
             [["windows used", len(rows)], ["pooled area km2", f"{sum(r['km2'] for r in rows):.1f}"],
              [f"pooled built km2: {a.prev_year} map / observed / MSCA / mode-of-3" + (" / CA-Markov" if cam is not None else ""),
               " / ".join(pooled_built)]]
    V.write_csv(os.path.join(a.out_dir, "pooled_summary.csv"), ["measure", "value"], pooled)

    print(f"\n{len(rows)} windows, {sum(r['km2'] for r in rows):.0f} km2 in total")
    print(f"{'window':<36}{'inside':>7}" + "".join(f"{k[:11]:>13}" for k in meths) + f"{'built obs':>11}{'built pred':>11}")
    for r in rows:
        print(f"{r['name']:<36}{r['inside']:>6.0f}%" + "".join(f"{r[f'agree {k}']:>12.1f}%" for k in meths) +
              f"{r['built obs']:>11.2f}{r['built pred']:>11.2f}")
    print("\nPOOLED over all windows")
    for r in pooled:
        print(f"  {r[0]:<70}{r[1]}")
    print("\nper class (pooled): observed km2 / predicted km2 / producer's / user's / F1 " + " / ".join(meths))
    for r in prow:
        print(f"  {r[0]:<20}" + "".join(f"{x:>9}" for x in r[2:]))
    for n, why in skipped:
        print(f"  SKIPPED {n}: {why}")

    # ---- figure
    fig, axs = plt.subplots(1, 3, figsize=(20, 5.2))
    x = np.arange(len(rows))
    wd = 0.8 / len(meths)
    cols = {"MSCA": "#2E75B6", "no-change": "#9E9E9E", "mode of 3 maps": "#C9A227", "CA-Markov": "#E08A2E"}
    for i, k in enumerate(meths):
        axs[0].bar(x + (i - (len(meths) - 1) / 2) * wd, [r[f"agree {k}"] for r in rows], wd, label=k, color=cols[k], edgecolor="k", lw=0.5)
    axs[0].set_xticks(x)
    axs[0].set_xticklabels([r["name"].replace(" (", "\n(") for r in rows], rotation=60, ha="right", fontsize=7)
    lo = min(r[f"agree {k}"] for r in rows for k in meths)
    axs[0].set_ylim(max(0, lo - 8), 100)
    axs[0].set_ylabel("Agreement with observed 2025 (%)")
    axs[0].set_title("(a) All-class agreement per window", fontweight="bold", fontsize=10)
    axs[0].legend(fontsize=8)
    xs_ = np.arange(K)
    for i, k in enumerate(meths):
        axs[1].bar(xs_ + (i - (len(meths) - 1) / 2) * wd, 100 * f1[k], wd, label=k, color=cols[k], edgecolor="k", lw=0.5)
    axs[1].set_xticks(xs_)
    axs[1].set_xticklabels([nm.replace(" ", "\n") for nm in P.NAMES], fontsize=7)
    axs[1].set_ylabel("F1 (%), all windows pooled")
    axs[1].set_title("(b) Per-class F1, pooled over the windows", fontweight="bold", fontsize=10)
    err = lambda col: [100 * (r[col] - r["built obs"]) / r["built obs"] if r["built obs"] > 0.3 else np.nan for r in rows]
    series = [("MSCA", err("built pred"), cols["MSCA"]), ("no-change", err("built prev"), cols["no-change"])]
    if mode3 is not None:
        series.append(("mode of 3 maps", err("built mode"), cols["mode of 3 maps"]))
    if cam is not None:
        series.append(("CA-Markov", err("built cam"), cols["CA-Markov"]))
    for i, (lab, v, c) in enumerate(series):
        axs[2].bar(x + (i - (len(series) - 1) / 2) * wd, v, wd, label=lab, color=c, edgecolor="k", lw=0.5)
    axs[2].axhline(0, color="k", lw=0.8)
    axs[2].set_xticks(x)
    axs[2].set_xticklabels([r["name"].replace(" (", "\n(") for r in rows], rotation=60, ha="right", fontsize=7)
    axs[2].set_ylabel("Built-area error vs observed (%)")
    axs[2].set_title("(c) Built-area total error (windows with > 0.3 km² built)", fontweight="bold", fontsize=10)
    for ax in axs:
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "fig_windows_summary.png"), dpi=220)
    print(f"\nDone. Files are in {a.out_dir}")


if __name__ == "__main__":
    main()
