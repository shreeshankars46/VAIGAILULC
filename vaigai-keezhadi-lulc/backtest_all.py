"""Backtest on the years you already have: predict each of several years from the three years before it, with and without
temporal-consensus reference maps, and compare MSCA with CA-Markov and the no-model baselines.

With maps for 2020-2024 the default runs two tests:
    predict 2023 from 2020-2022      predict 2024 from 2021-2023
each twice: 'raw' (maps as they are) and 'cleaned' (temporal consensus built only from the training years, so nothing leaks).
All scores are against the raw observed map of the target year, and no 'next-year confirmation' is used, so every test is scored the same way.

  python backtest_all.py --river data\\vaigai_river.geojson --stack data\\rasters28\\vaigai_2021.tif
Options: --targets 2023 2024   --modes raw cleaned   --epochs 12   --skip_existing (reuse finished runs)   --aggregate_only
Writes outputs\\backtest\\backtest_summary.csv and backtest_summary.png and prints the table.
It runs hindcast_suite.py (which trains the MSCA transition model once per test), so allow time: about 4 model runs in total.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=int, nargs="+", default=[2023, 2024])
    ap.add_argument("--window", type=int, default=3, help="number of earlier years used to predict a target")
    ap.add_argument("--modes", nargs="+", default=["raw", "cleaned"], choices=["raw", "cleaned"])
    ap.add_argument("--map_dir", default="outputs")
    ap.add_argument("--river", required=True)
    ap.add_argument("--stack")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--extra", default="")
    ap.add_argument("--out_root", default=os.path.join("outputs", "backtest"))
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--aggregate_only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_root, exist_ok=True)

    runs = []
    for T in a.targets:
        first = T - a.window
        for mode in a.modes:
            out = os.path.join(a.out_root, f"{T}_{mode}")
            csvp = os.path.join(out, "suite_summary.csv")
            runs.append((T, mode, csvp))
            if a.aggregate_only or (a.skip_existing and os.path.exists(csvp)):
                continue
            mdir = a.map_dir
            if mode == "cleaned":
                mdir = os.path.join(a.out_root, f"maps_clean_{T}")
                subprocess.run([sys.executable, "temporal_consensus.py", "--map_dir", a.map_dir, "--first", str(first),
                                "--upto", str(T - 1), "--out_dir", mdir], check=True)
            cmd = [sys.executable, "hindcast_suite.py", "--target", str(T), "--first_year", str(first), "--map_dir", mdir,
                   "--obs_dir", a.map_dir, "--river", a.river, "--confirm", "none", "--epochs", str(a.epochs),
                   "--out_root", out]
            if a.stack:
                cmd += ["--stack", a.stack]
            dw = os.path.join("data", f"dw_{T}.tif")
            if os.path.exists(dw):
                cmd += ["--dw", dw]
            if a.extra:
                cmd += ["--extra", a.extra]
            if a.skip_existing:
                cmd += ["--skip_existing"]
            print(f"\n######## target {T} ({first}-{T - 1}), {mode} maps", flush=True)
            subprocess.run(cmd, check=True)

    # ---------------------------------------------------------------- aggregate
    data = {}                                           # (mode, method) -> list of rows over targets
    for T, mode, p in runs:
        if not os.path.exists(p):
            print("missing", p)
            continue
        for r in csv.DictReader(open(p)):
            data.setdefault((mode, r["name"]), []).append({k: float(v) if k != "name" else v for k, v in r.items()})
    if not data:
        sys.exit("nothing to aggregate")
    ntar = len({T for T, _, p in runs if os.path.exists(p)})
    rows = []
    for (mode, name), lst in data.items():
        g = lambda k: np.nanmean([x[k] for x in lst])
        rows.append(dict(maps=mode, method=name, tests=len(lst), agreement=g("agreement"), kappa=g("kappa"),
                         dw_agreement=g("dw_agreement"), area_err=g("area_err"),
                         built_abs_err=np.nanmean([abs(x["built_err"]) for x in lst]), fom=g("fom")))
    rows.sort(key=lambda r: (r["maps"], -r["agreement"]))
    hdr = ["maps", "method", "tests", "agreement", "kappa", "dw_agreement", "area_err", "built_abs_err", "fom"]
    with open(os.path.join(a.out_root, "backtest_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        for r in rows:
            w.writerow([r[k] if isinstance(r[k], str) else (r[k] if k == "tests" else f"{r[k]:.3f}") for k in hdr])
    print(f"\nMean over {ntar} test year(s), scored against the raw observed map")
    print(f"{'maps':<9}{'method':<24}{'agree %':>8}{'kappa':>7}{'DW %':>7}{'area err':>10}{'built err':>11}{'FoM %':>7}")
    for r in rows:
        print(f"{r['maps']:<9}{r['method']:<24}{r['agreement']:8.1f}{r['kappa']:7.3f}{r['dw_agreement']:7.1f}"
              f"{r['area_err']:10.0f}{r['built_abs_err']:11.0f}{r['fom']:7.1f}")
    for mode in dict.fromkeys(r["maps"] for r in rows):
        sub = [r for r in rows if r["maps"] == mode]
        msca = [r for r in sub if r["method"] in ("last_base", "mode_base", "last_rev10", "built_only")]
        ca = next((r for r in sub if r["method"] == "CA-Markov"), None)
        bl = [r for r in sub if r["method"] in ("no-change (last map)", "mode of last 3 maps")]
        if msca and ca:
            b = max(msca, key=lambda r: r["agreement"])
            bb = min(msca, key=lambda r: r["built_abs_err"])
            print(f"[{mode}] best MSCA {b['method']} {b['agreement']:.1f} % vs CA-Markov {ca['agreement']:.1f} % vs best no-model "
                  f"{max(r['agreement'] for r in bl):.1f} %;  built-area error MSCA {bb['built_abs_err']:.0f} km2, CA-Markov "
                  f"{ca['built_abs_err']:.0f} km2, baselines {min(r['built_abs_err'] for r in bl):.0f} km2")

    # ---------------------------------------------------------------- figure
    modes = list(dict.fromkeys(r["maps"] for r in rows))
    fig, axs = plt.subplots(len(modes), 2, figsize=(13, 3.9 * len(modes)), squeeze=False)
    colr = lambda m: "#9E9E9E" if m in ("no-change (last map)", "mode of last 3 maps") else "#E08A2E" if m == "CA-Markov" else "#2F6FA8"
    for i, mode in enumerate(modes):
        sub = [r for r in rows if r["maps"] == mode]
        for j, (k, t) in enumerate([("agreement", "Agreement with observed map (%)"), ("built_abs_err", "Built-area error (km², lower is better)")]):
            ax = axs[i, j]
            v = [r[k] for r in sub]
            ax.barh(range(len(sub)), v, color=[colr(r["method"]) for r in sub], edgecolor="k", lw=0.5)
            ax.set_yticks(range(len(sub)))
            ax.set_yticklabels([r["method"] for r in sub] if j == 0 else [""] * len(sub), fontsize=9)
            ax.invert_yaxis()
            for n, x in enumerate(v):
                ax.text(x, n, f" {x:.1f}" if k == "agreement" else f" {x:.0f}", va="center", fontsize=8)
            if k == "agreement":
                ax.set_xlim(min(v) - 3, max(v) + 2.5)
            ax.set_title(f"{t}\n({mode} maps)", fontsize=10, fontweight="bold")
            ax.grid(axis="x", color="#ddd", lw=0.6)
            ax.set_axisbelow(True)
    fig.suptitle(f"Backtest, mean of {ntar} test year(s): grey = no model, orange = CA-Markov, blue = MSCA", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(a.out_root, "backtest_summary.png"), dpi=250)
    print(f"\nDone. Files are in {a.out_root}")


if __name__ == "__main__":
    main()
