"""Run the all-class window validation (class_window.py) on many windows and pool the results.

  python class_batch.py --windows outputs\\windows\\archetype_windows.csv --stack data\\rasters28\\vaigai_2025.tif ^
      --pred outputs\\suite_2025\\built_only\\lulc_msca_2025.tif --obs outputs\\map_2025_s8.tif --prev outputs\\map_2024_s8.tif ^
      --earlier outputs\\map_2022_s8.tif outputs\\map_2023_s8.tif --dw data\\dw_2025.tif --year 2025 --prev_year 2024 --out_root outputs\\class_batch_2025

The windows CSV needs the columns name, lon_min, lat_min, lon_max, lat_max (pick_archetypes.py writes it; extra windows can be appended).
For every window it makes a satellite PNG (needs --stack), runs class_window.py, then writes batch_summary.csv (one row per window
plus the mean) and fig_batch.png. Every window is reported - nothing is dropped."""
import argparse
import csv
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_kv(path):
    with open(path, newline="") as f:
        return {r[0]: r[1] for r in list(csv.reader(f))[1:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--stack")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--obs", required=True)
    ap.add_argument("--prev", required=True)
    ap.add_argument("--earlier", nargs="+", default=[])
    ap.add_argument("--dw")
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--prev_year", type=int, default=2024)
    ap.add_argument("--sat_label", default="Sentinel-2 true colour, Jan-Apr")
    ap.add_argument("--out_root", default=os.path.join("outputs", "class_batch"))
    a = ap.parse_args()
    os.makedirs(a.out_root, exist_ok=True)
    with open(a.windows, newline="") as f:
        wins = list(csv.DictReader(f))
    rows = []
    for i, w in enumerate(wins, 1):
        name = w["name"]
        slug = f"{i:02d}_" + "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_")
        bb = [w["lon_min"], w["lat_min"], w["lon_max"], w["lat_max"]]
        od = os.path.join(a.out_root, slug)
        png = os.path.join(a.out_root, f"{slug}.png")
        cmd = [sys.executable, "class_window.py", "--bbox", *bb, "--pred", a.pred, "--obs", a.obs, "--prev", a.prev,
               "--year", str(a.year), "--prev_year", str(a.prev_year), "--out_dir", od, "--sat_label", f"{a.sat_label} {a.year}"]
        if a.earlier:
            cmd += ["--earlier", *a.earlier]
        if a.dw:
            cmd += ["--dw", a.dw]
        if a.stack:
            subprocess.run([sys.executable, "make_sat_png.py", "--stack", a.stack, "--bbox", *bb, "--out", png], check=True, stdout=subprocess.DEVNULL)
            cmd += ["--image", png]
        print(f"[{i}/{len(wins)}] {name}  {' '.join(bb)}")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        s, c = read_kv(os.path.join(od, "window_summary.csv")), read_kv(os.path.join(od, "window_change.csv"))
        with open(os.path.join(od, "window_areas.csv"), newline="") as f:
            ar = {r[0]: r for r in list(csv.reader(f))[1:]}
        g = lambda k: float(s[k.format(y=a.year)])
        built = ar["Built Area"]
        rows.append(dict(window=name, bbox=" ".join(bb), area_km2=float(s["window area km2"]),
                         agree_msca=g("overall agreement vs observed {y}: MSCA (%)"), agree_nochange=g("overall agreement vs observed {y}: no-change (%)"),
                         agree_mode3=g("overall agreement vs observed {y}: mode of 3 maps (%)") if a.earlier else float("nan"),
                         kappa_msca=float(s["kappa: MSCA"]), kappa_nochange=float(s["kappa: no-change"]),
                         tolerant_msca=g("3x3 tolerant agreement: MSCA (%)"),
                         area_err_msca=float(s["class-area error: MSCA (km2, sum of absolute class differences)"]),
                         area_err_nochange=float(s["class-area error: no-change (km2, sum of absolute class differences)"]),
                         built_obs_km2=float(built[2]), built_pred_km2=float(built[3]), built_prev_km2=float(built[1]),
                         fom=float(c["figure of merit % (hits / (observed or predicted change))"]),
                         change_obs_km2=float(c["observed change km2"])))
    keys = list(rows[0].keys())
    mean = {k: (float(np.nanmean([r[k] for r in rows])) if isinstance(rows[0][k], float) else "MEAN") for k in keys}
    mean["bbox"] = ""
    with open(os.path.join(a.out_root, "batch_summary.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for r in rows + [mean]:
            wr.writerow({k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"\n{'window':<22}{'MSCA %':>8}{'no-chg %':>10}{'mode3 %':>9}{'dKappa':>8}{'built err %':>13}{'FoM %':>7}")
    for r in rows + [mean]:
        be = 100 * (r["built_pred_km2"] - r["built_obs_km2"]) / r["built_obs_km2"] if r["built_obs_km2"] else float("nan")
        print(f"{r['window']:<22}{r['agree_msca']:8.1f}{r['agree_nochange']:10.1f}{r['agree_mode3']:9.1f}"
              f"{r['kappa_msca'] - r['kappa_nochange']:+8.3f}{be:13.1f}{r['fom']:7.1f}")

    names = [r["window"] for r in rows]
    x = np.arange(len(rows))
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.8))
    for i, (k, lab, c) in enumerate([("agree_nochange", "No-change", "#B0B0B0"), ("agree_mode3", "Mode of 3 maps", "#7F7F7F"), ("agree_msca", "MSCA", "#1F77B4")]):
        axs[0].bar(x + (i - 1) * 0.27, [r[k] for r in rows], 0.27, label=lab, color=c, edgecolor="k")
    axs[0].set_ylim(max(0, min(r["agree_nochange"] for r in rows) - 12), 100)
    axs[0].set_ylabel("Agreement with observed map (%)")
    axs[0].set_title("(a) All-class agreement per window", fontweight="bold", fontsize=10)
    axs[0].legend(fontsize=8)
    be_m = [100 * (r["built_pred_km2"] - r["built_obs_km2"]) / r["built_obs_km2"] if r["built_obs_km2"] else np.nan for r in rows]
    be_n = [100 * (r["built_prev_km2"] - r["built_obs_km2"]) / r["built_obs_km2"] if r["built_obs_km2"] else np.nan for r in rows]
    axs[1].bar(x - 0.2, be_n, 0.4, label="No-change", color="#B0B0B0", edgecolor="k")
    axs[1].bar(x + 0.2, be_m, 0.4, label="MSCA", color="#1F77B4", edgecolor="k")
    axs[1].axhline(0, color="k", lw=0.8)
    axs[1].set_ylabel("Built-area error vs observed (%)")
    axs[1].set_title("(b) Built-area total error per window", fontweight="bold", fontsize=10)
    axs[1].legend(fontsize=8)
    for ax in axs:
        ax.set_xticks(x)
        ax.set_xticklabels([n.replace(" / ", "\n").replace(" ", "\n") for n in names], fontsize=7)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_root, "fig_batch.png"), dpi=220)
    print(f"\nDone. Per-window folders, batch_summary.csv and fig_batch.png are in {a.out_root}")


if __name__ == "__main__":
    main()
