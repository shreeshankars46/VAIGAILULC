"""Hindcast test: predict a past year from the years before it, with several settings, and rank them against the
observed map and against two 'no model' baselines.

Example (predict 2024 from 2020-2023):
  python hindcast_suite.py --target 2024 --river data\\vaigai_river.geojson --stack data\\rasters28\\vaigai_2021.tif --dw data\\dw_2024.tif

What it does
  1. Trains ONE MSCA transition model on the years before --target (first experiment) and reuses it for the rest.
  2. Rolls out the experiments (they differ only in the starting map and in how the class areas are projected):
       last_base       start from the last observed map (what the 2025 forecast used)
       mode_base       start from the per-pixel mode of the last 3 maps  (removes one-year anomalies)
       last_rev10      start from the last map, an anomaly fades over 10 years instead of 3
       built_only      mode base, only Built Area follows a trend, every other class is held at its recent mean
  3. Scores every prediction, and two baselines (last map; mode of the last 3 maps), against the observed map of --target:
       agreement and kappa with the observed map, agreement with Dynamic World, class-area error, built-area error,
       figure of merit of change.
  4. Writes suite_summary.csv and suite_summary.png to outputs\\suite_<target>.

Needs predict script PREDICTIONMSCAA.py (or --predict_script), project_lulc.py and validate_prediction.py in the same folder.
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

import camarkov
import project_lulc as P
import validate_prediction as V

NAMES, BUILT, NODATA, K = P.NAMES, P.BUILT, P.NODATA, 7

EXPERIMENTS = [
    ("last_base", ["--base", "last"]),
    ("mode_base", ["--base", "mode"]),
    ("last_rev10", ["--base", "last", "--rev_tau", "10"]),
    ("built_only", ["--base", "mode", "--trend_classes", "4"]),
]


def score(m, obs, valid, dw, pix):
    cm = V.confusion(obs, m, valid)
    ao, am = cm.sum(1) * pix, cm.sum(0) * pix
    out = dict(agreement=100 * np.trace(cm) / cm.sum(), kappa=V.kappa(cm), area_err=np.abs(am - ao).sum() / 2,
               built_err=am[BUILT] - ao[BUILT])
    if dw is not None:
        vd = valid & (dw < K)
        c = V.confusion(dw, m, vd)
        out["dw_agreement"] = 100 * np.trace(c) / c.sum()
    return out


def fom(m, prev, obs, valid):
    obs_chg, pred_chg = valid & (obs != prev), valid & (m != prev)
    hit = (obs_chg & (m == obs)).sum()
    tot = (obs_chg | pred_chg).sum()
    return 100 * hit / max(tot, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, required=True, help="year to predict, e.g. 2024")
    ap.add_argument("--first_year", type=int, default=2020)
    ap.add_argument("--map_dir", default="outputs", help="maps the models are trained on (e.g. a temporal-consensus folder)")
    ap.add_argument("--obs_dir", help="folder with the observed map of the target year used for scoring (default: --map_dir)")
    ap.add_argument("--river", required=True)
    ap.add_argument("--stack")
    ap.add_argument("--dw", help="Dynamic World labels of the target year (default data\\dw_<target>.tif if it exists)")
    ap.add_argument("--confirm", help="observed map of the year after the target ('none' = do not use one); unconfirmed observed changes are ignored "
                    "(default outputs\\map_<target+1>_s8.tif if it exists)")
    ap.add_argument("--predict_script", default="PREDICTIONMSCAA.py")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--extra", default="", help="more options passed to the predict script, e.g. \"--dim 32 --pstride 12\"")
    ap.add_argument("--out_root")
    ap.add_argument("--skip_existing", action="store_true", help="reuse predictions already written in out_root")
    a = ap.parse_args()
    T = a.target
    train_years = list(range(a.first_year, T))
    out_root = a.out_root or os.path.join("outputs", f"suite_{T}")
    os.makedirs(out_root, exist_ok=True)
    if not os.path.exists(a.predict_script):
        sys.exit(f"{a.predict_script} not found here (use --predict_script)")

    obs_dir = a.obs_dir or a.map_dir
    paths = {}
    for y in train_years:
        paths[y] = P.find_map(y, a.map_dir)
        if paths[y] is None:
            sys.exit(f"No MSCA map for {y} in {a.map_dir}")
    paths[T] = P.find_map(T, obs_dir)
    if paths[T] is None:
        sys.exit(f"No observed map for {T} in {obs_dir}")
    dw_path = a.dw or (os.path.join("data", f"dw_{T}.tif") if os.path.exists(os.path.join("data", f"dw_{T}.tif")) else None)
    conf_path = None if a.confirm == "none" else (a.confirm or P.find_map(T + 1, obs_dir))
    print(f"predicting {T} from {train_years}; observed map {paths[T]}; "
          f"Dynamic World {dw_path or 'not used'}; confirmation map {conf_path or 'not used'}\n")

    # ---------------------------------------------------------------- run the experiments
    ckpt = None
    done = []
    for name, extra in EXPERIMENTS:
        od = os.path.join(out_root, name)
        lulc = os.path.join(od, f"lulc_msca_{T}.tif")
        if not (a.skip_existing and os.path.exists(lulc)):
            cmd = [sys.executable, a.predict_script, "--years", *map(str, train_years), "--targets", str(T), "--map_year", str(T),
                   "--river", a.river, "--map_dir", a.map_dir, "--epochs", str(a.epochs), "--out_dir", od] + extra
            if a.stack:
                cmd += ["--stack", a.stack]
            if ckpt:
                cmd += ["--use_ckpt", ckpt]
            cmd += a.extra.split()
            print("== " + name + ":", " ".join(cmd[2:]), flush=True)
            subprocess.run(cmd, check=True)
        if ckpt is None:
            ckpt = os.path.join(od, "msca_transition.pt")
        done.append((name, lulc))

    # ---------------------------------------------------------------- score
    with rasterio.open(done[0][1]) as s:
        pshape, samp = s.shape, P.pixel_km(s)
    pix = samp[0] * samp[1]
    obs = V.read_on_grid(paths[T], pshape, 3)
    prev = V.read_on_grid(paths[T - 1], pshape, 3)
    lastn = [V.read_on_grid(paths[y], pshape, 3) for y in train_years[-3:]]
    mode3 = P.mode_map(lastn)
    dw = V.read_on_grid(dw_path, pshape, 1) if dw_path and os.path.exists(dw_path) else None
    with rasterio.open(done[0][1]) as s:
        ref = s.read(1)
    valid = (ref != NODATA) & (obs != NODATA) & (prev != NODATA) & (mode3 != NODATA)
    if conf_path and os.path.exists(conf_path):
        conf = V.read_on_grid(conf_path, pshape, 3)
        flick = valid & (obs != prev) & (conf != obs)
        print(f"\n{flick.sum() * pix:.0f} km2 of observed change is not confirmed by {conf_path} and is ignored")
        valid &= ~flick
    rows = []
    for label, m in [("no-change (last map)", prev), ("mode of last 3 maps", mode3)]:
        r = score(m, obs, valid, dw, pix)
        r.update(name=label, fom=float("nan"), kind="baseline")
        rows.append(r)
    for name, lulc in done:
        with rasterio.open(lulc) as s:
            m = s.read(1)
        r = score(m, obs, valid, dw, pix)
        r.update(name=name, fom=fom(m, prev, obs, valid), kind="model")
        rows.append(r)
    print("\nCA-Markov (standard comparison model) ...", flush=True)
    cam = camarkov.predict([V.read_on_grid(paths[y], pshape, 3) for y in train_years], steps=1)
    cam[~valid & (ref == NODATA)] = NODATA
    r = score(cam, obs, valid, dw, pix)
    r.update(name="CA-Markov", fom=fom(cam, prev, obs, valid), kind="camarkov")
    rows.append(r)

    hdr = ["name", "agreement", "kappa", "dw_agreement", "area_err", "built_err", "fom"]
    print(f"\n{'':<24}{'agree %':>9}{'kappa':>8}{'DW agree %':>12}{'area err km2':>14}{'built err km2':>15}{'FoM %':>8}")
    for r in rows:
        print(f"{r['name']:<24}{r['agreement']:9.1f}{r['kappa']:8.3f}{r.get('dw_agreement', float('nan')):12.1f}"
              f"{r['area_err']:14.0f}{r['built_err']:+15.0f}{r['fom']:8.1f}")
    with open(os.path.join(out_root, "suite_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        for r in rows:
            w.writerow([r["name"]] + [f"{r.get(k, float('nan')):.3f}" for k in hdr[1:]])
    base_best = max(r["agreement"] for r in rows if r["kind"] == "baseline")
    base_area = min(r["area_err"] for r in rows if r["kind"] == "baseline")
    mods = [r for r in rows if r["kind"] == "model"]
    best = max(mods, key=lambda r: r["agreement"])
    best_a = min(mods, key=lambda r: r["area_err"])
    print(f"\nbest agreement: {best['name']} ({best['agreement']:.1f} %), best baseline {base_best:.1f} %  ->  "
          f"{'model ahead' if best['agreement'] > base_best else 'baseline ahead or level'}")
    print(f"smallest class-area error: {best_a['name']} ({best_a['area_err']:.0f} km2), best baseline {base_area:.0f} km2  ->  "
          f"{'model ahead' if best_a['area_err'] < base_area else 'baseline ahead or level'}")

    # ---------------------------------------------------------------- figure
    names = [r["name"] for r in rows]
    cols = [{"baseline": "#9E9E9E", "camarkov": "#E08A2E"}.get(r["kind"], "#2F6FA8") for r in rows]
    panels = [("Agreement with observed map (%)", "agreement"), ("Agreement with Dynamic World (%)", "dw_agreement"),
              ("Class-area error (km², lower is better)", "area_err")]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (t, k) in zip(axs, panels):
        vals = [r.get(k, np.nan) for r in rows]
        ax.barh(range(len(rows)), vals, color=cols, edgecolor="k", lw=0.5)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(names if ax is axs[0] else [""] * len(rows), fontsize=9)
        ax.invert_yaxis()
        ax.set_title(t, fontsize=11, fontweight="bold")
        for i, v in enumerate(vals):
            if np.isfinite(v):
                ax.text(v, i, f" {v:.1f}" if k != "area_err" else f" {v:.0f}", va="center", fontsize=8)
        fin = [v for v in vals if np.isfinite(v)]
        if fin and k != "area_err":
            ax.set_xlim(min(fin) - 3, max(fin) + 2.5)
        ax.grid(axis="x", color="#ddd", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"Hindcast of {T} from {train_years[0]}–{train_years[-1]}: grey = no-model baselines, orange = CA-Markov, blue = MSCA",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(out_root, "suite_summary.png"), dpi=250)
    plt.close(fig)
    ca = next(r for r in rows if r["kind"] == "camarkov")
    print(f"CA-Markov: agreement {ca['agreement']:.1f} %, built error {ca['built_err']:+.0f} km2, area error {ca['area_err']:.0f} km2  ->  "
          f"best MSCA {best['agreement']:.1f} %, {best['built_err']:+.0f} km2, {best_a['area_err']:.0f} km2")
    print(f"\nFull maps and graphs for any experiment:\n  python validate_prediction.py --pred {os.path.join(out_root, best['name'], f'lulc_msca_{T}.tif')} "
          f"--obs {paths[T]} --prev {paths[T - 1]} --year {T} --prev_year {T - 1}"
          + (f" --dw {dw_path}" if dw is not None else "") + (f" --confirm {conf_path}" if conf_path else "")
          + f" --out_dir {os.path.join(out_root, 'validation_' + best['name'])}")
    print(f"Done. Files are in {out_root}")


if __name__ == "__main__":
    main()
