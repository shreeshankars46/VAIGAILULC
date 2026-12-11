"""All-class validation of one predicted year inside a small window (the same measures as validate_prediction.py, cut to a bbox).

  python class_window.py --bbox 77.5598 10.0311 77.6054 10.0761 --pred outputs\\suite_2025\\built_only\\lulc_msca_2025.tif ^
      --obs outputs\\map_2025_s8.tif --prev outputs\\map_2024_s8.tif --earlier outputs\\map_2022_s8.tif outputs\\map_2023_s8.tif ^
      --dw data\\dw_2025.tif --image win_dam_2025.png --year 2025 --prev_year 2024 --out_dir outputs\\class_dam_2025

Writes (out_dir): window_summary.csv, window_areas.csv, window_per_class.csv, window_confusion.csv, window_change.csv,
fig_window_maps.png, fig_window_classes.png, fig_window_confusion.png.
Baselines: no-change = the --prev map; mode-of-3 = per-pixel mode of --earlier + --prev (only if --earlier is given).
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from rasterio.windows import from_bounds

import project_lulc as P
import validate_prediction as V

K, NODATA, BUILT = 7, P.NODATA, P.BUILT


def wcsv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("LON0", "LAT0", "LON1", "LAT1"))
    ap.add_argument("--pred", required=True)
    ap.add_argument("--obs", required=True)
    ap.add_argument("--prev", required=True)
    ap.add_argument("--earlier", nargs="+", default=[], help="maps of the 2 years before --prev, for the mode-of-3 baseline")
    ap.add_argument("--camarkov", help="CA-Markov map of the target year (make_camarkov_map.py), adds it as a competing method")
    ap.add_argument("--dw", help="Dynamic World labels of the target year (7-class ids), optional independent reference")
    ap.add_argument("--image", help="optional satellite PNG covering exactly --bbox (from make_sat_png.py)")
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--prev_year", type=int, default=2024)
    ap.add_argument("--smooth", type=int, default=3)
    ap.add_argument("--sat_label", default="Sentinel-2 true colour")
    ap.add_argument("--out_dir", default=os.path.join("outputs", "class_window"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    lon0, lat0, lon1, lat1 = a.bbox

    with rasterio.open(a.pred) as s:
        shape, tr, pred = s.shape, s.transform, s.read(1)
        wn = from_bounds(lon0, lat0, lon1, lat1, tr).round_offsets().round_lengths()
        r0, c0, h, w = int(wn.row_off), int(wn.col_off), int(wn.height), int(wn.width)
    sl = (slice(max(r0, 0), r0 + h), slice(max(c0, 0), c0 + w))
    rd = lambda p, sm: V.read_on_grid(p, shape, sm)[sl]
    obs, prev = rd(a.obs, a.smooth), rd(a.prev, a.smooth)
    pred = pred[sl]
    mode3 = P.mode_map([rd(p, a.smooth) for p in a.earlier] + [prev]) if a.earlier else None
    dw = rd(a.dw, 1) if a.dw else None
    cam = rd(a.camarkov, 1) if a.camarkov else None
    if pred.size == 0:
        raise SystemExit("the bbox does not fall on the map")
    west, north = tr * (max(c0, 0), max(r0, 0))
    east, south = tr * (max(c0, 0) + pred.shape[1], max(r0, 0) + pred.shape[0])
    lat_m = (lat0 + lat1) / 2
    mx, my = 111320 * np.cos(np.radians(lat_m)), 110570.0
    pix_km2 = ((east - west) / pred.shape[1] * mx / 1000) * ((north - south) / pred.shape[0] * my / 1000)
    valid = (pred < K) & (obs < K) & (prev < K)
    n = int(valid.sum())
    A = lambda m, k: float(((m == k) & valid).sum() * pix_km2)

    # ---- overall
    cms = {"MSCA": V.confusion(obs, pred, valid), "no-change": V.confusion(obs, prev, valid)}
    maps = {"MSCA": pred, "no-change": prev}
    if mode3 is not None:
        cms["mode of 3 maps"] = V.confusion(obs, mode3, valid)
        maps["mode of 3 maps"] = mode3
    if cam is not None:
        cms["CA-Markov"] = V.confusion(obs, cam, valid)
        maps["CA-Markov"] = cam
    srows = [["window area km2", f"{n * pix_km2:.2f}"], ["window cells (79 m)", n]]
    for name, cm in cms.items():
        srows += [[f"overall agreement vs observed {a.year}: {name} (%)", f"{100 * np.trace(cm) / cm.sum():.1f}"],
                  [f"kappa: {name}", f"{V.kappa(cm):.3f}"],
                  [f"3x3 tolerant agreement: {name} (%)", f"{100 * V.tolerant_accuracy(obs, maps[name], valid):.1f}"]]
        srows.append([f"class-area error: {name} (km2, sum of absolute class differences)",
                      f"{sum(abs(A(maps[name], k) - A(obs, k)) for k in range(K)):.2f}"])
    if dw is not None:
        vd = valid & (dw < K)
        srows.append([f"agreement with Dynamic World: observed {a.year} (%)", f"{100 * (obs[vd] == dw[vd]).mean():.1f}"])
        for name, m in maps.items():
            srows.append([f"agreement with Dynamic World: {name} (%)", f"{100 * (m[vd] == dw[vd]).mean():.1f}"])
    wcsv(os.path.join(a.out_dir, "window_summary.csv"), ["measure", "value"], srows)

    # ---- class areas
    arows = []
    for k in range(K):
        ob, pr, pv = A(obs, k), A(pred, k), A(prev, k)
        row = [P.NAMES[k], f"{pv:.2f}", f"{ob:.2f}", f"{pr:.2f}", f"{pr - ob:+.2f}", f"{100 * (pr - ob) / ob:+.0f}" if ob > 0 else "n/a"]
        if mode3 is not None:
            row.append(f"{A(mode3, k):.2f}")
        if cam is not None:
            row.append(f"{A(cam, k):.2f}")
        arows.append(row)
    hdr = ["class", f"{a.prev_year}_km2", f"observed_{a.year}_km2", f"predicted_{a.year}_km2", "pred_minus_obs_km2", "pred_minus_obs_pct"]
    wcsv(os.path.join(a.out_dir, "window_areas.csv"), hdr + (["mode_of_3_km2"] if mode3 is not None else []) + (["camarkov_km2"] if cam is not None else []), arows)

    # ---- per-class accuracy (producer's = observed cells found, user's = predicted cells correct)
    prow, F1 = [], {}
    for name, cm in cms.items():
        pa = np.diag(cm) / np.maximum(cm.sum(1), 1)
        ua = np.diag(cm) / np.maximum(cm.sum(0), 1)
        F1[name] = 2 * pa * ua / np.maximum(pa + ua, 1e-12)
        if name == "MSCA":
            PA, UA = pa, ua
    for k in range(K):
        has = cms["MSCA"].sum(1)[k] > 0
        row = [P.NAMES[k], int(cms["MSCA"].sum(1)[k]), f"{100 * PA[k]:.1f}" if has else "n/a",
               f"{100 * UA[k]:.1f}" if cms["MSCA"].sum(0)[k] > 0 else "n/a"]
        row += [f"{100 * F1[nm][k]:.1f}" if has else "n/a" for nm in cms]
        prow.append(row)
    wcsv(os.path.join(a.out_dir, "window_per_class.csv"),
         ["class", "observed_cells", "producers_accuracy_pct", "users_accuracy_pct"] + [f"f1_{nm}_pct" for nm in cms], prow)

    # ---- confusion matrix (km2)
    cm = cms["MSCA"]
    wcsv(os.path.join(a.out_dir, "window_confusion.csv"), ["observed \\ predicted (km2)"] + P.NAMES,
         [[P.NAMES[i]] + [f"{cm[i, j] * pix_km2:.3f}" for j in range(K)] for i in range(K)])

    # ---- change analysis (relative to the previous-year map)
    oc, pc = valid & (obs != prev), valid & (pred != prev)
    hit, miss = oc & (pred == obs), oc & ~pc
    wrong, fa = oc & pc & (pred != obs), pc & ~oc
    fom = 100 * hit.sum() / max((oc | pc).sum(), 1)
    crow = [["observed change km2", f"{oc.sum() * pix_km2:.2f}"], ["predicted change km2", f"{pc.sum() * pix_km2:.2f}"],
            ["hits (change predicted with the right class) km2", f"{hit.sum() * pix_km2:.2f}"],
            ["misses (observed change not predicted) km2", f"{miss.sum() * pix_km2:.2f}"],
            ["wrong class km2", f"{wrong.sum() * pix_km2:.2f}"], ["false alarms km2", f"{fa.sum() * pix_km2:.2f}"],
            ["figure of merit % (hits / (observed or predicted change))", f"{fom:.1f}"],
            ["producer's accuracy of change %", f"{100 * hit.sum() / max(oc.sum(), 1):.1f}"],
            ["user's accuracy of change %", f"{100 * hit.sum() / max(pc.sum(), 1):.1f}"]]
    wcsv(os.path.join(a.out_dir, "window_change.csv"), ["measure", "value"], crow)

    # ---- console summary
    print(f"\nwindow {n * pix_km2:.1f} km2")
    for r in srows[2:]:
        print(f"  {r[0]:<78}{r[1]}")
    print("\nclass areas (km2)       " + "".join(f"{x:>14}" for x in hdr[1:5]))
    for r in arows:
        print(f"  {r[0]:<20}" + "".join(f"{x:>14}" for x in r[1:5]) + f"   ({r[5]} %)")
    print("\nper-class accuracy (%): producer's / user's / F1 MSCA")
    for r in prow:
        print(f"  {r[0]:<20}{r[2]:>8}{r[3]:>8}{r[4]:>8}")
    print(f"\nchange: observed {oc.sum() * pix_km2:.2f} km2, predicted {pc.sum() * pix_km2:.2f} km2, hits {hit.sum() * pix_km2:.2f}, "
          f"false alarms {fa.sum() * pix_km2:.2f}, FoM {fom:.1f} %")

    # ---- figures
    cmap = ListedColormap(P.COLS)
    ext = (west, east, south, north)
    asp = my / mx
    ratio = ((east - west) * mx) / ((north - south) * my)
    ncols = 4 if a.image else 3
    fw = 5.2
    names = ([("sat", a.sat_label)] if a.image else []) + [(prev, f"{a.prev_year} MSCA map"), (obs, f"{a.year} MSCA map (observed)"),
                                                          (pred, f"{a.year} predicted by MSCA")]
    panels = [(d, f"({chr(97 + i)}) {t}") for i, (d, t) in enumerate(names)]
    chg = np.full(pred.shape, 0, np.uint8)
    chg[hit], chg[miss], chg[wrong], chg[fa] = 1, 2, 3, 4
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(ncols * fw + 0.6, nrows * fw / ratio + 1.8), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (d, t) in zip(axs.ravel(), panels):
        ax.axis("on")
        if isinstance(d, str) and d == "sat":
            ax.imshow(plt.imread(a.image), extent=(lon0, lon1, lat0, lat1), aspect=asp)
        elif isinstance(d, str):
            ax.imshow(np.ma.masked_where(~valid, chg), cmap=ListedColormap(V.CHG_COLS), vmin=0, vmax=4, interpolation="nearest", extent=ext, aspect=asp)
        else:
            ax.imshow(np.ma.masked_where(d == NODATA, d), cmap=cmap, vmin=0, vmax=6, interpolation="nearest", extent=ext, aspect=asp)
        ax.set_xlim(west, east)
        ax.set_ylim(south, north)
        ax.tick_params(labelsize=7)
        ax.set_title(t, fontsize=10, fontweight="bold")
    hs = [Patch(facecolor=c, edgecolor="#555", label=nm) for c, nm in zip(P.COLS, P.NAMES)]
    fig.legend(handles=hs, loc="lower center", ncol=6, fontsize=8, frameon=False)
    ag, ag0 = 100 * np.trace(cms["MSCA"]) / cms["MSCA"].sum(), 100 * np.trace(cms["no-change"]) / cms["no-change"].sum()
    fig.suptitle(f"Window validation {a.year}: agreement {100 * np.trace(cm) / cm.sum():.1f} % (no-change {ag0:.1f} %)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(os.path.join(a.out_dir, "fig_window_maps.png"), dpi=220)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
    x = np.arange(K)
    axs[0].bar(x - 0.2, [100 * v for v in PA], 0.4, label="Producer's accuracy (observed cells found)", color="#4878A8", edgecolor="k")
    axs[0].bar(x + 0.2, [100 * v for v in UA], 0.4, label="User's accuracy (predicted cells correct)", color="#F58518", edgecolor="k")
    axs[0].set_ylabel("Accuracy (%)")
    axs[0].set_title(f"(a) Per-class agreement, predicted vs observed {a.year}", fontweight="bold", fontsize=10)
    axs[0].legend(fontsize=7, loc="lower right")
    wd = 0.27
    series = [(f"{a.prev_year} map", [A(prev, k) for k in range(K)], "#B0B0B0"), (f"Observed {a.year}", [A(obs, k) for k in range(K)], "#54A24B"),
              (f"Predicted {a.year}", [A(pred, k) for k in range(K)], "#E45756")]
    for i, (lab, v, c) in enumerate(series):
        axs[1].bar(x + (i - 1) * wd, v, wd, label=lab, color=c, edgecolor="k")
    axs[1].set_ylabel("Area (km²)")
    axs[1].set_title(f"(b) Class area in the window", fontweight="bold", fontsize=10)
    axs[1].legend(fontsize=7)
    for ax in axs:
        ax.set_xticks(x)
        ax.set_xticklabels([nm.replace(" ", "\n") for nm in P.NAMES], fontsize=7)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "fig_window_classes.png"), dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    rn = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(rn, cmap="Blues", vmin=0, vmax=100)
    for i in range(K):
        for j in range(K):
            if cm[i].sum() > 0:
                ax.text(j, i, f"{rn[i, j]:.0f}", ha="center", va="center", fontsize=9, color="w" if rn[i, j] > 55 else "k")
    ax.set_xticks(range(K))
    ax.set_xticklabels([nm.replace(" ", "\n") for nm in P.NAMES], fontsize=7)
    ax.set_yticks(range(K))
    ax.set_yticklabels(P.NAMES, fontsize=8)
    ax.set_xlabel(f"Predicted {a.year}")
    ax.set_ylabel(f"Observed {a.year}")
    ax.set_title("Confusion matrix in the window (% of each observed class)", fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "fig_window_confusion.png"), dpi=220)
    plt.close(fig)
    print(f"\nDone. Files are in {a.out_dir}")


if __name__ == "__main__":
    main()
