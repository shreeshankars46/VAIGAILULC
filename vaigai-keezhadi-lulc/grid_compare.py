"""Grid comparison for a small area: satellite screenshot, 2023 map, observed 2024 map and predicted 2024 map on the same labelled grid,
plus a table of the built-up share of every grid cell (observed vs predicted).

  python grid_compare.py --image madurai_2024.png --pred outputs\\backtest\\2024_raw\\built_only\\lulc_msca_2024.tif ^
      --obs outputs\\map28_2024_s8.tif --prev outputs\\map_2023_s8.tif --year 2024 --prev_year 2023
Default bbox is the Madurai river-corridor screenshot (estimated from landmarks, good to about +-100 m); override with
  --bbox lon_min lat_min lon_max lat_max     (west, south, east, north corners of the screenshot)
Options: --grid_m 250 (labelled grid size in metres)  --out_dir  --smooth 3
Writes fig_grid_compare.png, fig_grid_builtshare.png, grid_cells.csv, grid_summary.csv in out_dir.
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

K, BUILT, NODATA = 7, P.BUILT, P.NODATA
DEFAULT_BBOX = (78.1163, 9.9127, 78.1511, 9.9343)


def col_label(i):
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="satellite screenshot (north up)")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--obs", required=True)
    ap.add_argument("--prev", required=True)
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--prev_year", type=int, default=2023)
    ap.add_argument("--bbox", type=float, nargs=4, default=DEFAULT_BBOX, metavar=("LON0", "LAT0", "LON1", "LAT1"))
    ap.add_argument("--grid_m", type=float, default=250.0, help="grid cell size in metres (use 500 for the 10 km window)")
    ap.add_argument("--smooth", type=int, default=3)
    ap.add_argument("--earlier", nargs="+", default=[], help="maps of the 2 years before --prev (e.g. 2021 2022); adds the mode-of-3-maps baseline")
    ap.add_argument("--sat_label", default="Google Earth imagery, 26 Jan 2024")
    ap.add_argument("--out_dir", default=os.path.join("outputs", "grid_compare"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    lon0, lat0, lon1, lat1 = a.bbox

    with rasterio.open(a.pred) as s:
        pshape, tr, pred = s.shape, s.transform, s.read(1)
        wn = from_bounds(lon0, lat0, lon1, lat1, tr).round_offsets().round_lengths()
        r0, c0, h, w = int(wn.row_off), int(wn.col_off), int(wn.height), int(wn.width)
    obs = V.read_on_grid(a.obs, pshape, a.smooth)
    prev = V.read_on_grid(a.prev, pshape, a.smooth)
    sl = (slice(r0, r0 + h), slice(c0, c0 + w))
    pred, obs, prev = pred[sl], obs[sl], prev[sl]
    mode3 = P.mode_map([V.read_on_grid(p, pshape, a.smooth)[sl] for p in a.earlier] + [prev]) if a.earlier else None
    if pred.size == 0:
        raise SystemExit("the bbox does not fall on the map")
    # extent of the cropped cells (pixel edges), used so the maps and the screenshot share one frame
    west, north = tr * (c0, r0)
    east, south = tr * (c0 + w, r0 + h)
    ext = (west, east, south, north)
    lat_m = (lat0 + lat1) / 2
    mx, my = 111320 * np.cos(np.radians(lat_m)), 110570.0           # metres per degree
    aspect = (my / mx)

    # ---- grid cells (grid_m wide), measured from the north-west corner of the window
    cw, ch = a.grid_m / mx, a.grid_m / my
    ncol, nrow = int((east - west) // cw), int((north - south) // ch)
    px_w = (east - west) / w
    px_h = (north - south) / h
    cells = []
    fr = {k: np.full((nrow, ncol), np.nan) for k in ("prev", "obs", "pred", "mode")}
    agree = np.full((nrow, ncol), np.nan)
    for i in range(nrow):
        for j in range(ncol):
            x0, x1 = int(round(j * cw / px_w)), int(round((j + 1) * cw / px_w))
            y0, y1 = int(round(i * ch / px_h)), int(round((i + 1) * ch / px_h))
            o, p, q = obs[y0:y1, x0:x1], pred[y0:y1, x0:x1], prev[y0:y1, x0:x1]
            ok = (o != NODATA) & (p != NODATA) & (q != NODATA)
            if ok.sum() < 4:
                continue
            fr["obs"][i, j] = 100 * (o[ok] == BUILT).mean()
            fr["pred"][i, j] = 100 * (p[ok] == BUILT).mean()
            fr["prev"][i, j] = 100 * (q[ok] == BUILT).mean()
            agree[i, j] = 100 * (o[ok] == p[ok]).mean()
            if mode3 is not None:
                fr["mode"][i, j] = 100 * (mode3[y0:y1, x0:x1][ok] == BUILT).mean()
            cells.append([f"{col_label(j)}{i + 1}", f"{fr['prev'][i, j]:.0f}", f"{fr['obs'][i, j]:.0f}", f"{fr['pred'][i, j]:.0f}",
                          f"{fr['pred'][i, j] - fr['obs'][i, j]:+.0f}", f"{agree[i, j]:.0f}"])
    with open(os.path.join(a.out_dir, "grid_cells.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["cell", f"built_{a.prev_year}_pct", f"built_{a.year}_observed_pct", f"built_{a.year}_predicted_pct",
                     "predicted_minus_observed", "class_agreement_pct"])
        wr.writerows(cells)

    valid = (pred != NODATA) & (obs != NODATA) & (prev != NODATA)
    pix_km2 = (px_w * mx / 1000) * (px_h * my / 1000)
    m = np.isfinite(fr["obs"]) & np.isfinite(fr["pred"])
    corr = np.corrcoef(fr["obs"][m], fr["pred"][m])[0, 1] if m.sum() > 2 else float("nan")
    mae = np.abs(fr["obs"][m] - fr["pred"][m]).mean()
    mae0 = np.abs(fr["obs"][m] - fr["prev"][m]).mean()
    corr0 = np.corrcoef(fr["obs"][m], fr["prev"][m])[0, 1] if m.sum() > 2 else float("nan")
    summ = [("window cells (79 m)", int(valid.sum())), ("window area km2", f"{valid.sum() * pix_km2:.2f}"),
            (f"built km2 {a.prev_year}", f"{(prev[valid] == BUILT).sum() * pix_km2:.2f}"),
            (f"built km2 {a.year} observed", f"{(obs[valid] == BUILT).sum() * pix_km2:.2f}"),
            (f"built km2 {a.year} predicted", f"{(pred[valid] == BUILT).sum() * pix_km2:.2f}"),
            ("class agreement predicted vs observed %", f"{100 * (pred[valid] == obs[valid]).mean():.1f}"),
            (f"class agreement {a.prev_year} map (no change) vs observed %", f"{100 * (prev[valid] == obs[valid]).mean():.1f}"),
            (f"grid cells ({a.grid_m:g} m)", int(m.sum())),
            ("built-share correlation per grid cell, predicted vs observed", f"{corr:.3f}"),
            ("built-share correlation per grid cell, no-change map vs observed", f"{corr0:.3f}"),
            ("built-share mean abs error per cell, predicted (points)", f"{mae:.1f}"),
            ("built-share mean abs error per cell, no-change (points)", f"{mae0:.1f}")]
    if mode3 is not None:
        summ += [("class agreement mode-of-3-maps baseline vs observed %", f"{100 * (mode3[valid] == obs[valid]).mean():.1f}"),
                 ("built km2 mode-of-3-maps baseline", f"{(mode3[valid] == BUILT).sum() * pix_km2:.2f}"),
                 ("built-share correlation per grid cell, mode-of-3 baseline vs observed", f"{np.corrcoef(fr['obs'][m], fr['mode'][m])[0, 1]:.3f}"),
                 ("built-share mean abs error per cell, mode-of-3 baseline (points)", f"{np.abs(fr['obs'][m] - fr['mode'][m]).mean():.1f}")]
    with open(os.path.join(a.out_dir, "grid_summary.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["measure", "value"])
        wr.writerows(summ)
    for k, v in summ:
        print(f"  {k:<64}{v}")

    # ---- figure 1: satellite + three maps on the same grid
    cmap = ListedColormap(P.COLS)
    img = plt.imread(a.image)
    ratio = ((east - west) * mx) / ((north - south) * my)
    fw = 6.4
    fig, axs = plt.subplots(2, 2, figsize=(2 * fw + 1.2, 2 * fw / ratio + 2.2))
    step = max(1, int(np.ceil(max(ncol, nrow) / 20)))
    panels = [("satellite", f"(a) {a.sat_label}"), (prev, f"(b) {a.prev_year} MSCA classification"),
              (obs, f"(c) {a.year} MSCA classification (observed)"), (pred, f"(d) {a.year} predicted by MSCA")]
    xt = [west + (j + 0.5) * cw for j in range(ncol)]
    yt = [north - (i + 0.5) * ch for i in range(nrow)]
    for ax, (d, t) in zip(axs.ravel(), panels):
        if isinstance(d, str):
            ax.imshow(img, extent=(lon0, lon1, lat0, lat1), aspect=aspect)   # the screenshot covers exactly --bbox
        else:
            ax.imshow(np.ma.masked_where(d == NODATA, d), cmap=cmap, vmin=0, vmax=6, interpolation="nearest", extent=ext, aspect=aspect)
        for j in range(ncol + 1):
            ax.plot([west + j * cw] * 2, [north, north - nrow * ch], color="k" if not isinstance(d, str) else "w", lw=0.5, alpha=0.7)
        for i in range(nrow + 1):
            ax.plot([west, west + ncol * cw], [north - i * ch] * 2, color="k" if not isinstance(d, str) else "w", lw=0.5, alpha=0.7)
        ax.set_xlim(west, east)
        ax.set_ylim(south, north)
        ax.set_xticks(xt[::step])
        ax.set_xticklabels([col_label(j) for j in range(0, ncol, step)], fontsize=7)
        ax.set_yticks(yt[::step])
        ax.set_yticklabels([str(i + 1) for i in range(0, nrow, step)], fontsize=7)
        ax.tick_params(length=0)
        ax.set_title(t, fontsize=11, fontweight="bold")
    h_ = [Patch(facecolor=c, edgecolor="#555", label=n) for c, n in zip(P.COLS, P.NAMES)]
    fig.legend(handles=h_, loc="lower center", ncol=7, fontsize=9, frameon=False)
    fig.suptitle(f"Grid comparison ({a.grid_m:g} m cells): agreement {100 * (pred[valid] == obs[valid]).mean():.1f} % "
                 f"(no-change {100 * (prev[valid] == obs[valid]).mean():.1f} %)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96), h_pad=3.0)
    fig.savefig(os.path.join(a.out_dir, "fig_grid_compare.png"), dpi=250)
    plt.close(fig)

    # ---- figure 2: built-up share of every cell
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.6 * max(1.0, nrow / ncol) + 0.8))
    items = [(fr["prev"], f"{a.prev_year} built share (%)"), (fr["obs"], f"{a.year} observed built share (%)"),
             (fr["pred"], f"{a.year} predicted built share (%)")]
    for ax, (g, t) in zip(axs, items):
        im = ax.imshow(g, cmap="Reds", vmin=0, vmax=100, aspect="equal")
        for i in range(nrow):
            for j in range(ncol):
                if np.isfinite(g[i, j]) and nrow * ncol <= 450:
                    ax.text(j, i, f"{g[i, j]:.0f}", ha="center", va="center", fontsize=6.5, color="w" if g[i, j] > 60 else "k")
        ax.set_xticks(range(0, ncol, step))
        ax.set_xticklabels([col_label(j) for j in range(0, ncol, step)], fontsize=7)
        ax.set_yticks(range(0, nrow, step))
        ax.set_yticklabels([str(i + 1) for i in range(0, nrow, step)], fontsize=7)
        ax.set_title(t, fontsize=10, fontweight="bold")
    fig.suptitle(f"Built-up share per {a.grid_m:g} m cell: correlation predicted vs observed {corr:.2f} "
                 f"(no-change {corr0:.2f}); mean abs error {mae:.1f} points (no-change {mae0:.1f})", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(a.out_dir, "fig_grid_builtshare.png"), dpi=250)
    plt.close(fig)
    print(f"\nDone. Files are in {a.out_dir}")


if __name__ == "__main__":
    main()
