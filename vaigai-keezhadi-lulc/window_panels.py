"""One figure per window: (a) satellite, (b) previous-year MSCA map, (c) observed current-year MSCA map, (d) MSCA prediction.
Windows are read from windows_summary.csv written by batch_windows.py, so exactly the same places are used.
Also writes an all-windows overview (one row per window).

  python window_panels.py --windows outputs\\windows_2025\\windows_summary.csv --stack data\\rasters28\\vaigai_2025.tif ^
     --pred outputs\\suite_2025\\built_only\\lulc_msca_2025.tif --obs outputs\\map_2025_s8.tif --prev outputs\\map_2024_s8.tif ^
     --year 2025 --prev_year 2024 --out_dir outputs\\window_panels_2025
"""
import argparse
import csv
import os
import re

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

ap = argparse.ArgumentParser()
ap.add_argument("--windows", required=True)
ap.add_argument("--stack", required=True)
ap.add_argument("--pred", required=True)
ap.add_argument("--obs", required=True)
ap.add_argument("--prev", required=True)
ap.add_argument("--year", type=int, default=2025)
ap.add_argument("--prev_year", type=int, default=2024)
ap.add_argument("--smooth", type=int, default=3)
ap.add_argument("--out_dir", default="window_panels")
ap.add_argument("--dpi", type=int, default=200)
ap.add_argument("--only", nargs="+", help="words that select windows for the combined paper figure, e.g. Madurai Theni Dam peri Eastern")
ap.add_argument("--best", type=int, help="instead of --only: use the N top-ranked windows (ranking printed; label them as best-case examples in the paper)")
ap.add_argument("--rank", choices=["agreement", "gain"], default="gain",
                help="agreement = MSCA agreement with observed; gain = MSCA minus no-change agreement (default)")
ap.add_argument("--combined_name", default="paper_figure_selected_windows.png")
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)

with rasterio.open(a.pred) as s:
    shape, tr = s.shape, s.transform
pred, obs, prev = (V.read_on_grid(p, shape, a.smooth) for p in (a.pred, a.obs, a.prev))
cmap = ListedColormap(P.COLS)


def sat(bbox, st):
    w = from_bounds(*bbox, transform=st.transform).round_offsets().round_lengths()
    big = max(w.width, w.height)
    sc = (big // 1600 + 1) if big > 1600 else 1
    img = st.read([3, 2, 1], window=w, out_shape=(3, max(1, w.height // sc), max(1, w.width // sc)),
                  boundless=True, fill_value=0).astype("float32")
    valid = (img > 0).all(0)
    if valid.sum() == 0:
        return np.ones(img.shape[1:] + (3,))
    lo, hi = np.percentile(img[:, valid], (2, 98))
    out = np.clip((img - lo) / max(hi - lo, 1), 0, 1) ** (1 / 1.1)
    rgb = np.moveaxis(out, 0, -1)
    rgb[~valid] = 1
    return rgb


def crop(m, bbox):
    w = from_bounds(*bbox, transform=tr).round_offsets().round_lengths()
    r0, c0 = max(int(w.row_off), 0), max(int(w.col_off), 0)
    return m[r0:r0 + int(w.height), c0:c0 + int(w.width)]


rows = list(csv.DictReader(open(a.windows, encoding="utf-8")))
items = []
with rasterio.open(a.stack) as st:
    for r in rows:
        bbox = tuple(float(r[k]) for k in ("lon0", "lat0", "lon1", "lat1"))
        items.append((r["window"], bbox, sat(bbox, st), crop(prev, bbox), crop(obs, bbox), crop(pred, bbox)))

titles = ["Satellite (true colour)", f"{a.prev_year} MSCA map", f"{a.year} MSCA map (observed)", f"{a.year} predicted by MSCA"]
hs = [Patch(facecolor=c, edgecolor="#555", label=n) for c, n in zip(P.COLS, P.NAMES)]


def draw(ax, k, bbox, d):
    ext = (bbox[0], bbox[2], bbox[1], bbox[3])
    if k == 0:
        ax.imshow(d, extent=ext, aspect="auto")
    else:
        ax.imshow(np.ma.masked_where(d == P.NODATA, d), cmap=cmap, vmin=0, vmax=6, interpolation="nearest", extent=ext, aspect="auto")
    ax.tick_params(labelsize=6)


for name, bbox, im, pv, ob, pr in items:
    fig, axs = plt.subplots(1, 4, figsize=(20, 5.6))
    for k, (ax, d) in enumerate(zip(axs, (im, pv, ob, pr))):
        draw(ax, k, bbox, d)
        ax.set_title(f"({'abcd'[k]}) {titles[k]}", fontsize=10, fontweight="bold")
    fig.suptitle(name, fontsize=13, fontweight="bold")
    fig.legend(handles=hs, loc="lower center", ncol=7, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fn = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") + ".png"
    fig.savefig(os.path.join(a.out_dir, fn), dpi=a.dpi)
    plt.close(fig)
    print("saved", fn)

if a.best:
    sc = []
    for r in rows:
        m, n0 = float(r["agreement_MSCA_pct"]), float(r["agreement_no-change_pct"])
        sc.append((m if a.rank == "agreement" else m - n0, r["window"], m, n0))
    sc.sort(reverse=True)
    print(f"\nranking by {a.rank} (all windows):")
    for v, w, m, n0 in sc:
        print(f"  {v:6.1f}   {w:<40} MSCA {m:5.1f}  no-change {n0:5.1f}")
    names = [w for _, w, _, _ in sc[:a.best]]
    items = [it for nm in names for it in items if it[0] == nm]
    print("\nbest-case windows:", names)
elif a.only:
    sel = []
    for w in a.only:
        m = [it for it in items if w.lower() in it[0].lower()]
        if not m:
            raise SystemExit(f"no window matches '{w}'. Names: " + "; ".join(i[0] for i in items))
        if m[0] not in sel:
            sel.append(m[0])
    items = sel
    print("combined figure windows:", [i[0] for i in items])
if a.best:
    a.only = True
    a.combined_name = f"best_{a.best}_by_{a.rank}.png"
n = len(items)
fig, axs = plt.subplots(n, 4, figsize=(16, 3.7 * n), squeeze=False)
for i, (name, bbox, im, pv, ob, pr) in enumerate(items):
    for k, d in enumerate((im, pv, ob, pr)):
        draw(axs[i, k], k, bbox, d)
        if i == 0:
            axs[i, k].set_title(titles[k], fontsize=10, fontweight="bold")
    axs[i, 0].set_ylabel(f"({'abcdefghijkl'[i]}) {name}", fontsize=8, fontweight="bold")
fig.legend(handles=hs, loc="lower center", ncol=7, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.015, 1, 1))
out_name = a.combined_name if a.only else "all_windows_overview.png"
fig.savefig(os.path.join(a.out_dir, out_name), dpi=a.dpi if a.only else 110)
print("saved", out_name, "in", a.out_dir)
