"""River-corridor change from your MSCA class maps: share of every land-cover class within distance bands of the Vaigai river, year by year.

  python corridor_change.py --river data\\vaigai_river.geojson --maps outputs\\map_{Y}_s8.tif --years 2020 2021 2022 2023 2024 2025 --out_dir outputs\\paper_figs
  optional: --bbox 78.20 9.70 78.45 9.90   (west south east north) to measure only the stretch shown in the close-up figure

Bands: 0-0.3 km (channel and banks), 0.3-1 km, 1-3 km.  For each year and band the script writes the % of each class, the basin share for comparison
and the corridor minus basin difference (so a basin-wide classifier change does not look like a corridor change).
Outputs: corridor_shares.csv, fig_corridor_change.png/.pdf (stacked bars by year for each band) and corridor_numbers.txt.
Reading it: these are map-to-map differences; a change smaller than the year-to-year noise of the classifier (compare the bars of neighbouring years) is not a trend.
"""
import argparse, json, os
import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

CLASSES = ["Water Bodies", "Trees", "Flooded Vegetation", "Crops", "Built Area", "Bare Ground", "Rangeland"]
COLS = ["#1A5BAB", "#358221", "#87D19E", "#FFDB5C", "#ED022A", "#EDE9E4", "#C6AD8D"]
BANDS = [(0, 0.3), (0.3, 1.0), (1.0, 3.0)]
ap = argparse.ArgumentParser()
ap.add_argument("--river", required=True); ap.add_argument("--maps", required=True, help="path with {Y}")
ap.add_argument("--years", type=int, nargs="+", default=[2020, 2021, 2022, 2023, 2024, 2025])
ap.add_argument("--bbox", type=float, nargs=4, default=None); ap.add_argument("--out_dir", default=os.path.join("outputs", "paper_figs"))
ap.add_argument("--dpi", type=int, default=600)
A = ap.parse_args(); os.makedirs(A.out_dir, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "pdf.fonttype": 42})

gj = json.load(open(A.river, encoding="utf-8"))
geoms = [f["geometry"] for f in gj["features"]] if "features" in gj else ([gj["geometry"]] if "geometry" in gj else [gj])
first = A.maps.replace("{Y}", str(A.years[0]))
with rasterio.open(first) as s:
    H, W, T = s.height, s.width, s.transform
    lat0 = (s.bounds.top + s.bounds.bottom) / 2
    dx, dy = abs(T.a) * 111.32 * np.cos(np.deg2rad(lat0)), abs(T.e) * 111.32
    rm = features.rasterize([(g, 1) for g in geoms], out_shape=(H, W), transform=T, all_touched=True, fill=0, dtype="uint8").astype(bool)
if not rm.any():
    raise SystemExit("the river layer does not fall on the map (it must be EPSG:4326)")
dist = ndi.distance_transform_edt(~rm, sampling=(dy, dx)).astype("float32")
sel = np.ones((H, W), bool)
if A.bbox:
    w, so, e, n = A.bbox
    cols = np.arange(W); rows = np.arange(H)
    lon = T.c + (cols + 0.5) * T.a; lat = T.f + (rows + 0.5) * T.e
    sel = ((lat[:, None] >= so) & (lat[:, None] <= n)) & ((lon[None, :] >= w) & (lon[None, :] <= e))
print(f"river cells {int(rm.sum())}, pixel {dx * 1000:.0f} x {dy * 1000:.0f} m")
rows_out = []
for y in A.years:
    with rasterio.open(A.maps.replace("{Y}", str(y))) as s:
        m = s.read(1)
    ok = (m <= 6) & sel
    base = np.bincount(m[ok], minlength=7)[:7] / max(ok.sum(), 1) * 100
    for lo, hi in BANDS:
        z = ok & (dist >= lo) & (dist < hi)
        sh = np.bincount(m[z], minlength=7)[:7] / max(z.sum(), 1) * 100
        for k, c in enumerate(CLASSES):
            rows_out.append(dict(year=y, band=f"{lo:g}-{hi:g} km", cls=c, pct=round(sh[k], 2), basin_pct=round(base[k], 2), minus_basin=round(sh[k] - base[k], 2), km2=round(z[m == k].sum() * dx * dy if False else ((m == k) & z).sum() * dx * dy, 2)))
df = pd.DataFrame(rows_out); df.to_csv(os.path.join(A.out_dir, "corridor_shares.csv"), index=False)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.1), sharey=True); fig.subplots_adjust(left=0.07, right=0.995, top=0.88, bottom=0.2, wspace=0.06)
for ax, (lo, hi) in zip(axs, BANDS):
    b = f"{lo:g}-{hi:g} km"; bottom = np.zeros(len(A.years))
    for k, c in enumerate(CLASSES):
        v = np.array([df[(df.year == y) & (df.band == b) & (df.cls == c)].pct.values[0] for y in A.years])
        ax.bar([str(y) for y in A.years], v, bottom=bottom, color=COLS[k], edgecolor="white", lw=0.3); bottom += v
    ax.set_title(f"{lo:g}–{hi:g} km from the river", fontsize=7.5, fontweight="bold"); ax.tick_params(labelsize=6.5)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
axs[0].set_ylabel("Share of the band (%)", fontsize=7.5)
fig.legend(handles=[Patch(fc=COLS[k], label=CLASSES[k]) for k in range(7)], loc="lower center", ncol=7, fontsize=6.3, frameon=False, handlelength=1.1, columnspacing=1.0)
fig.savefig(os.path.join(A.out_dir, "fig_corridor_change.png"), dpi=A.dpi, facecolor="white"); fig.savefig(os.path.join(A.out_dir, "fig_corridor_change.pdf"), facecolor="white")
lines = []
y0, y1 = A.years[0], A.years[-1]
for lo, hi in BANDS:
    b = f"{lo:g}-{hi:g} km"
    for c in ("Built Area", "Trees", "Crops", "Water Bodies", "Bare Ground"):
        a0 = df[(df.year == y0) & (df.band == b) & (df.cls == c)].iloc[0]; a1 = df[(df.year == y1) & (df.band == b) & (df.cls == c)].iloc[0]
        lines.append(f"{b:10s} {c:14s} {y0}: {a0.pct:5.1f} %  {y1}: {a1.pct:5.1f} %  change {a1.pct - a0.pct:+5.1f} points  (basin change {a1.basin_pct - a0.basin_pct:+5.1f})")
open(os.path.join(A.out_dir, "corridor_numbers.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
print("saved corridor_shares.csv, fig_corridor_change.png/.pdf, corridor_numbers.txt")
