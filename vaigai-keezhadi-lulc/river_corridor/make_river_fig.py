"""Close-up of the Vaigai channel in two years, with an optional water-change panel.
  python make_river_fig.py --a vaigai_river_2020.tif --b vaigai_river_2025.tif --year_a 2020 --year_b 2025 --out_dir figures
Files: 4 bands B2,B3,B4,B8 (x 10000) from export_river_2020_2025.js.  Panels: (a) first year, (b) second year, (c) water change.
Water = NDWI (B3-B8)/(B3+B8) > --thr after a small median filter (removes isolated pixels).  Blue = water in both years, red = water only in the first
year (lost), cyan = water only in the second year (gained).  Water area of each year is printed and written to the caption file.
Single dates and seasonal flow: a water change between two years can reflect rainfall and dam releases, not only a long-term trend.
"""
import argparse, os
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch
from scipy.ndimage import median_filter

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
ap.add_argument("--year_a", default="2020"); ap.add_argument("--year_b", default="2025")
ap.add_argument("--out_dir", default="figures"); ap.add_argument("--name", default=None)
ap.add_argument("--thr", type=float, default=0.0, help="NDWI threshold for water")
ap.add_argument("--change", action="store_true", help="add a third panel with water gained and lost")
ap.add_argument("--grid", type=float, default=0.05, help="graticule spacing in degrees (0 = none)")
ap.add_argument("--scale_km", type=float, default=5.0); ap.add_argument("--dpi", type=int, default=600)
A = ap.parse_args(); A.name = A.name or f"fig_vaigai_river_{A.year_a}_{A.year_b}"; os.makedirs(A.out_dir, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "pdf.fonttype": 42})

def load(p):
    with rasterio.open(p) as s:
        d = s.read().astype("float32") / 10000.0; b = s.bounds; px = abs(s.transform.a) * 111320 * np.cos(np.deg2rad((b.top + b.bottom) / 2))
    return np.moveaxis(d, 0, -1), b, px
def stretch(a, lo=2, hi=98, g=0.85):
    o = np.zeros_like(a)
    for i in range(a.shape[-1]):
        ok = a[..., i] > 0; p0, p1 = np.percentile(a[..., i][ok], [lo, hi]); o[..., i] = np.clip((a[..., i] - p0) / (p1 - p0), 0, 1) ** g
    return o
da, ba, pxa = load(A.a); db, bb, pxb = load(A.b)
if da.shape != db.shape:                                   # same box expected; resample the second onto the first grid if sizes differ by a few pixels
    from skimage.transform import resize
    db = resize(db, da.shape, order=1, preserve_range=True)
rgb_a, rgb_b = stretch(da[..., [2, 1, 0]]), stretch(db[..., [2, 1, 0]])
def water(d):
    nd = (d[..., 1] - d[..., 3]) / (d[..., 1] + d[..., 3] + 1e-6)
    return median_filter(nd > A.thr, size=3)
wa, wb = water(da), water(db)
km2 = lambda w: w.sum() * pxa * pxa / 1e6
print(f"water area (NDWI > {A.thr}): {A.year_a} {km2(wa):.2f} km2, {A.year_b} {km2(wb):.2f} km2; lost {km2(wa & ~wb):.2f}, gained {km2(wb & ~wa):.2f}")
panels = [(rgb_a, f"({'a'}) {A.year_a}, Sentinel-2, true colour"), (rgb_b, f"(b) {A.year_b}, Sentinel-2, true colour")]
n = 3 if A.change else 2
asp = (ba.right - ba.left) * np.cos(np.deg2rad(9.83)) / (ba.top - ba.bottom)
FW = 7.4 if n == 3 else 6.9; ph = (FW - 0.55 - 0.12 * n) / n / asp; FH = ph + 0.95
fig, axs = plt.subplots(1, n, figsize=(FW, FH)); fig.subplots_adjust(left=0.45 / FW, right=1 - 0.1 / FW, top=1 - 0.30 / FH, bottom=(0.62 if n == 3 else 0.5) / FH, wspace=0.12 * n / FW)
HALO = [pe.withStroke(linewidth=1.8, foreground="black")]
if n == 3:
    gray = stretch(da[..., [2, 1, 0]]).mean(-1) * 0.55 + 0.25
    ch = np.dstack([gray, gray, gray])
    ch[wa & wb] = (0.10, 0.36, 0.67); ch[wa & ~wb] = (0.93, 0.01, 0.16); ch[wb & ~wa] = (0.10, 0.80, 0.90)
    panels.append((ch, f"(c) Water change {A.year_a} to {A.year_b}"))
for ax, (im, t) in zip(axs, panels):
    ax.imshow(im, extent=(ba.left, ba.right, ba.bottom, ba.top), aspect=1 / np.cos(np.deg2rad(9.83)), interpolation="lanczos")
    ax.set_title(t, fontsize=7, pad=3)
    if A.grid > 0:
        gx = np.arange(np.ceil(ba.left / A.grid) * A.grid, ba.right, A.grid); gy = np.arange(np.ceil(ba.bottom / A.grid) * A.grid, ba.top, A.grid)
        ax.set_xticks(gx); ax.set_yticks(gy); ax.set_xticklabels([f"{v:.2f}\u00b0E" for v in gx], fontsize=5, rotation=0)
        ax.set_yticklabels([f"{v:.2f}\u00b0N" for v in gy], fontsize=5, rotation=90, va="center")
        ax.tick_params(length=2, width=0.5, pad=1.5); ax.grid(color="white", alpha=0.55, lw=0.4, ls=(0, (3, 3)))
        if ax is not axs[0]:
            ax.set_yticklabels([])
    else:
        ax.set_xticks([]); ax.set_yticks([])
    dy, dx = ba.top - ba.bottom, ba.right - ba.left; km = A.scale_km / (111.32 * np.cos(np.deg2rad(9.83)))
    x0, y0 = ba.left + 0.05 * dx, ba.bottom + 0.06 * dy
    ax.plot([x0, x0 + km], [y0, y0], color="black", lw=3.4, solid_capstyle="butt", zorder=5); ax.plot([x0, x0 + km], [y0, y0], color="white", lw=1.8, solid_capstyle="butt", zorder=6)
    ax.text(x0 + km / 2, y0 + 0.022 * dy, f"{A.scale_km:g} km", color="white", fontsize=6.5, ha="center", va="bottom", fontweight="bold", path_effects=HALO, zorder=7)
    ax.annotate("N", xy=(0.94, 0.93), xytext=(0.94, 0.78), xycoords="axes fraction", textcoords="axes fraction", color="white", fontsize=7.5, ha="center", va="center", fontweight="bold",
                path_effects=HALO, arrowprops=dict(arrowstyle="-|>", color="white", lw=1.2, path_effects=[pe.withStroke(linewidth=2.6, foreground="black")]))
if n == 3:
    fig.legend(handles=[Patch(fc=(0.10, 0.36, 0.67), label="water in both years"), Patch(fc=(0.93, 0.01, 0.16), label=f"water in {A.year_a} only (lost)"),
                        Patch(fc=(0.10, 0.80, 0.90), label=f"water in {A.year_b} only (gained)")], loc="lower center", ncol=3, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 0.17 / FH))
fig.text(0.5, 0.04 / FH, "Water mapped as NDWI > %g. Both years are the same months; river flow also depends on rainfall and dam releases." % A.thr, ha="center", fontsize=6, style="italic")
base = os.path.join(A.out_dir, A.name)
fig.savefig(base + ".png", dpi=A.dpi, facecolor="white"); fig.savefig(base + ".pdf", facecolor="white")
open(base + "_numbers.txt", "w").write(f"water area NDWI>{A.thr}: {A.year_a} {km2(wa):.2f} km2, {A.year_b} {km2(wb):.2f} km2; lost {km2(wa & ~wb):.2f}, gained {km2(wb & ~wa):.2f}\n")
print("saved", base + ".png/.pdf")
