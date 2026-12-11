"""Publication figure: land-cover maps of the Vaigai Basin, one row per method, one column per year.
Rows: Dynamic World (reference), SVM, Random Forest, MSCA.   Columns: 2020 ... 2025.

  python make_paper_fig_years.py --years 2020 2021 2022 2023 2024 2025 --out_dir outputs\\paper_figs

File names are looked up automatically (first match wins; override with --msca/--svm/--rf/--dw templates, {Y} = year):
  MSCA : outputs\\map_{Y}_s8.tif, outputs\\map28_{Y}_s8.tif, outputs\\map28_{Y}_s16.tif
  SVM  : outputs\\base_{Y}_s8_svm.tif, outputs\\base28_{Y}_s8_svm.tif, outputs\\base28_{Y}_s16_svm.tif
  RF   : the same with _rf
  DW   : data\\dw_{Y}.tif
Every raster is resampled onto one common grid (majority rule, so class maps are not blurred), and
outside-basin pixels are masked using the MSCA map of the same year. Output: PNG (600 dpi), TIFF (600 dpi, LZW), PDF.
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT

import project_lulc as P

DEF = {
    "msca": ["outputs/map_{Y}_s8.tif", "outputs/map28_{Y}_s8.tif", "outputs/map28_{Y}_s16.tif"],
    "svm": ["outputs/base_{Y}_s8_svm.tif", "outputs/base28_{Y}_s8_svm.tif", "outputs/base28_{Y}_s16_svm.tif"],
    "rf": ["outputs/base_{Y}_s8_rf.tif", "outputs/base28_{Y}_s8_rf.tif", "outputs/base28_{Y}_s16_rf.tif"],
    "dw": ["data/dw_{Y}.tif", "data/dw_{Y}_labels.tif"],
}
ROWS = [("dw", "Dynamic World\n(reference)"), ("svm", "SVM"), ("rf", "Random\nForest"), ("msca", "MSCA")]

ap = argparse.ArgumentParser()
ap.add_argument("--years", type=int, nargs="+", default=[2020, 2021, 2022, 2023, 2024, 2025])
for k in DEF:
    ap.add_argument("--" + k, help="file name template with {Y}")
ap.add_argument("--out_dir", default="outputs/paper_figs")
ap.add_argument("--name", default="fig_lulc_years_methods")
ap.add_argument("--width_px", type=int, default=1100, help="pixels across one map panel (600 dpi needs ~700)")
ap.add_argument("--annot", action="store_true", help="print the built-up share in each panel (off by default)")
ap.add_argument("--dpi", type=int, default=600)
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 7, "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42})


def find(kind, y):
    tpls = [getattr(a, kind)] if getattr(a, kind) else DEF[kind]
    for t in tpls:
        p = t.replace("{Y}", str(y))
        if os.path.exists(p):
            return p
    return None


paths = {(k, y): find(k, y) for k, _ in ROWS for y in a.years}
missing = [(k, y) for (k, y), p in paths.items() if p is None]
for (k, y) in missing:
    print(f"  not found: {k} {y}")
ref = next((p for (k, y), p in paths.items() if k == "msca" and p), None)
if ref is None:
    raise SystemExit("no MSCA map found - check the file names / use --msca")
with rasterio.open(ref) as s:
    b = s.bounds
    W = a.width_px
    H = int(round(W * (b.top - b.bottom) / (b.right - b.left)))
    T = from_bounds(b.left, b.bottom, b.right, b.top, W, H)
    CRS = s.crs
print(f"common grid {W} x {H}; extent {b.left:.3f}-{b.right:.3f} E, {b.bottom:.3f}-{b.top:.3f} N")


def grid(path):
    with rasterio.open(path) as s:
        with WarpedVRT(s, crs=CRS, transform=T, width=W, height=H, resampling=Resampling.mode, nodata=255) as v:
            return v.read(1, resampling=Resampling.mode)


maps = {}
for y in a.years:
    mk = grid(paths[("msca", y)]) if paths[("msca", y)] else None
    for k, _ in ROWS:
        p = paths[(k, y)]
        if p is None:
            maps[(k, y)] = None
            continue
        m = mk if k == "msca" else grid(p)
        if k != "msca" and mk is not None:
            m = np.where(mk == 255, 255, m)          # DW (no nodata) and baselines: same basin footprint
        maps[(k, y)] = m

cmap = ListedColormap(P.COLS)
nr, nc = len(ROWS), len(a.years)
pw = 1.07                                             # panel width, inches
ph = pw * H / W
L, R, Tm, Bm = 0.62, 0.06, 0.26, 0.42
fig_w, fig_h = L + nc * pw + (nc - 1) * 0.035 + R, Tm + nr * ph + (nr - 1) * 0.035 + Bm
fig = plt.figure(figsize=(fig_w, fig_h))
ext = (b.left, b.right, b.bottom, b.top)
for i, (k, lab) in enumerate(ROWS):
    for j, y in enumerate(a.years):
        x0 = (L + j * (pw + 0.035)) / fig_w
        y0 = 1 - (Tm + (i + 1) * ph + i * 0.035) / fig_h
        ax = fig.add_axes([x0, y0, pw / fig_w, ph / fig_h])
        m = maps[(k, y)]
        if m is None:
            ax.text(0.5, 0.5, "not available", ha="center", va="center", fontsize=6, color="#777", transform=ax.transAxes)
        else:
            ax.imshow(np.ma.masked_where(m > 6, m), cmap=cmap, vmin=0, vmax=6, interpolation="nearest", extent=ext, aspect="equal")
            if a.annot:
                v = m[m <= 6]
                ax.text(0.98, 0.97, f"Built {100 * (v == P.BUILT).mean():.1f} %", transform=ax.transAxes, fontsize=5,
                        va="top", ha="right", bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8))
        ax.set_xlim(b.left, b.right)
        ax.set_ylim(b.bottom, b.top)
        ax.set_facecolor("white")
        for sp in ax.spines.values():
            sp.set_linewidth(0.4)
            sp.set_color("#555")
        if i == nr - 1 and j % 2 == 0:
            ax.set_xticks(np.arange(np.ceil(b.left * 2) / 2, b.right, 0.5))
            ax.set_xticklabels([f"{t:.1f}°E" for t in ax.get_xticks()], fontsize=5)
            ax.tick_params(axis="x", length=1.5, width=0.4, pad=1)
        else:
            ax.set_xticks([])
        if j == 0:
            ax.set_yticks(np.arange(np.ceil(b.bottom * 2) / 2, b.top, 0.5))
            ax.set_yticklabels([f"{t:.1f}°N" for t in ax.get_yticks()], fontsize=5, rotation=90, va="center")
            ax.tick_params(axis="y", length=1.5, width=0.4, pad=1)
        else:
            ax.set_yticks([])
        if i == 0:
            ax.set_title(str(y), fontsize=8, fontweight="bold", pad=2)
        if j == 0:
            ax.text(-0.30, 0.5, f"({chr(97 + i)}) {lab}", transform=ax.transAxes, rotation=90, ha="center", va="center",
                    fontsize=7, fontweight="bold")
# scale bar (50 km) bottom-left and north arrow right-hand side of the last panel
axl = fig.axes[-1]
km_deg = 50 / (111.32 * np.cos(np.radians((b.top + b.bottom) / 2)))
dx, dy = b.right - b.left, b.top - b.bottom
x0_ = b.left + 0.04 * dx
y1 = b.bottom + 0.07 * dy
axl.plot([x0_, x0_ + km_deg], [y1, y1], color="k", lw=1.2, solid_capstyle="butt")
axl.text(x0_ + km_deg / 2, y1 + 0.03 * dy, "50 km", ha="center", va="bottom", fontsize=5)
xn = b.left + 0.92 * dx
axl.annotate("", xy=(xn, b.bottom + 0.58 * dy), xytext=(xn, b.bottom + 0.40 * dy),
             arrowprops=dict(arrowstyle="-|>", lw=0.6, color="k", mutation_scale=5))
axl.text(xn, b.bottom + 0.60 * dy, "N", ha="center", va="bottom", fontsize=6, fontweight="bold")
hs = [Patch(facecolor=c, edgecolor="#444", lw=0.4, label=n) for c, n in zip(P.COLS, P.NAMES)]
fig.legend(handles=hs, loc="lower center", ncol=7, fontsize=6.5, frameon=False, handlelength=1.2, handleheight=0.9,
           columnspacing=1.3, bbox_to_anchor=(0.5 + (L - R) / 2 / fig_w, 0.0))
for ext_, kw in (("png", dict(dpi=a.dpi)), ("tif", dict(dpi=a.dpi, pil_kwargs={"compression": "tiff_lzw"})), ("pdf", dict(dpi=a.dpi))):
    out = os.path.join(a.out_dir, f"{a.name}.{ext_}")
    try:
        fig.savefig(out, facecolor="white", **kw)
        print("saved", out)
    except OSError as e:
        print("could not save", out, "-", e)
print(f"figure size {fig_w:.2f} x {fig_h:.2f} in (double-column width = 7.2 in)")
