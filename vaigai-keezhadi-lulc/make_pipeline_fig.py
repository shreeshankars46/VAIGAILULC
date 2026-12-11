"""Simple block-flow figure of the Vaigai LULC forecast and river-corridor encroachment pipeline
(same visual language as the MSCA architecture figure: stage chips on top, coloured blocks, arrows, class legend).

  observed maps + drivers -> [ area demand (how much) | MSCA transition model (where) ] -> spatial allocation
  -> forecast maps -> class change / built area vs river distance / encroachment map

Nothing here is data: the icons are drawings, not results.  The small map thumbnails use your own class maps when they exist
(outputs\\map_YYYY_s8.tif or map28_YYYY_s8.tif, and outputs\\projection_msca\\lulc_msca_YYYY.tif) and otherwise a plain placeholder.

Usage (from D:\\laptop_bundle):
  python make_pipeline_fig.py
  python make_pipeline_fig.py --no_maps          (placeholders only)
Writes pipeline_vaigai.png (600 dpi), .pdf and .svg into --out_dir (default figures).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

COLS = ["#1A5BAB", "#358221", "#87D19E", "#FFDB5C", "#ED022A", "#EDE9E4", "#C6AD8D"]
SHORT = ["Water bodies", "Trees", "Flooded vegetation", "Crops", "Built area", "Bare ground", "Rangeland"]
INK = "#1F2933"
W, H = 120.0, 58.0

# block colours (fill, edge), same family as the MSCA architecture figure
C_IN = ("#FFFFFF", "#7A8794")
C_AREA = ("#FFE9A8", "#D9A82B")
C_MSCA = ("#CFE0F5", "#4C86C6")
C_ALLOC = ("#CDEBC8", "#4FA64B")
C_FORE = ("#F4C9DD", "#C0608F")
C_OUT = ("#E3DAF1", "#8E74BA")
C_CHIP = ("#FFF0D5", "#E8A33D")

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})


def box(ax, x, y, w, h, fc, ec, lw=1.4, r=1.3, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


def txt(ax, x, y, s, fs=6.6, bold=False, italic=False, color=INK, ha="center", va="center", z=5):
    ax.text(x, y, s, fontsize=fs, ha=ha, va=va, color=color, fontweight="bold" if bold else "normal",
            style="italic" if italic else "normal", zorder=z, linespacing=1.25)


def arrow(ax, p0, p1, lw=1.5, color=INK, ms=9, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=6))


def inset(fig, x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def thumb(path, size=60):
    try:
        import rasterio
        from rasterio.enums import Resampling
        with rasterio.open(path) as s:
            sc = size / max(s.height, s.width)
            m = s.read(1, out_shape=(max(1, int(s.height * sc)), max(1, int(s.width * sc))), resampling=Resampling.nearest)
        return np.where(m < 7, m, 7).astype(int)
    except Exception:
        return None


def placeholder(seed, h=36, w=48):
    from scipy import ndimage as ndi
    f = ndi.gaussian_filter(np.random.default_rng(seed).normal(size=(h, w)), 3.0)
    return np.digitize(f, np.quantile(f, [0.03, 0.33, 0.37, 0.67, 0.74, 0.80]))


def framed(ia, lw=0.6):
    ia.set_xticks([])
    ia.set_yticks([])
    for s in ia.spines.values():
        s.set_linewidth(lw)
        s.set_color(INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map_dir", default="outputs")
    ap.add_argument("--proj_dir", default=os.path.join("outputs", "projection_msca"))
    ap.add_argument("--years", type=int, nargs="+", default=[2020, 2021, 2022, 2023, 2024])
    ap.add_argument("--targets", type=int, nargs="+", default=[2025, 2030, 2035, 2040, 2045, 2050])
    ap.add_argument("--cell_m", default="80", help="grid size printed in the footnote")
    ap.add_argument("--no_maps", action="store_true")
    ap.add_argument("--out_dir", default="figures")
    ap.add_argument("--name", default="pipeline_vaigai")
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    cm = ListedColormap(COLS + ["#FFFFFF"])

    fig = plt.figure(figsize=(10, 4.83))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # ---------------------------------------------------------------- stage chips (top row)
    cols = [(1, 17, "Observed maps\n+ drivers"), (22, 54, "Area demand  +\nMSCA transition model"), (59, 76, "Spatial\nallocation"),
            (81, 96, "Forecast\nmaps"), (101, 119, "Analysis\noutputs")]
    for x0, x1, t in cols:
        box(ax, x0, 49.0, x1 - x0, 7.4, *C_CHIP, lw=1.3)
        txt(ax, (x0 + x1) / 2, 52.7, t, fs=7.0)

    # ---------------------------------------------------------------- column 1: inputs
    box(ax, 1, 20, 16, 17, *C_IN)
    n = len(a.years)
    for k in range(n):                                                           # oldest at the back, newest in front
        yr, j = a.years[k], n - 1 - k
        t = None
        if not a.no_maps:
            for pat in (f"map_{yr}_s8.tif", f"map28_{yr}_s8.tif"):
                t = t if t is not None else thumb(os.path.join(a.map_dir, pat), 40)
        ia = inset(fig, 3.0 + 0.95 * j, 25.4 + 0.75 * j - 0.0, 8.0, 5.4)
        ia.imshow(t if t is not None else placeholder(k), cmap=cm, vmin=0, vmax=7, interpolation="nearest", aspect="auto")
        framed(ia)
    txt(ax, 9, 23.6, f"Observed LULC\n{a.years[0]} \u2013 {a.years[-1]}", fs=6.6, bold=True)
    box(ax, 1, 6.5, 16, 11.5, *C_IN)
    xs = [2.6, 7.2, 11.8]
    yy, xx = np.mgrid[0:1:24j, 0:1:24j]
    rng = np.random.default_rng(3)
    from scipy import ndimage as ndi
    lay = [(np.abs(yy - (0.5 + 0.22 * np.sin(5 * xx))), "Blues_r"), (ndi.gaussian_filter(rng.normal(size=(24, 24)), 4) + 0.9 * (1 - xx), "terrain"),
           (np.abs(ndi.gaussian_filter(rng.normal(size=(24, 24)), 2.5)), "YlOrRd")]
    for x, (arr, cmn) in zip(xs, lay):
        ia = inset(fig, x, 12.2, 3.6, 3.6)
        ia.imshow(arr, cmap=cmn, aspect="auto")
        framed(ia)
    txt(ax, 9, 9.4, "Static drivers:\nriver distance \u00b7 elevation \u00b7 slope", fs=5.9)

    # ---------------------------------------------------------------- column 2 top: area demand
    box(ax, 22, 28, 32, 17, *C_AREA)
    txt(ax, 38, 43.0, "Area demand (trend model)", fs=7.4, bold=True)
    txt(ax, 38, 40.9, "decides HOW MUCH each class changes", fs=6.0, italic=True)
    box(ax, 24, 33.6, 28, 5.6, "white", C_AREA[1], lw=0.9, r=0.9)
    txt(ax, 38, 36.4, "Theil\u2013Sen trend of every class, constrained:\nbuilt area never shrinks \u00b7 total area fixed", fs=5.9)
    box(ax, 24, 29.0, 28, 3.6, "white", C_AREA[1], lw=0.9, r=0.9)
    txt(ax, 38, 30.8, "300 Monte-Carlo draws \u2192 10\u201390 % band", fs=5.9)
    arrow(ax, (38, 33.6), (38, 32.6), lw=0.9, ms=6)

    # ---------------------------------------------------------------- column 2 bottom: MSCA transition model
    box(ax, 22, 6.5, 32, 19.5, *C_MSCA)
    txt(ax, 38, 24.2, "MSCA transition model", fs=7.4, bold=True)
    txt(ax, 38, 22.2, "decides WHERE cells change", fs=6.0, italic=True)
    txt(ax, 38, 20.5, "32 \u00d7 32 window of class cells + drivers + time gap", fs=5.6, color="#44525F")
    sc = [("Patch 4\u00d74", "#5B9BD5"), ("Patch 8\u00d78", "#4FB06A"), ("Patch 16\u00d716", "#A5DB2C")]
    for i, (lab, c) in enumerate(sc):
        x = 24.0 + i * 9.5
        box(ax, x, 15.4, 9.0, 3.6, c + "AA", c, lw=0.9, r=0.8)
        txt(ax, x + 4.5, 17.2, lab, fs=5.7)
        arrow(ax, (x + 4.5, 15.4), (x + 4.5, 14.1), lw=0.8, ms=5)
    box(ax, 24, 10.6, 28, 3.5, "white", C_MSCA[1], lw=0.9, r=0.8)
    txt(ax, 38, 12.35, "self-attention \u2192 cross-scale attention \u2192 fusion", fs=5.7)
    arrow(ax, (38, 10.6), (38, 9.5), lw=0.8, ms=5)
    box(ax, 24, 7.2, 28, 2.3, "#FDECEC", "#C85C5C", lw=0.9, r=0.8)
    txt(ax, 38, 8.35, "P(class of centre cell at t + \u0394t)", fs=5.7, bold=True)

    # ---------------------------------------------------------------- column 3: spatial allocation
    box(ax, 59, 13, 17, 27, *C_ALLOC)
    txt(ax, 67.5, 38.0, "Spatial allocation", fs=7.4, bold=True)
    txt(ax, 67.5, 35.9, "applies the target areas\nwhere MSCA says change", fs=5.8, italic=True)
    box(ax, 60.8, 26.8, 13.4, 5.6, "white", C_ALLOC[1], lw=0.9, r=0.8)
    txt(ax, 67.5, 29.6, "rank cells by\nchange probability", fs=5.9)
    box(ax, 60.8, 19.0, 13.4, 6.2, "white", C_ALLOC[1], lw=0.9, r=0.8)
    txt(ax, 67.5, 22.1, "change cells until\nevery class reaches\nits target area", fs=5.9)
    arrow(ax, (67.5, 26.8), (67.5, 25.4), lw=0.8, ms=5)
    txt(ax, 67.5, 16.2, "repeated for each target\nyear, from the previous map", fs=5.4, italic=True, color="#44525F")

    # ---------------------------------------------------------------- column 4: forecast maps
    box(ax, 81, 13, 15, 27, *C_FORE)
    txt(ax, 88.5, 38.0, "Forecast maps", fs=7.4, bold=True)
    sel = [a.targets[0], a.targets[min(2, len(a.targets) - 1)], a.targets[-1]]
    for j in (2, 1, 0):                                                          # j = 0 is the front map
        t = None if a.no_maps else thumb(os.path.join(a.proj_dir, f"lulc_msca_{sel[j]}.tif"), 60)
        ia = inset(fig, 83.0 + 1.5 * (2 - j), 22.0 + 1.4 * j, 8.4, 6.2)
        ia.imshow(t if t is not None else placeholder(10 + j, 40, 52), cmap=cm, vmin=0, vmax=7, interpolation="nearest", aspect="auto")
        framed(ia)
    txt(ax, 88.5, 18.2, "  \u00b7  ".join(str(t) for t in a.targets[:3]) + "\n" + "  \u00b7  ".join(str(t) for t in a.targets[3:]), fs=5.9, bold=True)
    txt(ax, 88.5, 14.6, "7 classes", fs=5.6, italic=True, color="#44525F")

    # ---------------------------------------------------------------- column 5: outputs
    outs = [(33.5, "Class change and\nfrom \u2192 to matrix"), (20.0, "Built area vs distance\nfrom the Vaigai river"),
            (6.5, "Encroachment map:\nnew built area by zone")]
    for y, lab in outs:
        box(ax, 101, y, 18, 11.5, *C_OUT)
        txt(ax, 112.0, y + 8.6, lab, fs=6.1, bold=True)
    # icon 1: bars + matrix
    ia = inset(fig, 103.0, 35.0, 6.5, 3.6)
    for i, (v, c) in enumerate(zip([-0.3, -0.5, -0.2, -0.7, 1.0, 0.2, -0.4], COLS)):
        ia.bar(i, v, color=c, width=0.8, edgecolor=INK, linewidth=0.2)
    ia.axhline(0, color=INK, lw=0.4)
    ia.axis("off")
    ia = inset(fig, 111.0, 34.6, 4.6, 4.0)
    ia.imshow(np.eye(7) * 0.8 + 0.1 * np.random.default_rng(2).random((7, 7)), cmap="Blues", aspect="auto")
    framed(ia, 0.4)
    # icon 2: curve with 1 / 2 / 3 km zones
    ia = inset(fig, 105.0, 21.2, 11.0, 4.6)
    t = np.linspace(0, 6, 60)
    ia.plot(t, np.exp(-t / 1.6), color="#5F6B7A", lw=0.8, ls=(0, (3, 1.6)))
    ia.plot(t, 1.35 * np.exp(-t / 1.9), color=COLS[4], lw=1.0)
    for z in (1, 2, 3):
        ia.axvline(z, color="#9AA5B1", lw=0.5, ls=":")
    ia.set_xticks([])
    ia.set_yticks([])
    for s in ("top", "right"):
        ia.spines[s].set_visible(False)
    ia.patch.set_alpha(0)
    # icon 3: river with distance zones
    ia = inset(fig, 105.0, 7.6, 11.0, 4.6)
    yy2, xx2 = np.mgrid[0:1:40j, 0:1:80j]
    dist = np.abs(yy2 - (0.5 + 0.18 * np.sin(6 * xx2)))
    zone = np.digitize(dist, [0.07, 0.16, 0.26, 0.38])
    ia.imshow(zone, cmap=ListedColormap(["#1A5BAB", "#7A0F1B", "#D3402F", "#F08A4B", "#E4E4E4"]), aspect="auto")
    framed(ia, 0.5)

    # ---------------------------------------------------------------- arrows between stages
    arrow(ax, (17, 30), (22, 37.0))
    arrow(ax, (17, 28), (22, 16.0))
    arrow(ax, (17, 12), (22, 11.5), lw=1.0, ms=7)
    arrow(ax, (54, 36.5), (59, 31.5))
    arrow(ax, (54, 14.5), (59, 21.5))
    arrow(ax, (76, 26.5), (81, 26.5))
    arrow(ax, (96, 28), (101, 39.5))
    arrow(ax, (96, 26.5), (101, 25.8))
    arrow(ax, (96, 25), (101, 12.5))

    # ---------------------------------------------------------------- legend + footnote
    txt(ax, 2.0, 4.6, "LULC classes", fs=6.4, bold=True, ha="left")
    x = 16.0
    for c, nm in zip(COLS, SHORT):
        ax.add_patch(Rectangle((x, 3.7), 2.2, 1.9, fc=c, ec=INK, lw=0.4))
        txt(ax, x + 3.0, 4.65, nm, fs=6.0, ha="left")
        x += 3.4 + 0.46 * len(nm) + 2.2
    txt(ax, 2.0, 1.6, f"Grid \u2248 {a.cell_m} m, 3 \u00d7 3 majority filter on every yearly map.  MSCA transition model trained on all year pairs "
        f"{a.years[0]}\u2192{a.years[-1]} (changed cells oversampled, 64-cell spatial blocks, 20 % held out).  Class areas: constrained trend "
        f"(balance absorbed by Crops 0.6 / Rangeland 0.3 / Trees 0.1).", fs=5.0, ha="left", color="#44525F")

    for ext in ("png", "pdf", "svg"):
        p = os.path.join(a.out_dir, f"{a.name}.{ext}")
        fig.savefig(p, dpi=a.dpi, facecolor="white")
        print("wrote", p)


if __name__ == "__main__":
    main()
