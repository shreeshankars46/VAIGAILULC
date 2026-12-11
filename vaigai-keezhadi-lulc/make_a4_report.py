"""Three A4 (landscape) journal-style pages in one PDF, years 2020-2024 side by side, Times New Roman.
  page 1  maps : columns = years, rows = Dynamic World (reference) | SVM | Random Forest | MSCA (proposed)
  page 2  pies : same grid, class share of the basin area
  page 3  bars : per-class accuracy (SVM / RF / MSCA) for each year + overall accuracy by year

Needs, for each year Y, the files you already made:
  maps : outputs/map_Y_s8.tif  outputs/base_Y_s8_svm.tif  outputs/base_Y_s8_rf.tif  data/dw_Y.tif
         (2024 names map28_2024_s8.tif / base28_2024_s8_*.tif are found automatically)
  tables written by make_figures.py: class_shares_Y.csv and accuracy_Y.csv (in C:\\figs\\Y or C:\\figs)

Usage (from D:\\laptop_bundle):
  python make_a4_report.py --years 2020 2021 2022 2023 2024
  python make_a4_report.py --years 2020 2021 2022 2023 2024 --png      (also saves 300 dpi PNG per page)
"""
import argparse
import csv
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

NAMES = ["Water Bodies", "Trees", "Flooded Vegetation", "Crops", "Built Area", "Bare Ground", "Rangeland"]
SHORT = ["Water", "Trees", "Flooded\nveg.", "Crops", "Built", "Bare", "Range-\nland"]
COLS = ["#1A5BAB", "#358221", "#87D19E", "#FFDB5C", "#ED022A", "#EDE9E4", "#C6AD8D"]
MODEL_COLS = {"SVM": "#4a6fa5", "RF": "#d98c3f", "MSCA": "#2e8b57"}
MODEL_HATCH = {"SVM": "", "RF": "///", "MSCA": ""}
HEAD = {"DW": "Dynamic World\n(reference)", "SVM": "SVM", "RF": "Random Forest", "MSCA": "MSCA\n(proposed)"}
ORDER = ["DW", "SVM", "RF", "MSCA"]
INK, INK2, GRID = "black", "#444444", "#d9d9d9"
W, H = 11.69, 8.27          # A4 landscape, inches
LM, RM, TM, BM = 1.25, 0.35, 0.95, 1.25   # margins (in): left has room for row labels

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Tinos", "DejaVu Serif"],
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
    "text.color": INK, "axes.edgecolor": "black", "axes.linewidth": 0.6,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
})


def first_existing(cands):
    for c in cands:
        if os.path.exists(c):
            return c
    return None


def map_paths(y):
    return {
        "MSCA": first_existing([f"outputs/map_{y}_s8.tif", f"outputs/map28_{y}_s8.tif"]),
        "SVM": first_existing([f"outputs/base_{y}_s8_svm.tif", f"outputs/base28_{y}_s8_svm.tif"]),
        "RF": first_existing([f"outputs/base_{y}_s8_rf.tif", f"outputs/base28_{y}_s8_rf.tif"]),
        "DW": first_existing([f"data/dw_{y}.tif"]),
    }


def read_small(path, max_px):
    with rasterio.open(path) as s:
        f = max(1, int(np.ceil(max(s.width, s.height) / max_px)))
        a = s.read(1, out_shape=(max(1, s.height // f), max(1, s.width // f)), resampling=Resampling.nearest)
        return a, s.bounds


def read_dw(path, mask_path, max_px):
    """Dynamic World labels; outside-basin pixels are masked with the footprint of the MSCA map."""
    a, b = read_small(path, max_px)
    with rasterio.open(path) as d, rasterio.open(mask_path) as m:
        with WarpedVRT(m, crs=d.crs, transform=d.transform, width=d.width, height=d.height,
                       resampling=Resampling.nearest) as v:
            mk = v.read(1, out_shape=a.shape, resampling=Resampling.nearest)
    return np.where(mk == 255, 255, a), b


def find_csv(kind, y, dirs):
    for d in dirs:
        p = os.path.join(d.format(y=y), f"{kind}_{y}.csv")
        if os.path.exists(p):
            return p
    return None


def read_shares(p):
    out = {}
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            out[r["class"]] = r
    cols = {"DW": "Dynamic World", "SVM": "SVM", "RF": "RF", "MSCA": "MSCA"}
    return {k: np.array([float(out[n][c]) for n in NAMES]) for k, c in cols.items()}


def read_acc(p):
    rows = {}
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            rows[r["metric"]] = r
    rec = {m: np.array([float(rows["recall " + n][m]) for n in NAMES]) for m in ("SVM", "RF", "MSCA")}
    ov = {m: float(rows["Overall (balanced)"][m]) for m in ("SVM", "RF", "MSCA")}
    aw = {m: float(rows["Area-weighted"][m]) for m in ("SVM", "RF", "MSCA")}
    return rec, ov, aw


# ---------- layout helpers (everything in inches, origin top-left) ----------
def add_ax(fig, x, y_top, w, h, **kw):
    return fig.add_axes([x / W, 1 - (y_top + h) / H, w / W, h / H], **kw)


def title_block(fig, title, sub):
    fig.text(0.45 / W, 1 - 0.38 / H, title, fontsize=14, fontweight="bold", va="center", ha="left")
    fig.text(0.45 / W, 1 - 0.63 / H, sub, fontsize=9, color=INK2, va="center", ha="left", style="italic")
    fig.add_artist(plt.Line2D([0.45 / W, 1 - 0.35 / W], [1 - 0.78 / H] * 2, color="black", lw=0.8))


def caption(fig, text, y_in):
    fig.add_artist(plt.Line2D([0.45 / W, 1 - 0.35 / W], [y_in / H] * 2, color="black", lw=0.5))
    fig.text(0.45 / W, (y_in - 0.1) / H, textwrap.fill(text, int(W * 14.2)), fontsize=8.5, va="top", ha="left")


def class_legend(fig, y_in):
    h = [Patch(facecolor=c, edgecolor="black", linewidth=0.4, label=n) for c, n in zip(COLS, NAMES)]
    fig.legend(handles=h, loc="center", bbox_to_anchor=(0.5, y_in / H), ncol=7, frameon=False,
               fontsize=9, handlelength=1.4, handleheight=1.0, columnspacing=1.6)


def grid(ncols):
    top, bottom = TM + 0.3, BM
    cw = (W - LM - RM) / ncols
    rh = (H - top - bottom) / 4
    return top, cw, rh


def col_headers(fig, years, top, cw):
    for i, y in enumerate(years):
        fig.text((LM + cw * (i + 0.5)) / W, 1 - (top - 0.12) / H, str(y), ha="center", va="bottom",
                 fontsize=12, fontweight="bold")


def row_labels(fig, top, rh):
    for j, k in enumerate(ORDER):
        fig.text((LM - 0.12) / W, 1 - (top + rh * (j + 0.5)) / H, HEAD[k], ha="right", va="center",
                 fontsize=10, fontweight="bold", linespacing=1.15)


def scale_bar(ax, b, km=50):
    lat = (b.top + b.bottom) / 2
    deg = km / (111.32 * np.cos(np.radians(lat)))
    x0 = b.left + 0.05 * (b.right - b.left)
    y0 = b.bottom + 0.07 * (b.top - b.bottom)
    ax.plot([x0, x0 + deg], [y0, y0], color="black", lw=1.6, solid_capstyle="butt")
    ax.text(x0 + deg / 2, y0 + 0.02 * (b.top - b.bottom), f"{km} km", ha="center", va="bottom", fontsize=6.5)


# ---------- pages ----------
def page_maps(pdf, years, data, bounds):
    set_page(True)
    fig = plt.figure(figsize=(W, H))
    title_block(fig, "Land use / land cover of the Vaigai Basin, 2020\u20132024",
                "Rows: Dynamic World (reference), SVM, Random Forest and the proposed multi-scale cross-attention model (MSCA).")
    top, cw, rh = grid(len(years))
    col_headers(fig, years, top, cw)
    row_labels(fig, top, rh)
    cmap = ListedColormap(COLS)
    aspect = ((bounds.right - bounds.left) * np.cos(np.radians((bounds.top + bounds.bottom) / 2))) / (bounds.top - bounds.bottom)
    for i, y in enumerate(years):
        for j, k in enumerate(ORDER):
            w = min(cw * 0.97, rh * 0.97 * aspect)
            h = w / aspect
            ax = add_ax(fig, LM + cw * i + (cw - w) / 2, top + rh * j + (rh - h) / 2, w, h)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(True); s.set_linewidth(0.6)
            item = data[y]["maps"].get(k)
            if item is None:
                ax.text(0.5, 0.5, "n/a", ha="center", va="center", fontsize=8, color=INK2, transform=ax.transAxes)
                continue
            arr, b = item
            ax.imshow(np.ma.masked_greater(arr, 6), cmap=cmap, vmin=0, vmax=6, interpolation="nearest",
                      extent=(b.left, b.right, b.bottom, b.top), aspect="auto")
            ax.set_xlim(bounds.left, bounds.right)
            ax.set_ylim(bounds.bottom, bounds.top)
            if i == 0 and j == 0:
                scale_bar(ax, bounds)
            if i == len(years) - 1 and j == 0:
                ax.annotate("N", xy=(0.88, 0.93), xytext=(0.88, 0.62), xycoords="axes fraction", textcoords="axes fraction",
                            ha="center", va="bottom", fontsize=8, fontweight="bold",
                            arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9))
    class_legend(fig, BM - 0.28)
    caption(fig, "Fig. 1. Land-cover maps of the Vaigai Basin for 2020\u20132024 (each column is one year, each model trained separately per year). "
                 "Dynamic World is the reference labelling; SVM and Random Forest classify the centre pixel, MSCA classifies a 32\u00d732 patch with "
                 "three context scales.", BM - 0.5)
    pdf.savefig(fig)
    return fig


def set_page(landscape):
    """Switch the global page geometry (inches). Landscape for maps, portrait for pies and bars."""
    global W, H, LM, RM, TM, BM
    if landscape:
        W, H, LM, RM, TM, BM = 11.69, 8.27, 1.25, 0.35, 0.95, 1.25
    else:
        W, H, LM, RM, TM, BM = 8.27, 11.69, 0.8, 0.3, 0.95, 1.5


def page_pies(pdf, years, data):
    set_page(False)
    fig = plt.figure(figsize=(W, H))
    title_block(fig, "Class composition of the Vaigai Basin, 2020\u20132024",
                "Share of basin area (%) by land-cover class; values shown inside slices of 6% or more.")
    top = TM + 0.5
    nr, nc = len(years), 4
    cw, rh = (W - LM - RM) / nc, (H - top - BM) / nr
    for j, k in enumerate(ORDER):
        fig.text((LM + cw * (j + 0.5)) / W, 1 - (top - 0.08) / H, HEAD[k], ha="center", va="bottom",
                 fontsize=10, fontweight="bold", linespacing=1.1)
    for i, y in enumerate(years):
        fig.text((LM - 0.1) / W, 1 - (top + rh * (i + 0.5)) / H, str(y), ha="right", va="center", fontsize=12, fontweight="bold")
        for j, k in enumerate(ORDER):
            s_ = min(cw, rh) * 0.97
            ax = add_ax(fig, LM + cw * j + (cw - s_) / 2, top + rh * i + (rh - s_) / 2, s_, s_)
            sh = data[y]["shares"]
            if sh is None:
                ax.axis("off")
                ax.text(0.5, 0.5, "n/a", ha="center", va="center", fontsize=8, color=INK2, transform=ax.transAxes)
                continue
            v = sh[k]
            wedges, _ = ax.pie(v, colors=COLS, startangle=90, counterclock=False, radius=1.0,
                               wedgeprops=dict(edgecolor="black", linewidth=0.35))
            for w_, val in zip(wedges, v):
                if val >= 6:
                    ang = np.deg2rad((w_.theta1 + w_.theta2) / 2)
                    c = w_.get_facecolor()
                    lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
                    r_ = 0.66 if val >= 12 else 0.74
                    ax.text(r_ * np.cos(ang), r_ * np.sin(ang), f"{val:.0f}", ha="center", va="center",
                            fontsize=8.5, fontweight="bold", color="white" if lum < 0.5 else INK)
            ax.set_aspect("equal")
    h = [Patch(facecolor=c, edgecolor="black", linewidth=0.4, label=n) for c, n in zip(COLS, NAMES)]
    fig.legend(handles=h, loc="center", bbox_to_anchor=(0.5, (BM - 0.28) / H), ncol=4, frameon=False,
               fontsize=9, handlelength=1.4, handleheight=1.0, columnspacing=1.6, labelspacing=0.5)
    caption(fig, "Fig. 2. Percentage of basin area in each land-cover class according to Dynamic World (reference), SVM, Random Forest and MSCA, "
                 "2020\u20132024. Pixels outside the basin boundary are excluded.", 0.62)
    pdf.savefig(fig)
    return fig


def page_bars(pdf, years, data):
    set_page(False)
    ys = [y for y in years if data[y]["acc"] is not None]
    n_panels = len(ys) + 1
    ncol = 2
    nrow = int(np.ceil(n_panels / ncol))
    fig = plt.figure(figsize=(W, H))
    title_block(fig, "Classification accuracy by year and model",
                "Per-class accuracy (recall) on held-out validation points; last panel: overall accuracy by year.")
    handles = [Patch(facecolor=MODEL_COLS[m], hatch=MODEL_HATCH[m], edgecolor="black", linewidth=0.4, label=l)
               for m, l in (("SVM", "SVM"), ("RF", "Random Forest"), ("MSCA", "MSCA (proposed)"))]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 1 - 1.02 / H), ncol=3, frameon=False,
               fontsize=10, handlelength=1.6)
    left, top, bottom = LM, 1.35, 1.45
    gx, gy = 0.65, 0.6
    pw = (W - left - RM - gx * (ncol - 1)) / ncol
    ph = (H - top - bottom - gy * (nrow - 1) - 0.2) / nrow
    bw, x = 0.27, np.arange(7)
    letters = "abcdefghij"
    for n in range(n_panels):
        r, c = divmod(n, ncol)
        ax = add_ax(fig, left + c * (pw + gx), top + 0.15 + r * (ph + gy), pw, ph)
        if n < len(ys):
            y = ys[n]
            rec, ov, aw = data[y]["acc"]
            for m, off in (("SVM", -bw), ("RF", 0.0), ("MSCA", bw)):
                ax.bar(x + off, rec[m], bw * 0.94, color=MODEL_COLS[m], hatch=MODEL_HATCH[m], edgecolor="black", linewidth=0.3)
            for xi, v in zip(x, rec["MSCA"]):
                ax.text(xi + bw, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
            ax.set_xticks(x)
            ax.set_xticklabels(SHORT, fontsize=8)
            ax.set_title(f"({letters[n]}) {y}   SVM {ov['SVM']:.1f} | RF {ov['RF']:.1f} | MSCA {ov['MSCA']:.1f}",
                         fontsize=9, loc="left", fontweight="bold")
        else:
            xs = np.arange(len(ys))
            for m, off in (("SVM", -bw), ("RF", 0.0), ("MSCA", bw)):
                vals = [data[y]["acc"][1][m] for y in ys]
                ax.bar(xs + off, vals, bw * 0.94, color=MODEL_COLS[m], hatch=MODEL_HATCH[m], edgecolor="black", linewidth=0.3)
                for xi, v in zip(xs + off, vals):
                    ax.text(xi, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
            ax.set_xticks(xs)
            ax.set_xticklabels([str(y) for y in ys], fontsize=9)
            ax.set_title(f"({letters[n]}) Overall accuracy by year", fontsize=9, loc="left", fontweight="bold")
        ax.set_ylim(0, 112)
        ax.set_yticks(range(0, 101, 20))
        ax.tick_params(axis="y", labelsize=8, length=3)
        ax.tick_params(axis="x", length=0, pad=3)
        ax.yaxis.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        if c == 0:
            ax.set_ylabel("Accuracy (%)", fontsize=9)
    caption(fig, "Fig. 3. Accuracy of SVM, Random Forest and MSCA against Dynamic World labels for each year, 2020\u20132024: (a\u2013e) per-class recall "
                 "with the MSCA value printed above its bar, panel titles give overall accuracy; (f) overall accuracy on the balanced validation set. "
                 "Models are trained separately for each year.", 0.85)
    pdf.savefig(fig)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=[2020, 2021, 2022, 2023, 2024])
    ap.add_argument("--csv_dirs", nargs="+", default=[r"C:\figs\{y}", r"C:\figs", r"outputs\figures_v2", r"outputs\figures"],
                    help="folders to look for class_shares_Y.csv / accuracy_Y.csv ({y} = year)")
    ap.add_argument("--out", default=r"C:\figs\Vaigai_A4_report.pdf")
    ap.add_argument("--map_px", type=int, default=1200, help="longest side of each downsampled map")
    ap.add_argument("--png", action="store_true", help="also save each page as a 300 dpi PNG")
    a = ap.parse_args()

    years = sorted(a.years)
    data, bounds = {}, None
    for y in years:
        print(f"== {y} ==")
        paths = map_paths(y)
        maps = {}
        for k in ("MSCA", "SVM", "RF"):
            if paths[k] is None:
                print(f"  missing {k} map")
                continue
            maps[k] = read_small(paths[k], a.map_px)
        if "MSCA" in maps:
            bounds = bounds or maps["MSCA"][1]
        if paths["DW"] is None or paths["MSCA"] is None:
            print("  missing Dynamic World map (needs data/dw_Y.tif and the MSCA map for masking)")
        else:
            maps["DW"] = read_dw(paths["DW"], paths["MSCA"], a.map_px)
        sp, ap_ = find_csv("class_shares", y, a.csv_dirs), find_csv("accuracy", y, a.csv_dirs)
        if sp is None or ap_ is None:
            print("  missing class_shares/accuracy CSV (run make_figures.py for this year first)")
        data[y] = {"maps": maps, "shares": read_shares(sp) if sp else None, "acc": read_acc(ap_) if ap_ else None}
    if bounds is None:
        raise SystemExit("No MSCA maps found - nothing to draw")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    figs = []
    with PdfPages(a.out, metadata={"Title": "Vaigai Basin LULC, 2020-2024"}) as pdf:
        figs.append(page_maps(pdf, years, data, bounds))
        figs.append(page_pies(pdf, years, data))
        figs.append(page_bars(pdf, years, data))
    print("Saved", a.out)
    if a.png:
        base = os.path.splitext(a.out)[0]
        for i, f in enumerate(figs, 1):
            f.savefig(f"{base}_page{i}.png", dpi=300)
            print("Saved", f"{base}_page{i}.png")


if __name__ == "__main__":
    main()
