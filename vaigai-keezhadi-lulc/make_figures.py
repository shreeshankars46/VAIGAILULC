"""2024 figure set: maps (Dynamic World / SVM / RF / MSCA), class-share pies, accuracy bars.
Usage (from D:\\laptop_bundle):
  python make_figures.py --dw data/dw_2024.tif --msca outputs/map28_2024_s16.tif ^
      --svm outputs/base28_2024_s16_svm.tif --rf outputs/base28_2024_s16_rf.tif ^
      --train_cache data/cache28_raw/train_patches.npz --val_cache data/cache28b/val_patches.npz ^
      --checkpoint checkpoints/msca28_raw.pt --year 2024
Outputs go to outputs/figures/ (3 PNGs + 2 CSV tables)."""
import argparse
import csv
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.patches import Patch
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config
from baselines import centre, msca_predict, per_class_recall

NAMES = config.CLASS_NAMES
COLS = ["#1A5BAB", "#358221", "#87D19E", "#FFDB5C", "#ED022A", "#EDE9E4", "#C6AD8D"]   # your class palette
MODEL_COLS = {"SVM": "#2a78d6", "RF": "#eb6834", "MSCA": "#1baf7a"}                       # validated categorical slots 1-3
LABELS = {"DW": "Dynamic World (reference)", "SVM": "SVM", "RF": "Random Forest",
          "MSCA": "MSCA (multi-scale cross-attention)"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e6e3", "#fcfcfb"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#b9b8b3", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "axes.spines.top": False, "axes.spines.right": False})


def read_small(path, max_px=5000):
    with rasterio.open(path) as s:
        f = max(1, int(np.ceil(max(s.width, s.height) / max_px)))
        a = s.read(1, out_shape=(max(1, s.height // f), max(1, s.width // f)), resampling=Resampling.nearest)
        return a, s.bounds


def read_dw(path, mask_path, max_px=5000):
    """Dynamic World raster. If the export has no nodata value (outside-basin pixels come out as 0 = Water),
    mask everything outside the basin using the footprint of a model map."""
    a, b = read_small(path, max_px)
    with rasterio.open(path) as d, rasterio.open(mask_path) as m:
        with WarpedVRT(m, crs=d.crs, transform=d.transform, width=d.width, height=d.height,
                       resampling=Resampling.nearest) as v:
            mk = v.read(1, out_shape=a.shape, resampling=Resampling.nearest)
    n = int(((mk == 255) & (a == 0)).sum())
    print(f"Dynamic World raster has no nodata value: masked {n:,} outside-basin pixels (always applied) using the model-map footprint")
    return np.where(mk == 255, 255, a), b


def save_fig(fig, path, dpi=200):
    """Save; if Windows refuses (file open in an image viewer), save under a new name instead of crashing."""
    try:
        fig.savefig(path, dpi=dpi)
        print("saved", path)
    except OSError:
        alt = path.replace(".png", f"_{int(time.time())}.png")
        fig.savefig(alt, dpi=dpi)
        print(f"could not overwrite {path} (is it open in a viewer?) - saved {alt} instead")


def shares(a):
    v = a[a <= 6]
    return np.bincount(v, minlength=7)[:7] / max(1, v.size)


def lum(hexcol):
    r, g, b = to_rgb(hexcol)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def main():
    ap = argparse.ArgumentParser()
    for k in ("dw", "msca", "svm", "rf", "train_cache", "val_cache", "checkpoint"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--year", default="2024")
    ap.add_argument("--out_dir", default="outputs/figures")
    ap.add_argument("--bg", default="#d9dcdf", help="map background colour (outside the basin)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    # ---------- maps + shares ----------
    paths = {"DW": a.dw, "SVM": a.svm, "RF": a.rf, "MSCA": a.msca}
    maps = {k: read_small(p) for k, p in paths.items() if k != "DW"}
    maps["DW"] = read_dw(a.dw, a.msca)
    share = {k: shares(m[0]) for k, m in maps.items()}
    b0 = maps["MSCA"][1]
    aspect = 1 / np.cos(np.radians((b0.top + b0.bottom) / 2))
    cmap = ListedColormap(COLS)
    legend_handles = [Patch(facecolor=c, edgecolor="#777", linewidth=0.6, label=n) for c, n in zip(COLS, NAMES)]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2))
    for ax, k in zip(axes.ravel(), ("DW", "SVM", "RF", "MSCA")):
        arr, bnd = maps[k]
        disp = np.ma.masked_greater(arr[::2, ::2], 6)
        ax.imshow(disp, cmap=cmap, vmin=0, vmax=6, interpolation="nearest",
                  extent=(bnd.left, bnd.right, bnd.bottom, bnd.top))
        ax.set_facecolor(a.bg)
        ax.set_xlim(b0.left, b0.right); ax.set_ylim(b0.bottom, b0.top); ax.set_aspect(aspect)
        ax.set_title(LABELS[k], fontsize=12, fontweight="bold", color=INK, loc="left")
        ax.tick_params(labelsize=7.5, length=2)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"Vaigai Basin land use / land cover, {a.year}", fontsize=15, fontweight="bold", x=0.02, ha="left")
    fig.legend(handles=legend_handles, loc="lower center", ncol=7, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96), h_pad=3.0)
    for ax in axes[0]:
        ax.tick_params(axis="x", labelbottom=False)
    save_fig(fig, os.path.join(a.out_dir, f"fig1_maps_{a.year}.png"))
    plt.close(fig)

    # ---------- pies ----------
    fig, axes = plt.subplots(1, 4, figsize=(17, 7.6))
    for ax, k in zip(axes, ("DW", "SVM", "RF", "MSCA")):
        vals = share[k] * 100
        wedges, _, auto = ax.pie(vals, colors=COLS, startangle=90, counterclock=False, radius=1.0,
                                 autopct=lambda p: f"{p:.1f}%" if p >= 5 else "", pctdistance=0.7,
                                 wedgeprops=dict(edgecolor="#777", linewidth=0.5), textprops=dict(fontsize=10))
        for w, t, c in zip(wedges, auto, COLS):
            t.set_color("#ffffff" if lum(c) < 0.45 else INK)
        ax.set_title(LABELS[k], fontsize=12, fontweight="bold", loc="center", pad=10)
        ax.legend(wedges, [f"{n}   {v:.1f}%" for n, v in zip(NAMES, vals)], loc="upper center",
                  bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=9.5)
    fig.suptitle(f"Share of basin area by class, {a.year}", fontsize=15, fontweight="bold", x=0.02, ha="left")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.30, wspace=0.12)
    fig.text(0.02, 0.012, "Dynamic World = most frequent label over the year, regrouped to the 7 classes (grass + shrub = Rangeland). "
             "Model shares are measured on the predicted maps.", fontsize=8.8, color=INK2, va="bottom")
    save_fig(fig, os.path.join(a.out_dir, f"fig2_class_share_pies_{a.year}.png"))
    plt.close(fig)

    # ---------- accuracy ----------
    tr, va = np.load(a.train_cache), np.load(a.val_cache)
    Ftr = centre(tr["X"]).astype(np.float64); Fva = centre(va["X"]).astype(np.float64)
    ytr, yva = tr["y"], va["y"]
    rf = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=0).fit(Ftr, ytr)
    sc = StandardScaler().fit(Ftr)
    svm = SVC(kernel="rbf", C=10, gamma="scale").fit(sc.transform(Ftr), ytr)
    preds = {"SVM": svm.predict(sc.transform(Fva)), "RF": rf.predict(Fva),
             "MSCA": msca_predict(a.checkpoint, va["X"])}
    pi = share["DW"]
    rec = {k: per_class_recall(yva, p) * 100 for k, p in preds.items()}
    overall = {k: {"Overall (balanced)": (p == yva).mean() * 100,
                   "Area-weighted": float(pi @ rec[k]),
                   "Macro F1": f1_score(yva, p, average="macro") * 100,
                   "Kappa x100": cohen_kappa_score(yva, p) * 100} for k, p in preds.items()}

    fig = plt.figure(figsize=(16, 7.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[3.1, 1.5], wspace=0.14)
    order = ("SVM", "RF", "MSCA")
    w = 0.26
    ax = fig.add_subplot(gs[0])
    x = np.arange(7)
    for i, k in enumerate(order):
        pos = x + (i - 1) * (w + 0.02)
        ax.bar(pos, rec[k], w, color=MODEL_COLS[k], label=LABELS[k])
        for xi, v in zip(pos, rec[k]):
            ax.text(xi, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([n.replace(" ", "\n", 1) for n in NAMES], fontsize=10)
    ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("Per-class accuracy (%)")
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title("Per-class accuracy", loc="left", fontsize=12, fontweight="bold")

    ax2 = fig.add_subplot(gs[1])
    metrics = list(next(iter(overall.values())).keys())
    x2 = np.arange(len(metrics))
    for i, k in enumerate(order):
        pos = x2 + (i - 1) * (w + 0.02)
        vals = [overall[k][m] for m in metrics]
        ax2.bar(pos, vals, w, color=MODEL_COLS[k])
        for xi, v in zip(pos, vals):
            ax2.text(xi, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=INK, rotation=90)
    ax2.set_xticks(x2); ax2.set_xticklabels([m.replace(" ", "\n", 1) for m in metrics], fontsize=9.5)
    ax2.set_ylim(0, 108); ax2.set_yticks(range(0, 101, 20))
    ax2.yaxis.grid(True, color=GRID); ax2.set_axisbelow(True)
    ax2.set_title("Overall", loc="left", fontsize=12, fontweight="bold")

    fig.legend(handles=[Patch(color=MODEL_COLS[k], label=LABELS[k]) for k in order], loc="upper right",
               ncol=3, frameon=False, fontsize=10.5, bbox_to_anchor=(0.99, 0.985))
    fig.suptitle(f"Classification accuracy, {a.year}", fontsize=15, fontweight="bold", x=0.02, ha="left", y=0.985)
    fig.text(0.02, 0.012, f"Measured on {len(yva):,} held-out validation points (separate ~5.5 km blocks) against Dynamic World labels, "
             "not field-verified ground truth. Dynamic World is the reference, so it is not scored.\n"
             "Area-weighted = each class's accuracy weighted by its real share of the basin (from the Dynamic World map).",
             fontsize=8.8, color=INK2, va="bottom")
    fig.subplots_adjust(left=0.06, right=0.985, top=0.86, bottom=0.2)
    save_fig(fig, os.path.join(a.out_dir, f"fig3_accuracy_{a.year}.png"))
    plt.close(fig)

    # ---------- tables ----------
    with open(os.path.join(a.out_dir, f"class_shares_{a.year}.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["class", "Dynamic World", "SVM", "RF", "MSCA"])
        for i, n in enumerate(NAMES):
            wr.writerow([n] + [f"{share[k][i] * 100:.2f}" for k in ("DW", "SVM", "RF", "MSCA")])
    with open(os.path.join(a.out_dir, f"accuracy_{a.year}.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["metric", "SVM", "RF", "MSCA"])
        for i, n in enumerate(NAMES):
            wr.writerow([f"recall {n}"] + [f"{rec[k][i]:.1f}" for k in order])
        for m in metrics:
            wr.writerow([m] + [f"{overall[k][m]:.1f}" for k in order])
    print("\nClass shares (% of basin):")
    print(f"{'':20s}{'DW':>8s}{'SVM':>8s}{'RF':>8s}{'MSCA':>8s}")
    for i, n in enumerate(NAMES):
        print(f"{n:20s}" + "".join(f"{share[k][i] * 100:8.1f}" for k in ("DW", "SVM", "RF", "MSCA")))
    print("\nAccuracy:")
    for m in metrics:
        print(f"{m:20s}" + "".join(f"{overall[k][m]:8.1f}" for k in order))
    print(f"\nSaved figures to {a.out_dir}")


if __name__ == "__main__":
    main()
