"""Where does each model look?  MSCA vs CNN vs SVM vs RF inside the Vaigai basin, with Dynamic World as the reference.

The networks are your basin checkpoints (trained on Dynamic World labels with train_msca.py); RF and SVM are fitted here on the centre
pixels of the same training cache.  The script

  1. scans 3 km x 3 km squares inside the basin (a random sample of --n_scan valid squares), classifies each with all four models and
     scores each model by agreement with Dynamic World;
  2. picks the square where MSCA's agreement exceeds the best of the other three by the largest margin (--select max_gap, default), or
     the square you name (--bbox lon0 lat0 lon1 lat1);
  3. in that square picks three centre pixels automatically  A: MSCA right, all others wrong   B: all four right, at a class edge
     C: MSCA wrong, another model right  (so the figure also shows a failure), and draws for each model the sensitivity map =
     which neighbouring pixels change the prediction of the centre pixel (|d logit / d input|, SmoothGrad); RF / SVM see only the centre
     pixel, so their map is the centre pixel by construction;
  4. also plots the distribution of the MSCA margin over ALL scanned squares, and the sensitivity profile averaged over random pixels
     of ALL scanned squares, so the chosen square is shown against the basin as a whole.

BEST-CASE WARNING: choosing the square with the largest margin selects a favourable place.  Label the figure that way in the paper
("square where MSCA's agreement with Dynamic World exceeds the other models' by the largest margin") and quote the basin-wide numbers
printed at the end.  Dynamic World is itself produced by a network that looks at neighbouring pixels, so "agreement" is
agreement with another model, not accuracy against ground truth.

Usage (from D:\\laptop_bundle):
  python basin_context_compare.py --stack data\\rasters28\\vaigai_2024.tif --dw data\\dw_2024.tif ^
      --train_cache data\\cache28\\train_patches.npz --ckpt_msca checkpoints\\msca28_2024.pt --ckpt_cnn checkpoints\\cnn28_2024.pt
  (train the CNN first if you have no checkpoint:  python train_msca.py --arch cnn --train_cache data\\cache28\\train_patches.npz
       --val_cache data\\cache28\\val_patches.npz --out checkpoints\\cnn28_2024.pt)
Options: --n_scan 60  --stride 8  --win_km 3  --select max_gap|median_gap  --bbox lon0 lat0 lon1 lat1  --seed 0  --out_dir outputs\\basin_context
Writes fig_context_maps, fig_window_maps, fig_context_summary (png 600 dpi, pdf, svg, tif), figure_captions.txt, basin_windows.csv, basin_radial.csv.
--tag median_ with --select median_gap keeps a second, typical-square run next to the best-case one.
"""
import argparse
import csv
import os
import sys
import textwrap
import time

import numpy as np
import torch
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

from dl_models import build_model

NAMES = ["Water Bodies", "Trees", "Flooded Vegetation", "Crops", "Built Area", "Bare Ground", "Rangeland"]
COLS = ["#1A5BAB", "#358221", "#87D19E", "#FFDB5C", "#ED022A", "#EDE9E4", "#C6AD8D"]
MODELS = ["MSCA", "CNN", "SVM", "RF"]
LINE = {"MSCA": "#D9731F", "CNN": "#4C78A8", "SVM": "#2E8B57", "RF": "#8B3A3A"}
MARK = ["#00D5FF", "#FFD400", "#FF4FA3"]
C = 16
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False})
CM = ListedColormap(COLS + ["#FFFFFF"])


# ----------------------------------------------------------------------------- networks
class Net:
    def __init__(self, path, device):
        ck = torch.load(path, map_location="cpu")
        self.model = build_model(ck.get("arch", "msca"), **ck["cfg"])
        self.model.load_state_dict(ck["model_state"])
        self.model.to(device).eval()
        self.sel = ck.get("bands")
        self.mean = torch.tensor(ck["band_stats"]["mean"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
        self.std = torch.tensor(ck["band_stats"]["std"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
        self.device, self.amp = device, device.type == "cuda"

    def prep(self, x):
        x = x.to(self.device).float()
        if self.sel is not None:
            x = x[:, self.sel]
        return (x - self.mean) / self.std

    def predict(self, X, bs=512):
        out = []
        for i in range(0, len(X), bs):
            with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                out.append(self.model(self.prep(torch.from_numpy(X[i:i + bs]))).argmax(1).cpu())
        return torch.cat(out).numpy()

    def sens(self, X, n_smooth=0, bs=32, noise=0.15):
        out = []
        for i in range(0, len(X), bs):
            x0 = self.prep(torch.from_numpy(X[i:i + bs]))
            acc, reps = torch.zeros(x0.shape[0], *x0.shape[-2:], device=self.device), max(1, n_smooth)
            for _ in range(reps):
                x = ((x0 + noise * torch.randn_like(x0)) if n_smooth else x0.clone()).detach().requires_grad_(True)
                lo = self.model(x)
                g, = torch.autograd.grad(lo.gather(1, lo.argmax(1, keepdim=True)).sum(), x)
                acc += g.abs().sum(1)
            out.append((acc / reps).detach().cpu())
        return torch.cat(out).numpy()


def unit(m):
    return m / np.maximum(m.sum((-2, -1), keepdims=True), 1e-12)


def radial(m):
    return np.array([m[C - r:C + r + 1, C - r:C + r + 1].sum() for r in range(16)]) / max(m.sum(), 1e-12)


def centre_map():
    m = np.zeros((32, 32), np.float32)
    m[C, C] = 1.0
    return m


# ----------------------------------------------------------------------------- data access
def px_size_m(src):
    if src.crs is not None and src.crs.is_geographic:
        lat = (src.bounds.top + src.bounds.bottom) / 2
        return abs(src.res[0]) * 111320.0 * np.cos(np.radians(lat))
    return abs(src.res[0])


def read_window(src, r0, c0, S, margin=C):
    """(bands, S + 2 margin, S + 2 margin) raw values around the square, zero padded outside the raster."""
    w = Window(c0 - margin, r0 - margin, S + 2 * margin, S + 2 * margin)
    return np.nan_to_num(src.read(window=w, boundless=True, fill_value=0).astype(np.float32))


def read_dw(dwsrc, src, r0, c0, S):
    dst = np.full((S, S), 255, np.uint8)
    reproject(source=rasterio.band(dwsrc, 1), destination=dst, src_transform=dwsrc.transform, src_crs=dwsrc.crs,
              dst_transform=src.window_transform(Window(c0, r0, S, S)), dst_crs=src.crs, resampling=Resampling.nearest,
              dst_nodata=255)
    return dst


def grid_centres(S, stride):
    cs = np.arange(stride // 2, S, stride)
    rr, cc = np.meshgrid(cs, cs, indexing="ij")
    return cs, rr.ravel(), cc.ravel()


def patches_at(arr, rr, cc):
    """32 x 32 patches for centres (rr, cc) given in square coordinates (arr carries a 16 pixel margin)."""
    return np.stack([arr[:, r:r + 32, c:c + 32] for r, c in zip(rr, cc)])


def classify_all(arr, rr, cc, nets, skl):
    X = patches_at(arr, rr, cc)
    out = {k: n.predict(X) for k, n in nets.items()}
    f = X[:, :, C, C]
    for k, m in skl.items():
        out[k] = m.predict(f)
    return out


def score(pred, dw):
    ok = dw < 7
    return (pred[ok] == dw[ok]).mean() * 100 if ok.any() else np.nan


def stretch(rgb, lo=2, hi=98):
    out = np.zeros_like(rgb)
    for b in range(3):
        l, h = np.percentile(rgb[..., b], [lo, hi])
        out[..., b] = np.clip((rgb[..., b] - l) / max(h - l, 1e-6), 0, 1)
    return out


def rgb_of(arr, margin=C):
    a = arr[[2, 1, 0], margin:-margin, margin:-margin] if margin else arr[[2, 1, 0]]
    return np.moveaxis(a, 0, -1)


# ----------------------------------------------------------------------------- selection of examples
def pick_examples(pred, dw, n, rng):
    """Indices (into the n x n centre grid) of examples A, B, C."""
    valid = dw < 7
    ok = {k: pred[k] == dw for k in pred}
    g = dw.reshape(n, n).astype(int)
    edge = np.zeros((n, n), bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            sh = np.roll(np.roll(g, di, 0), dj, 1)
            edge |= sh != g
    edge[0], edge[-1], edge[:, 0], edge[:, -1] = False, False, False, False
    edge = edge.ravel()
    others = [ok["CNN"], ok["SVM"], ok["RF"]]
    all_wrong = ~others[0] & ~others[1] & ~others[2]
    any_right = others[0] | others[1] | others[2]
    sets = [
        [valid & ok["MSCA"] & all_wrong, valid & ok["MSCA"] & ~(others[0] & others[1] & others[2])],
        [valid & ok["MSCA"] & others[0] & others[1] & others[2] & edge, valid & ok["MSCA"] & others[0] & others[1] & others[2]],
        [valid & ~ok["MSCA"] & any_right, valid & ~ok["MSCA"]],
    ]
    desc = ["MSCA right, the others wrong", "all four right, at a class edge", "MSCA wrong, another model right"]
    idx, used = [], []
    for s, d in zip(sets, desc):
        pick = next((m for m in s if m.any()), valid)
        i = int(rng.choice(np.nonzero(pick)[0]))
        idx.append(i)
        used.append(d if any(m.any() for m in s) else "random pixel (no pixel of this kind)")
    return idx, used


# ----------------------------------------------------------------------------- figures (journal layout)
GOOD, BAD = "#1B7F3B", "#C0392B"
STYLE = {"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
         "legend.fontsize": 6.5, "axes.linewidth": 0.6}


def save_all(fig, a, name):
    for ext, kw in (("png", {"dpi": 600}), ("pdf", {}), ("svg", {}), ("tif", {"dpi": 600})):
        try:
            fig.savefig(os.path.join(a.out_dir, f"{a.tag}{name}.{ext}"), **kw)
        except Exception as e:                      # tif needs pillow; never lose the run for it
            print(f"  could not write {name}.{ext}: {e}")
    plt.close(fig)


def class_key(ax, ncol=2):
    ax.axis("off")
    ax.legend(handles=[Patch(fc=c, ec="#555555", lw=0.4, label=n) for c, n in zip(COLS, NAMES)], loc="upper left", ncol=ncol, frameon=False,
              fontsize=6.3, handlelength=1.1, handleheight=0.9, columnspacing=0.8, labelspacing=0.35, borderaxespad=0)


def fig_maps(a, win, arr, dwg, cs, n, ex, ex_txt, preds, sens_ex, sens_avg, S, res_m, info):
    with plt.rc_context(STYLE):
        rgb = stretch(rgb_of(arr))
        fig = plt.figure(figsize=(7.4, 6.0))
        outer = fig.add_gridspec(1, 2, width_ratios=[2.35, 6.0], wspace=0.04, left=0.012, right=0.992, top=0.955, bottom=0.075)
        left = outer[0].subgridspec(2, 1, height_ratios=[2.35, 2.0], hspace=0.06)
        right = outer[1].subgridspec(4, 6, wspace=0.07, hspace=0.42)
        ax = fig.add_subplot(left[0])
        ax.imshow(rgb, interpolation="nearest")
        for k, i in enumerate(ex):
            r, c = cs[i // n], cs[i % n]
            ax.add_patch(Rectangle((c - C - 0.5, r - C - 0.5), 32, 32, fill=False, ec=MARK[k], lw=1.3))
            ax.text(c + C + 3, r - C - 1, "ABC"[k], color=MARK[k], fontsize=8.5, fontweight="bold", ha="left", va="top",
                    path_effects=[pe.withStroke(linewidth=1.6, foreground="black")])
        px = int(round(500 / res_m))
        ax.plot([S * 0.05, S * 0.05 + px], [S * 0.95] * 2, color="white", lw=2.0)
        ax.text(S * 0.05 + px / 2, S * 0.95 - 5, "500 m", color="white", fontsize=6.5, ha="center", va="bottom", fontweight="bold",
                path_effects=[pe.withStroke(linewidth=1.2, foreground="black")])
        ax.set_title("(a)  Sentinel-2 true colour\n" + info, fontsize=7, loc="left", pad=3)
        ax.axis("off")
        kx = fig.add_subplot(left[1])
        kx.axis("off")
        lines = [(MARK[k], "ABC"[k] + "  " + ex_txt[k]) for k in range(3)]
        for j, (col, t) in enumerate(lines):
            kx.text(0.0, 0.98 - j * 0.115, textwrap.fill(t, 34), color=col, fontsize=6.3, fontweight="bold", va="top",
                    transform=kx.transAxes, path_effects=[pe.withStroke(linewidth=0.3, foreground="#333333")])
        lg = kx.inset_axes([0.0, 0.0, 1.0, 0.52])
        class_key(lg)
        cb = kx.inset_axes([0.02, 0.58, 0.55, 0.04])
        cb.imshow(np.linspace(0, 1, 256)[None], cmap="inferno", aspect="auto")
        cb.set_yticks([])
        cb.set_xticks([0, 255])
        cb.set_xticklabels(["low", "high"], fontsize=6)
        cb.tick_params(length=1.5, pad=1)
        kx.text(0.60, 0.605, "sensitivity of the\ncentre-pixel prediction", fontsize=6, va="center", transform=kx.transAxes)
        titles = ["(b)  Window\n(320 m)", "(c)  Dynamic World\n(reference)", "(d)  MSCA", "(e)  CNN", "(f)  SVM", "(g)  RF"]
        for r in range(4):
            for c in range(6):
                a_ = fig.add_subplot(right[r, c])
                a_.set_xticks([])
                a_.set_yticks([])
                for sp in a_.spines.values():
                    sp.set_visible(True)
                    sp.set_linewidth(0.5)
                if r == 0:
                    a_.set_title(titles[c], fontsize=7, pad=3, loc="left")
                if r == 3 and c < 2:
                    a_.axis("off")
                    if c == 0:
                        a_.text(0.0, 0.5, f"Mean over {a._n_avg_win}\nrandom pixels\nof the square", ha="left", va="center", fontsize=6.8,
                                transform=a_.transAxes)
                    continue
                if r < 3:
                    i = ex[r]
                    rr_, cc_ = cs[i // n], cs[i % n]
                    if c == 0:
                        a_.imshow(stretch(rgb_of(arr[:, rr_:rr_ + 32, cc_:cc_ + 32], 0)), interpolation="nearest")
                        a_.plot([C], [C], marker="+", color="white", ms=6, mew=0.9)
                        a_.set_ylabel("ABC"[r], fontsize=9, fontweight="bold", color=MARK[r], rotation=0, labelpad=7, va="center",
                                      path_effects=[pe.withStroke(linewidth=1.0, foreground="#444444")])
                        for sp in a_.spines.values():
                            sp.set_edgecolor(MARK[r])
                            sp.set_linewidth(1.2)
                        continue
                    if c == 1:
                        full = np.full((32, 32), 7)
                        sub = dwg[max(rr_ - C, 0):rr_ + C, max(cc_ - C, 0):cc_ + C]
                        full[:sub.shape[0], :sub.shape[1]] = np.where(sub < 7, sub, 7)
                        a_.imshow(full, cmap=CM, vmin=0, vmax=7, interpolation="nearest")
                        a_.plot([C], [C], marker="+", color="black", ms=6, mew=0.9)
                        a_.set_xlabel(textwrap.fill(NAMES[int(dwg[rr_, cc_])], 14) if dwg[rr_, cc_] < 7 else "no data", fontsize=5.9, labelpad=1.5)
                        continue
                    m = MODELS[c - 2]
                    mp = sens_ex[m][r] if m in sens_ex else centre_map()
                else:
                    m = MODELS[c - 2]
                    mp = sens_avg[m]
                v = mp if m in ("SVM", "RF") else np.minimum(mp, np.percentile(mp, 99.7))
                a_.imshow(v, cmap="inferno", vmin=0, vmax=max(v.max(), 1e-12), interpolation="nearest")
                if r < 3:
                    good = preds[m][ex[r]] == dwg[cs[ex[r] // n], cs[ex[r] % n]]
                    a_.set_xlabel(f"{textwrap.fill(NAMES[int(preds[m][ex[r]])], 12)}\n" + ("(agrees)" if good else "(differs)"), fontsize=5.9, labelpad=1.5,
                                  color=GOOD if good else BAD)
                    for sp in a_.spines.values():
                        sp.set_edgecolor(GOOD if good else BAD)
                        sp.set_linewidth(1.1)
                elif m in ("SVM", "RF"):
                    a_.set_xlabel("centre pixel\nonly", fontsize=5.9, labelpad=1.5)
        save_all(fig, a, "fig_context_maps")


def fig_window_maps(a, arr, dwg, pred_maps, oa, S):
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, 6, figsize=(7.4, 1.95))
        imgs = [stretch(rgb_of(arr)), np.where(dwg < 7, dwg, 7)] + [pred_maps[m] for m in MODELS]
        ttl = ["(a)  Sentinel-2", "(b)  Dynamic World"] + [f"({'cdef'[k]})  {m}  {oa[m]:.1f} %" for k, m in enumerate(MODELS)]
        for ax, im, t in zip(axs, imgs, ttl):
            ax.imshow(im, cmap=CM, vmin=0, vmax=7, interpolation="nearest") if im.ndim == 2 else ax.imshow(im, interpolation="nearest")
            ax.set_title(t, fontsize=6.6, loc="left", pad=2)
            ax.axis("off")
        fig.subplots_adjust(left=0.005, right=0.995, top=0.90, bottom=0.14, wspace=0.04)
        fig.legend(handles=[Patch(fc=c, ec="#555555", lw=0.4, label=n) for c, n in zip(COLS, NAMES)], loc="lower center", ncol=7,
                   fontsize=6.3, frameon=False, handlelength=1.1, columnspacing=1.0)
        save_all(fig, a, "fig_window_maps")


def fig_summary(a, prof, gaps, chosen_gap):
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.7))
        ax = axs[0]
        r = np.arange(16)
        ax.plot(r, (2 * r + 1.0) ** 2 / 961 * 100, color="#8A8A8A", lw=0.9, ls=":", label="uniform over the window")
        for m in MODELS:
            ax.plot(r, prof[m] * 100, color=LINE[m], lw={"SVM": 3.0, "RF": 1.1}.get(m, 1.5), marker="o", ms=2.6, label=m,
                    ls=(0, (2, 2)) if m == "RF" else "-")
        ax.set_xlabel("distance from the centre pixel (pixels of 10 m)")
        ax.set_ylabel("cumulative share of sensitivity (%)")
        ax.set_title("(a)  Where each model looks", loc="left")
        ax.legend(frameon=False, loc="lower right")
        ax = axs[1]
        ax.hist(gaps, bins=np.arange(np.floor(min(gaps)) - 1, np.ceil(max(max(gaps), chosen_gap)) + 2, 2.0), color="#BDBDBD", ec="white", lw=0.5)
        ax.axvline(0, color="#555555", lw=0.7)
        ax.axvline(float(np.median(gaps)), color="#555555", lw=0.9, ls="--", label=f"median {np.median(gaps):+.1f}")
        ax.axvline(chosen_gap, color=LINE["MSCA"], lw=1.8, label=f"square in Fig. 2 ({chosen_gap:+.1f})")
        ax.set_xlabel("MSCA agreement minus best of CNN, SVM, RF (percentage points)")
        ax.set_ylabel(f"number of {a.win_km:g} km squares (n = {len(gaps)})")
        ax.set_title("(b)  The shown square among all scanned squares", loc="left")
        ax.legend(frameon=False, loc="upper left")
        fig.tight_layout(w_pad=1.6)
        save_all(fig, a, "fig_context_summary")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", required=True, help="28-band basin raster of the year (data\\rasters28\\vaigai_2024.tif)")
    ap.add_argument("--dw", required=True, help="Dynamic World 7-class label raster of the same year")
    ap.add_argument("--train_cache", required=True, help="cached training patches (data\\cache28\\train_patches.npz) for RF / SVM")
    ap.add_argument("--ckpt_msca", required=True)
    ap.add_argument("--ckpt_cnn", required=True)
    ap.add_argument("--out_dir", default=os.path.join("outputs", "basin_context"))
    ap.add_argument("--win_km", type=float, default=3.0)
    ap.add_argument("--n_scan", type=int, default=60)
    ap.add_argument("--stride", type=int, default=8, help="spacing of the classified centres inside the scanned squares (pixels)")
    ap.add_argument("--map_stride", type=int, default=4, help="spacing of the centres in the chosen square")
    ap.add_argument("--select", choices=["max_gap", "median_gap"], default="max_gap")
    ap.add_argument("--bbox", type=float, nargs=4, metavar=("LON0", "LAT0", "LON1", "LAT1"), help="use this place instead of a scanned square")
    ap.add_argument("--min_valid", type=float, default=0.95, help="share of a square that must lie inside the basin")
    ap.add_argument("--n_avg", type=int, default=150, help="random pixels for the average map of the chosen square")
    ap.add_argument("--n_basin", type=int, default=300, help="random pixels from all scanned squares for the basin-wide profile")
    ap.add_argument("--smooth", type=int, default=8)
    ap.add_argument("--fit_n", type=int, default=30000)
    ap.add_argument("--svm_n", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="prefix for the output files, e.g. median_ to keep a second run")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device)

    nets = {"MSCA": Net(a.ckpt_msca, device), "CNN": Net(a.ckpt_cnn, device)}
    # ---- RF / SVM on the centre pixel of the same training patches
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    tr = np.load(a.train_cache)
    Xc, yc = tr["X"][:, :, C, C].astype(np.float32), tr["y"]
    i1 = rng.choice(len(yc), min(a.fit_n, len(yc)), replace=False)
    i2 = rng.choice(len(yc), min(a.svm_n, len(yc)), replace=False)
    t0 = time.time()
    skl = {"RF": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=-1, random_state=a.seed).fit(Xc[i1], yc[i1]),
           "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced")).fit(Xc[i2], yc[i2])}
    print(f"RF and SVM fitted on {len(i1)} / {len(i2)} centre pixels ({time.time() - t0:.0f}s)")

    src, dws = rasterio.open(a.stack), rasterio.open(a.dw)
    res_m = px_size_m(src)
    S = int(round(a.win_km * 1000 / res_m))
    print(f"stack {src.height} x {src.width}, pixel {res_m:.1f} m, square = {S} x {S} px")

    # ---- candidate squares
    if a.bbox:
        wnd = from_bounds(*a.bbox, transform=src.window_transform(Window(0, 0, src.width, src.height)))
        cand = [(int(wnd.row_off), int(wnd.col_off))]
    else:
        dec = 30
        thumb = src.read(1, out_shape=(src.height // dec, src.width // dec), resampling=Resampling.nearest) != 0
        k = S // dec
        cand = []
        for r in range(0, src.height - S, S):
            for c in range(0, src.width - S, S):
                if thumb[r // dec:r // dec + k, c // dec:c // dec + k].mean() >= a.min_valid:
                    cand.append((r, c))
        print(f"{len(cand)} candidate squares inside the basin")
        cand = [cand[i] for i in rng.permutation(len(cand))[:a.n_scan]]

    cs, rr, cc = grid_centres(S, a.stride)
    rows, store, pool = [], {}, []
    for ci, (r0, c0) in enumerate(cand):
        arr = read_window(src, r0, c0, S)
        dwg = read_dw(dws, src, r0, c0, S)
        d = dwg[rr, cc]
        centre_ok = arr[:, rr + C, cc + C].any(0)
        ok = (d < 7) & centre_ok
        if ok.sum() < 0.5 * len(d):
            continue
        share = np.bincount(d[ok], minlength=7) / ok.sum()
        pred = classify_all(arr, rr, cc, nets, skl)
        oa = {m: score(np.where(ok, pred[m], 255), np.where(ok, d, 255)) for m in MODELS}
        gap = oa["MSCA"] - max(oa["CNN"], oa["SVM"], oa["RF"])
        div = int((share >= 0.03).sum())
        lon0, lat0, lon1, lat1 = transform_bounds(src.crs, "EPSG:4326", *rasterio.windows.bounds(Window(c0, r0, S, S), src.transform))
        rows.append([ci, r0, c0, f"{lon0:.4f}", f"{lat0:.4f}", f"{lon1:.4f}", f"{lat1:.4f}", div] + [f"{oa[m]:.1f}" for m in MODELS] + [f"{gap:.1f}"])
        store[ci] = (r0, c0, gap, div, oa)
        valid_i = np.nonzero(ok)[0]
        for i in rng.choice(valid_i, min(8, len(valid_i)), replace=False):
            pool.append(arr[:, rr[i]:rr[i] + 32, cc[i]:cc[i] + 32])
        print(f"  square {ci + 1}/{len(cand)}  classes>=3%: {div}  agreement  " + "  ".join(f"{m} {oa[m]:5.1f}" for m in MODELS) + f"   gap {gap:+5.1f}", flush=True)
    if not store:
        sys.exit("no usable square")
    with open(os.path.join(a.out_dir, a.tag + "basin_windows.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "row0", "col0", "lon0", "lat0", "lon1", "lat1", "classes_ge3pct"] + [f"agree_{m}_%" for m in MODELS] + ["MSCA_minus_best_other"])
        w.writerows(rows)

    # ---- choose
    allg = np.array([v[2] for v in store.values()])
    pool_ids = [k for k, v in store.items() if v[3] >= 3] or list(store)
    if a.bbox:
        cid = list(store)[0]
    else:
        gs = np.array([store[k][2] for k in pool_ids])
        cid = pool_ids[int(np.argmax(gs))] if a.select == "max_gap" else pool_ids[int(np.argsort(gs)[len(gs) // 2])]
    r0, c0, gap, div, oa = store[cid]
    print(f"\nchosen square {cid}: {a.select if not a.bbox else 'bbox'}, MSCA margin {gap:+.1f} points, agreement "
          + "  ".join(f"{m} {oa[m]:.1f}" for m in MODELS))
    print("basin-wide over scanned squares: mean agreement " + "  ".join(f"{m} {np.mean([v[4][m] for v in store.values()]):.1f}" for m in MODELS)
          + f"; MSCA best in {100 * np.mean([v[2] > 0 for v in store.values()]):.0f} % of squares; mean margin {allg.mean():+.2f}")

    # ---- the chosen square in detail
    arr, dwg = read_window(src, r0, c0, S), read_dw(dws, src, r0, c0, S)
    cs2, rr2, cc2 = grid_centres(S, a.map_stride)
    n = len(cs2)
    pred = classify_all(arr, rr2, cc2, nets, skl)
    dgrid = dwg[rr2, cc2]
    ex, ex_txt = pick_examples(pred, dgrid, n, rng)
    def _up(p):
        u = np.repeat(np.repeat(p.reshape(n, n), a.map_stride, 0), a.map_stride, 1)
        u = np.pad(u, ((0, max(0, S - u.shape[0])), (0, max(0, S - u.shape[1]))), mode="edge")
        return u[:S, :S]
    pred_maps = {m: _up(pred[m]) for m in MODELS}
    oa_map = {m: score(pred_maps[m], dwg) for m in MODELS}
    fig_window_maps(a, arr, dwg, pred_maps, oa_map, S)
    Xex = patches_at(arr, rr2[ex], cc2[ex])
    sens_ex = {m: unit(nets[m].sens(Xex, a.smooth)) for m in nets}
    sel = rng.choice(np.nonzero(dgrid < 7)[0], min(a.n_avg, int((dgrid < 7).sum())), replace=False)
    a._n_avg_win = len(sel)
    Xavg = patches_at(arr, rr2[sel], cc2[sel])
    sens_avg = {m: unit(nets[m].sens(Xavg)).mean(0) for m in nets}
    sens_avg.update({"SVM": centre_map(), "RF": centre_map()})
    if a.bbox:
        info = f"{a.win_km:g} \u00d7 {a.win_km:g} km, chosen place"
    else:
        rw = rows[[x[0] for x in rows].index(cid)]
        info = f"{a.win_km:g} \u00d7 {a.win_km:g} km, SW corner {float(rw[3]):.3f}\u00b0E {float(rw[4]):.3f}\u00b0N"
    fig_maps_args = dict(a=a, win=None, arr=arr, dwg=dwg, cs=cs2, n=n, ex=ex, ex_txt=ex_txt, preds=pred, sens_ex=sens_ex,
                         sens_avg=sens_avg, S=S, res_m=res_m, info=info)
    fig_maps(**fig_maps_args)

    # ---- basin-wide sensitivity profile
    prof = {"SVM": radial(centre_map()), "RF": radial(centre_map())}
    sel2 = rng.choice(len(pool), min(a.n_basin, len(pool)), replace=False)
    Xb = np.stack([pool[i] for i in sel2])
    for m in nets:
        prof[m] = radial(unit(nets[m].sens(Xb)).mean(0))
    with open(os.path.join(a.out_dir, a.tag + "basin_radial.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model"] + [f"share_within_r{r}_%" for r in range(16)])
        for m in MODELS:
            w.writerow([m] + [f"{v * 100:.1f}" for v in prof[m]])
    print("\nbasin-wide sensitivity (random pixels of all scanned squares): share outside the central 3 x 3 / radius holding 50 %")
    for m in nets:
        print(f"  {m:<5} {100 * (1 - prof[m][1]):5.1f} %   r50 {int(np.argmax(prof[m] >= 0.5))} px")
    fig_summary(a, prof, allg, gap)
    allm = {m: np.mean([v[4][m] for v in store.values()]) for m in MODELS}
    sel_txt = {"max_gap": "the square with the largest margin of MSCA over the best other model (a best-case example)",
               "median_gap": "the square with the median margin of MSCA over the best other model (a typical example)"}[a.select] \
        if not a.bbox else "a place chosen by the authors"
    with open(os.path.join(a.out_dir, a.tag + "figure_captions.txt"), "w", encoding="utf-8") as fh:
        fh.write(
            "Fig. 2. Where each classifier looks when it labels one pixel, shown for a "
            f"{a.win_km:g} km x {a.win_km:g} km square of the Vaigai basin ({info}). The square is {sel_txt}, "
            f"selected from {len(store)} randomly placed squares. (a) Sentinel-2 true-colour image with three centre pixels, A (MSCA agrees with Dynamic World, "
            "the other three do not), B (all four agree, at a class boundary) and C (MSCA differs from Dynamic World, another model agrees). "
            "(b) 320 m window around each centre pixel and (c) the Dynamic World reference. (d)-(g) Sensitivity of the centre-pixel prediction to every input pixel "
            "(absolute input gradient of the predicted-class score, summed over the 28 bands, SmoothGrad, normalised to unit sum) for MSCA and the CNN; "
            "SVM and RF use the centre pixel only. Panel borders and labels are green where the model's class agrees with Dynamic World and red where it differs. "
            "The bottom row is the mean sensitivity over the random pixels of the square. Sensitivity shows what a prediction depends on, not whether the extra context is useful.\n\n"
            f"Fig. 3. Classification of the same square by Dynamic World and the four classifiers. Percentages are the share of pixels that agree with Dynamic World "
            "(agreement with another model's labels, not accuracy against ground truth).\n\n"
            f"Fig. 4. (a) Cumulative share of each model's input sensitivity within a given distance of the centre pixel, averaged over random pixels of all scanned squares; "
            "the dotted line is a model that weights every pixel of the 32 x 32 window equally. "
            f"(b) Distribution over all {len(store)} scanned squares of the difference between MSCA's agreement with Dynamic World and that of the best of CNN, SVM and RF; "
            f"the square in Fig. 2 is marked. Mean agreement over the squares: " + ", ".join(f"{m} {allm[m]:.1f} %" for m in MODELS)
            + f"; MSCA exceeded the best other model in {int((allg > 0).sum())} of {len(allg)} squares (median margin {np.median(allg):+.1f} points).\n")
    print(f"captions written to {a.tag}figure_captions.txt")
    print(f"\nfigures and tables in {a.out_dir}")


if __name__ == "__main__":
    main()
