"""MSCA-driven LULC prediction (2025-2050) and class-change graphs for the Vaigai Basin.

How it differs from project_lulc.py
  project_lulc.py places new built area with a logistic regression and the other classes by simple neighbour counts.
  Here the placement is learned by the SAME multi-scale cross-attention transformer (msca.py), now used as a
  spatio-temporal transition model:
    input  : a 32 x 32 window (80 m cells -> 2.5 km) of the class map at year t, one-hot (7 classes + outside),
             optional static layers (distance to the Vaigai river, elevation, slope) and the time gap
    output : the class of the CENTRE cell at year t + gap
  It is trained on every pair of observed years (2020->2021, 2020->2022, ... 2023->2024), with the changed cells
  oversampled so the network learns WHERE change happens (spatial 64-cell blocks, 20 % held out for validation).
  Per-scale self-attention sees the local neighbourhood (4x4 tokens), the middle scale the town/field pattern
  (8x8) and the coarsest scale the landscape (16x16); cross-scale attention lets them exchange information.

  How much change happens is NOT left to the network (it would simply predict "no change"). The class areas come from
  the constrained Theil-Sen trend of project_lulc.py (Built never shrinks, areas >= 0, total = basin area, plus a
  10-90 % noise band); the MSCA transition probabilities decide WHICH cells change, step by step to each target year.

Outputs (default folder outputs/projection_msca)
  msca_transition.pt                    trained transition model
  training_metrics.json                 validation accuracy, accuracy on changed cells, built-gain AUC vs a distance baseline
  lulc_msca_YEAR.tif                    predicted class maps
  lulc_msca_2035_map.png                map in the style of your QGIS layout
  area_projection_msca.png              historical + predicted areas per class with the noise band
  class_change_bars.png                 net change of every class (km2 and %) relative to the last observed year
  class_transitions_2035_2050.png       from -> to matrices (km2), which class turns into which
  areas_projection_msca.csv, class_change_km2.csv, transitions_YEAR.csv, map_areas_msca.csv

Usage (from D:\\laptop_bundle, needs msca.py and project_lulc.py in the same folder):
  python predict_future_msca.py --river data\\vaigai_river.geojson --stack data\\rasters28\\vaigai_2024.tif
  python predict_future_msca.py --use_ckpt outputs\\projection_msca\\msca_transition.pt     (skip training, only roll out)
  python predict_future_msca.py --years 2020 2021 2022 2023 --targets 2030 2035 2050
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from rasterio import features
from rasterio.enums import Resampling
from scipy import ndimage as ndi
from sklearn.metrics import roc_auc_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from msca import build_msca
import project_lulc as P

NAMES, COLS, BUILT, NODATA = P.NAMES, P.COLS, P.BUILT, P.NODATA
SHORT = ["Water", "Trees", "Flooded", "Crops", "Built", "Bare", "Range"]
PATCH = 32


# ----------------------------------------------------------------------------- data
def smooth_map(m, size):
    """Majority filter that removes isolated-pixel flicker between the per-year classifications."""
    if size <= 1:
        return m
    best = np.full(m.shape, -1.0, np.float32)
    arg = np.zeros(m.shape, np.uint8)
    for k in range(7):
        f = ndi.uniform_filter((m == k).astype(np.float32), size=size, mode="nearest") + 0.01 * (m == k)
        upd = f > best
        best[upd] = f[upd]
        arg[upd] = k
    arg[m == NODATA] = NODATA
    return arg


def norm01(a, valid):
    lo, hi = np.percentile(a[valid], [2, 98])
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


class Cube:
    """Class maps (and static layers) padded and held on the device; builds model inputs for lists of centre cells."""

    def __init__(self, maps, statics, device):
        T, H, W = maps.shape
        h = PATCH // 2
        mp = np.full((T, H + 2 * h + PATCH, W + 2 * h + PATCH), 7, np.uint8)
        mp[:, h:h + H, h:h + W] = np.where(maps == NODATA, 7, maps)
        self.maps = torch.from_numpy(mp).to(device)
        self.S = 0 if statics is None else statics.shape[0]
        self.statics = None
        if self.S:
            sp = np.zeros((self.S, mp.shape[1], mp.shape[2]), np.float16)
            sp[:, h:h + H, h:h + W] = statics
            self.statics = torch.from_numpy(sp).to(device)
        self.off = torch.arange(PATCH, device=device)
        self.device = device

    @property
    def n_bands(self):
        return 8 + self.S + 1

    def batch(self, ti, r, c, gap):
        rows = (r[:, None] + self.off[None])[:, :, None]            # padded index = r + off  (window r-16 .. r+15)
        cols = (c[:, None] + self.off[None])[:, None, :]
        x = F.one_hot(self.maps[ti[:, None, None], rows, cols].long(), 8).permute(0, 3, 1, 2).float()
        parts = [x]
        if self.statics is not None:
            parts.append(self.statics[:, rows, cols].permute(1, 0, 2, 3).float())
        parts.append((gap.float() / 5.0).view(-1, 1, 1, 1).expand(-1, 1, PATCH, PATCH))
        return torch.cat(parts, 1)


def sample_pairs(maps, n_per_pair, rng, block=64):
    """Training/validation cells for every pair of years: changed cells plus an equal number of unchanged cells."""
    T, H, W = maps.shape
    rr, cc = np.mgrid[0:H, 0:W]
    isval = ((cc // block) * 7 + (rr // block) * 13) % 5 == 0
    out = {"train": [], "val": []}
    for i in range(T):
        for j in range(i + 1, T):
            a, b = maps[i], maps[j]
            valid = (a != NODATA) & (b != NODATA)
            ch, st = valid & (a != b), valid & (a == b)
            for split, sm in (("train", ~isval), ("val", isval)):
                n = n_per_pair if split == "train" else max(1, n_per_pair // 4)
                idx_c = np.flatnonzero((ch & sm).ravel())
                if len(idx_c) == 0:
                    continue
                idx_c = rng.choice(idx_c, min(n, len(idx_c)), replace=False)
                idx_s = np.flatnonzero((st & sm).ravel())
                idx_s = rng.choice(idx_s, min(len(idx_c), len(idx_s)), replace=False)
                for idx in (idx_c, idx_s):
                    r, c = np.divmod(idx, W)
                    out[split].append(np.stack([np.full_like(r, i), np.full_like(r, j), r, c], 1))
    return {k: np.concatenate(v) for k, v in out.items()}


# ----------------------------------------------------------------------------- model
def augment(x):
    k = int(np.random.randint(4))
    if k:
        x = torch.rot90(x, k, (2, 3))
    if np.random.rand() < 0.5:
        x = torch.flip(x, (3,))
    return x


@torch.no_grad()
def evaluate(model, cube, maps_t, dist_built, years, S, device, use_amp, bs=1024):
    model.eval()
    ti, tj, r, c = [torch.from_numpy(S[:, k]).to(device) for k in range(4)]
    yrs = torch.tensor(years, device=device)
    gap = yrs[tj] - yrs[ti]
    y = maps_t[tj, r, c].long()
    cur = maps_t[ti, r, c].long()
    probs = []
    for s in range(0, len(y), bs):
        sl = slice(s, s + bs)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=use_amp):
            lg = model(cube.batch(ti[sl], r[sl], c[sl], gap[sl]))
        probs.append(F.softmax(lg.float(), 1).cpu())
    p = torch.cat(probs).numpy()
    y, cur = y.cpu().numpy(), cur.cpu().numpy()
    pred = p.argmax(1)
    chg = y != cur
    res = dict(n_val=int(len(y)), acc=float((pred == y).mean()), persistence_acc=float((cur == y).mean()),
               acc_on_changed=float((pred[chg] == y[chg]).mean()) if chg.any() else float("nan"),
               acc_on_unchanged=float((pred[~chg] == y[~chg]).mean()) if (~chg).any() else float("nan"))
    nb = cur != BUILT                                                   # new built area: model vs distance baseline
    lab = (y == BUILT) & nb
    if lab.sum() > 20 and (nb & ~lab).sum() > 20:
        d = dist_built[S[:, 0], S[:, 2], S[:, 3]]
        res["built_gain_auc_msca"] = float(roc_auc_score(lab[nb], p[nb, BUILT]))
        res["built_gain_auc_distance_baseline"] = float(roc_auc_score(lab[nb], -d[nb]))
    return res


def fit(model, cube, maps_t, dist_built, years, tr, va, args, device, use_amp):
    ti, tj, r, c = [torch.from_numpy(tr[:, k]).to(device) for k in range(4)]
    yrs = torch.tensor(years, device=device)
    gap = yrs[tj] - yrs[ti]
    y = maps_t[tj, r, c].long()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    best, best_state, best_res = -1, None, None
    N = len(y)
    print(f"training on {N:,} cells, validating on {len(va):,}")
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, perm, tot = time.time(), torch.randperm(N, device=device), 0.0
        for s in range(0, N, args.batch):
            b = perm[s:s + args.batch]
            x = augment(cube.batch(ti[b], r[b], c[b], gap[b]))
            with torch.autocast(device, dtype=torch.bfloat16, enabled=use_amp):
                loss = crit(model(x), y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss) * len(b)
        sched.step()
        res = evaluate(model, cube, maps_t, dist_built, years, va, device, use_amp)
        flag = ""
        if res["acc"] > best:
            best, best_res = res["acc"], res
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            flag = "  <- best"
        extra = ""
        if "built_gain_auc_msca" in res:
            extra = f" | built-gain AUC {res['built_gain_auc_msca']:.3f} (distance baseline {res['built_gain_auc_distance_baseline']:.3f})"
        print(f"epoch {ep:>2}/{args.epochs} loss {tot / N:.4f} | val acc {res['acc']:.3f} (persistence {res['persistence_acc']:.3f}, "
              f"on changed cells {res['acc_on_changed']:.3f}){extra} [{time.time() - t0:.0f}s]{flag}")
    model.load_state_dict(best_state)
    return best_res


@torch.no_grad()
def predict_probs(model, statics, cur, basin, gap, ps, device, use_amp, bs=2048):
    """Class probabilities for the next step, evaluated every `ps` cells and repeated over the ps x ps block."""
    H, W = cur.shape
    cube = Cube(cur[None], statics, device)
    rows = np.minimum(np.arange(ps // 2, H + ps, ps)[: -(-H // ps)], H - 1)
    cols = np.minimum(np.arange(ps // 2, W + ps, ps)[: -(-W // ps)], W - 1)
    Hc, Wc = len(rows), len(cols)
    ok = basin[rows[:, None], cols[None, :]]
    ri, ci = np.nonzero(ok)
    Pc = np.zeros((7, Hc, Wc), np.float16)
    g = torch.tensor(float(gap), device=device)
    model.eval()
    for s in range(0, len(ri), bs):
        r = torch.from_numpy(rows[ri[s:s + bs]]).to(device)
        c = torch.from_numpy(cols[ci[s:s + bs]]).to(device)
        ti = torch.zeros(len(r), dtype=torch.long, device=device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=use_amp):
            lg = model(cube.batch(ti, r, c, g.expand(len(r))))
        Pc[:, ri[s:s + bs], ci[s:s + bs]] = F.softmax(lg.float(), 1).cpu().numpy().T.astype(np.float16)
    return np.repeat(np.repeat(Pc, ps, 1), ps, 2)[:, :H, :W]


# ----------------------------------------------------------------------------- allocation
def allocate_scored(cur, basin, target_counts, probs, rng, noise):
    """Move cells until the class counts equal target_counts; the MSCA probabilities choose which cells."""
    cur = cur.copy()
    counts = np.bincount(cur[basin], minlength=7).astype(np.int64)
    delta = target_counts - counts
    budget = np.where(delta < 0, -delta, 0).astype(np.int64)
    budget[BUILT] = 0                                              # built area is never converted back
    gain = np.where(delta > 0, delta, 0).astype(np.int64)
    if gain.sum() > budget.sum():
        gain = np.floor(gain * budget.sum() / max(gain.sum(), 1)).astype(np.int64)
    for g in np.argsort(-gain):
        need = int(gain[g])
        if need <= 0:
            continue
        weights = {l: budget[l] * w for l, w in P.ALLOW[g].items() if budget[l] > 0}
        if not weights:
            weights = {l: float(budget[l]) for l in range(7) if budget[l] > 0 and l != BUILT}
        takes = P.split_need(need, {l: int(budget[l]) for l in weights}, weights) if weights else {}
        short = need - sum(takes.values())
        if short > 0:
            spare = {l: int(budget[l]) - takes.get(l, 0) for l in range(7)
                     if l not in (BUILT, g) and int(budget[l]) - takes.get(l, 0) > 0}
            if spare:
                for l, n in P.split_need(short, spare, {l: float(v) for l, v in spare.items()}).items():
                    takes[l] = takes.get(l, 0) + n
        if not takes:
            continue
        sc = probs[g].astype(np.float32)
        if noise > 0:
            sc = sc + noise * (sc[basin].std() + 1e-6) * rng.standard_normal(sc.shape).astype(np.float32)
        flat_sc, flat_cur = sc.ravel(), cur.ravel()
        for l, n in takes.items():
            if n <= 0:
                continue
            cand = np.flatnonzero(((cur == l) & basin).ravel())
            s_ = flat_sc[cand]
            pick = cand if n >= len(cand) else cand[np.argpartition(-s_, n - 1)[:n]]
            flat_cur[pick] = g
            budget[l] -= len(pick)
    return cur


def transition_matrix(a, b, basin, pix_km2):
    m = np.bincount((a[basin].astype(np.int64) * 7 + b[basin]), minlength=49).reshape(7, 7)
    return m * pix_km2


# ----------------------------------------------------------------------------- class-change figures
def fig_class_change_bars(path, base_year, targets, base_area, proj):
    """proj: (7, T) predicted areas. Net change per class relative to base_year, km2 and %."""
    d = proj - base_area[:, None]
    pct = np.where(base_area[:, None] >= 1.0, 100 * d / np.maximum(base_area[:, None], 1e-9), np.nan)
    cmap = plt.get_cmap("viridis")
    cols = [cmap(0.1 + 0.8 * i / max(1, len(targets) - 1)) for i in range(len(targets))]
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 8.2), sharex=True)
    x, bw = np.arange(7), 0.8 / len(targets)
    for ax, vals, ylab in ((axes[0], d, "Net change in area (km\u00b2)"), (axes[1], pct, "Net change (%)")):
        for i, t in enumerate(targets):
            xs = x + (i - (len(targets) - 1) / 2) * bw
            ax.bar(xs, vals[:, i], bw * 0.92, color=cols[i], edgecolor="black", linewidth=0.4, label=str(t))
        ax.axhline(0, color="black", lw=0.9)
        ax.set_ylabel(ylab, fontsize=11, fontweight="bold")
        ax.grid(axis="y", color="#d9d9d9", lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(NAMES, fontsize=10)
    axes[0].set_title(f"Predicted class change relative to {base_year}", fontsize=13, fontweight="bold")
    axes[0].legend(title="Year", ncol=len(targets), frameon=True, edgecolor="#888", fontsize=9, title_fontsize=9)
    axes[1].text(0.995, 0.02, "% not shown for classes smaller than 1 km\u00b2 in the base year", transform=axes[1].transAxes,
                 ha="right", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_transitions(path, mats, base_year):
    n = len(mats)
    fig, axes = plt.subplots(1, n, figsize=(7.2 * n, 6.4))
    axes = np.atleast_1d(axes)
    for ax, (label, m) in zip(axes, mats.items()):
        off = m.copy()
        np.fill_diagonal(off, np.nan)
        im = ax.imshow(np.ma.masked_invalid(off), cmap="OrRd", vmin=0, vmax=max(np.nanmax(off), 1e-6))
        for i in range(7):
            for j in range(7):
                v = m[i, j]
                if i == j:
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="#888888")
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc="#f0f0f0", ec="white", lw=0.5, zorder=0))
                elif v >= 0.5:
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9, fontweight="bold",
                            color="white" if v > 0.6 * np.nanmax(off) else "black")
        ax.set_xticks(range(7))
        ax.set_yticks(range(7))
        ax.set_xticklabels(SHORT, fontsize=10)
        ax.set_yticklabels(SHORT, fontsize=10)
        ax.set_xlabel("To (predicted class)", fontsize=11, fontweight="bold")
        ax.set_ylabel(f"From ({base_year} class)", fontsize=11, fontweight="bold")
        ax.set_title(f"{label}: area changing class (km\u00b2)", fontsize=12, fontweight="bold")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03).set_label("km\u00b2", fontsize=10)
        ax.tick_params(length=0)
    fig.text(0.5, 0.005, "Grey diagonal = area that keeps its class.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def write_csv(path, header, rows):
    P.write_csv(path, header, rows)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=[2020, 2021, 2022, 2023, 2024])
    ap.add_argument("--map_dir", default="outputs")
    ap.add_argument("--targets", type=int, nargs="+", default=[2025, 2030, 2035, 2040, 2045, 2050])
    ap.add_argument("--map_year", type=int, default=2035)
    ap.add_argument("--river", help="Vaigai river lines (GeoJSON, or shp/gpkg with geopandas)")
    ap.add_argument("--roads", help="optional road network, drawn on the map only")
    ap.add_argument("--stack", help="optional 28-band raster; elevation and slope become extra input layers")
    ap.add_argument("--elev_band", type=int, default=27)
    ap.add_argument("--slope_band", type=int, default=28)
    ap.add_argument("--factor", type=int, default=0, help="coarsen the maps by this factor (0 = auto, keeps the longest side near 2500 cells)")
    ap.add_argument("--trend_classes", default="0,1,2,3,4,5,6", help="classes whose trend is extrapolated; the rest stay flat")
    ap.add_argument("--max_rate", type=float, default=0.015, help="largest yearly change of a non-built class, as a fraction of its area")
    ap.add_argument("--rev_tau", type=float, default=3.0, help="years over which the last observed deviation from the recent mean fades out")
    ap.add_argument("--base", choices=["last", "mode"], default="last", help="starting map: the last observed year, or the per-pixel mode of the last 3")
    ap.add_argument("--smooth", type=int, default=3, help="majority-filter size applied to every yearly map (1 = off)")
    ap.add_argument("--absorb", default="3:0.6,6:0.3,1:0.1")
    ap.add_argument("--tau", type=float, default=0.0)
    ap.add_argument("--ensemble", type=int, default=300)
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--n_per_pair", type=int, default=6000, help="changed cells per year pair (plus as many unchanged)")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--cross_depth", type=int, default=2)
    ap.add_argument("--patch_sizes", type=int, nargs="+", default=[4, 8, 16], help="scales of the transition model (ablation: e.g. --patch_sizes 8)")
    ap.add_argument("--drop_layers", default="", help="static layers to leave out (ablation): any of river,elevation,slope, comma separated")
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--pstride", type=int, default=2, help="evaluate the model every N cells when predicting (1 = every cell, slower)")
    ap.add_argument("--use_ckpt", help="load this transition model instead of training")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default=os.path.join("outputs", "projection_msca"))
    ap.add_argument("--png_all", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    years, targets = sorted(a.years), sorted(a.targets)
    t_last = years[-1]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    print(f"device: {device}")

    # ---- 1. maps
    print("== reading maps ==")
    raw, profile, samp = [], None, None
    for y in years:
        p = P.find_map(y, a.map_dir)
        if p is None:
            sys.exit(f"No MSCA map for {y} in {a.map_dir} (looked for map_{y}_s8.tif / map28_{y}_s8.tif)")
        with rasterio.open(p) as s:
            if profile is None:
                f = a.factor if a.factor > 0 else max(1, -(-max(s.height, s.width) // 2500))
                profile, samp, crs = s.profile.copy(), P.pixel_km(s), s.crs
                samp = (samp[0] * f, samp[1] * f)
                H0, W0 = s.height // f, s.width // f
                profile.update(height=H0, width=W0, transform=s.transform * s.transform.scale(f, f))
                if f > 1:
                    print(f"  coarsening the grid by {f}x (majority) -> {H0} x {W0} cells")
            raw.append(s.read(1, out_shape=(H0, W0), resampling=Resampling.mode))
        print(f"  {y}: {p}")
    if len({m.shape for m in raw}) != 1:
        sys.exit("The maps have different sizes; they must come from the same raster grid.")
    maps = np.stack([smooth_map(m, a.smooth) for m in raw])
    del raw
    T, H, W = maps.shape
    basin = maps[-1] != NODATA
    n_basin = int(basin.sum())
    pix_km2 = samp[0] * samp[1]
    total = n_basin * pix_km2
    print(f"  grid {H} x {W}, pixel {samp[0] * 1000:.0f} x {samp[1] * 1000:.0f} m, basin {total:.0f} km2, "
          f"{a.smooth}x{a.smooth} majority filter" if a.smooth > 1 else f"  grid {H} x {W}")
    if 2024 in years:
        print("  reminder: check that the 2024 map comes from the same per-year pipeline as 2020-2023")
    hist = np.array([[np.count_nonzero(m[basin] == k) * pix_km2 for m in maps] for k in range(7)])
    print("\nClass areas (km2, after the filter):")
    for k in range(7):
        print(f"  {NAMES[k]:<20}" + "".join(f"{v:9.1f}" for v in hist[k]))

    # ---- 2. demand: constrained trend + noise band (same rules as project_lulc.py)
    absorb_w = np.zeros(7)
    for part in a.absorb.split(","):
        k, w = part.split(":")
        absorb_w[int(k)] = float(w)
    obs_last, hist_max = hist[:, -1], hist.max(1)
    trends = [P.fit_trend(years, hist[k], t_last) for k in range(7)]
    keep = {int(k) for k in a.trend_classes.split(",") if k != ""}
    for k in range(7):
        tr = trends[k]
        if k not in keep:                    # flat: hold the recent level
            lvl = float(hist[k][-3:].mean())
            tr.update(slope=0.0, anchor=lvl, se=0.0, dev=float(hist[k][-1] - lvl), rev=a.rev_tau)
        elif k != BUILT:                     # noisy classes: shrink the slope by its signal-to-noise, then cap the rate
            snr2 = tr["slope"] ** 2 / (tr["slope"] ** 2 + tr["se"] ** 2 + 1e-12)
            cap = a.max_rate * max(float(hist[k][-3:].mean()), 1.0)
            lvl = float(hist[k][-3:].mean())
            tr.update(slope=float(np.clip(tr["slope"] * snr2, -cap, cap)), anchor=lvl,
                      se=min(tr["se"], cap / 3.0),                 # keep the Monte-Carlo slope uncertainty inside the cap
                      dev=float(hist[k][-1] - lvl), rev=a.rev_tau)
        print(f"  {NAMES[k]:<20} trend {tr['slope']:+8.1f} km2/yr, level {tr['anchor']:8.1f} km2")
    print("  (non-built classes: slope shrunk by signal-to-noise and capped at "
          f"{100 * a.max_rate:.1f} % of the class area per year; Built Area uses the full trend)")
    base = P.project_areas(trends, targets, t_last, total, obs_last, hist_max, absorb_w, tau=a.tau)
    draws = np.stack([P.project_areas(trends, targets, t_last, total, obs_last, hist_max, absorb_w, rng, True, a.tau)
                      for _ in range(a.ensemble)])
    p10, p90 = np.percentile(draws, 10, 0), np.percentile(draws, 90, 0)

    # ---- 3. static layers
    layers, lnames, river_lines, road_lines, river_km = [], [], None, None, None
    drop = {x.strip() for x in a.drop_layers.split(",") if x.strip()}
    if drop - {"river", "elevation", "slope"}:
        sys.exit("--drop_layers accepts river, elevation, slope")
    if a.river:
        geoms = P.load_geoms(a.river, crs)
        river_lines = P.geom_lines(geoms)
        rm = features.rasterize([(g, 1) for g in geoms], out_shape=(H, W), transform=profile["transform"],
                                all_touched=True, fill=0, dtype="uint8").astype(bool)
        if not rm.any():
            sys.exit("The river layer does not fall on the map (check its CRS).")
        river_km = ndi.distance_transform_edt(~rm, sampling=samp).astype(np.float32)
        if "river" not in drop:
            layers.append(np.clip(river_km, 0, 20) / 20.0)
            lnames.append("distance to river")
    if a.roads:
        road_lines = P.geom_lines(P.load_geoms(a.roads, crs))
    if a.stack:
        with rasterio.open(a.stack) as s:
            for band, nm in ((a.elev_band, "elevation"), (a.slope_band, "slope")):
                if nm in drop:
                    continue
                layers.append(norm01(s.read(band, out_shape=(H, W), resampling=Resampling.average).astype(np.float32), basin))
                lnames.append(nm)
    statics = np.stack(layers).astype(np.float16) if layers else None
    print(f"\ninput layers: 7 classes + outside" + "".join(f" + {n}" for n in lnames) + " + time gap")

    # ---- 4. train (or load) the MSCA transition model
    cfg = dict(n_bands=8 + len(layers) + 1, n_classes=7, img_size=PATCH, patch_sizes=tuple(a.patch_sizes), dim=a.dim,
               depth=a.depth, cross_depth=(a.cross_depth if len(a.patch_sizes) > 1 else 0), heads=a.heads, mlp_ratio=4.0, dropout=0.1)
    model = build_msca(**cfg).to(device)
    print(f"MSCA transition model: scales {'/'.join(map(str, a.patch_sizes))}, cross-attention blocks {cfg['cross_depth']}, dim {a.dim}, {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")
    metrics = {}
    if a.use_ckpt:
        ck = torch.load(a.use_ckpt, map_location=device)
        if ck["cfg"]["n_bands"] != cfg["n_bands"]:
            sys.exit(f"The checkpoint expects {ck['cfg']['n_bands']} input channels, this run has {cfg['n_bands']} "
                     "(same --river / --stack options as for training?)")
        model.load_state_dict(ck["model_state"])
        print(f"loaded {a.use_ckpt}")
    else:
        smp = sample_pairs(maps, a.n_per_pair, rng)
        cube = Cube(maps, statics, device)
        maps_t = cube.maps[:, PATCH // 2:PATCH // 2 + H, PATCH // 2:PATCH // 2 + W].long()
        maps_t = torch.where(maps_t == 7, torch.full_like(maps_t, 255), maps_t)
        dist_built = np.stack([ndi.distance_transform_edt(m != BUILT, sampling=samp) for m in maps]).astype(np.float32)
        metrics = fit(model, cube, maps_t, dist_built, years, smp["train"], smp["val"], a, device, use_amp)
        torch.save({"cfg": cfg, "model_state": model.state_dict(), "years": years, "layers": lnames},
                   os.path.join(a.out_dir, "msca_transition.pt"))
        with open(os.path.join(a.out_dir, "training_metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        print("\nbest validation: " + ", ".join(f"{k} {v:.3f}" for k, v in metrics.items() if isinstance(v, float)))
        del cube, maps_t, dist_built

    # ---- 5. roll forward: trend sets how many cells change, MSCA says which
    base_map = maps[-1].copy() if a.base == "last" else P.mode_map(list(maps[-min(3, T):]))
    base_counts = np.bincount(base_map[basin], minlength=7).astype(np.int64)
    cur, prev_t, proj_maps, map_rows = base_map, t_last, {}, []
    prof = profile.copy()
    prof.update(dtype="uint8", count=1, nodata=NODATA, compress="lzw")
    max_gap = max(y2 - y1 for i, y1 in enumerate(years) for y2 in years[i + 1:]) if T > 1 else 1
    for i, t in enumerate(targets):
        gap = min(t - prev_t, max_gap)
        print(f"\npredicting {t} (model time gap {gap} yr) ...")
        t0 = time.time()
        probs = predict_probs(model, statics, cur, basin, gap, a.pstride, device, use_amp)
        tc = P.target_counts_from_areas(base_counts, base[:, i], obs_last, pix_km2, n_basin)
        cur = allocate_scored(cur, basin, tc, probs, rng, a.noise)
        cur[~basin] = NODATA
        proj_maps[t] = cur.copy()
        prev_t = t
        with rasterio.open(os.path.join(a.out_dir, f"lulc_msca_{t}.tif"), "w", **prof) as dst:
            dst.write(cur, 1)
        got = np.bincount(cur[basin], minlength=7) * pix_km2
        map_rows += [[t, NAMES[k], f"{got[k]:.1f}", f"{base[k, i]:.1f}"] for k in range(7)]
        print(f"  done in {time.time() - t0:.0f}s")
        del probs

    # ---- 6. tables and graphs
    rows = [[t, NAMES[k], f"{base[k, i]:.1f}", f"{p10[k, i]:.1f}", f"{p90[k, i]:.1f}"]
            for k in range(7) for i, t in enumerate(targets)]
    write_csv(os.path.join(a.out_dir, "areas_projection_msca.csv"), ["year", "class", "baseline_km2", "p10_km2", "p90_km2"], rows)
    write_csv(os.path.join(a.out_dir, "map_areas_msca.csv"), ["year", "class", "map_km2", "baseline_curve_km2"], map_rows)
    final = np.stack([np.bincount(proj_maps[t][basin], minlength=7) * pix_km2 for t in targets], 1)
    base_area = np.bincount(base_map[basin], minlength=7) * pix_km2
    write_csv(os.path.join(a.out_dir, "class_change_km2.csv"), ["class", f"{t_last}_km2"] + [f"d{t}_km2" for t in targets],
              [[NAMES[k], f"{base_area[k]:.1f}"] + [f"{final[k, i] - base_area[k]:+.1f}" for i in range(len(targets))] for k in range(7)])
    P.fig_area_projection(os.path.join(a.out_dir, "area_projection_msca.png"), years, hist, targets, base, p10, p90, t_last)
    fig_class_change_bars(os.path.join(a.out_dir, "class_change_bars.png"), t_last, targets, base_area, final)
    show = [t for t in (2035, targets[-1]) if t in proj_maps]
    show = list(dict.fromkeys(show))
    mats = {}
    for t in show:
        m = transition_matrix(base_map, proj_maps[t], basin, pix_km2)
        mats[f"{t_last} \u2192 {t}"] = m
        write_csv(os.path.join(a.out_dir, f"transitions_{t}.csv"), ["from \\ to"] + NAMES,
                  [[NAMES[i]] + [f"{m[i, j]:.2f}" for j in range(7)] for i in range(7)])
    fig_transitions(os.path.join(a.out_dir, "class_transitions_2035_2050.png"), mats, t_last)
    note = (f"Data Source: LULC predicted with the multi-scale cross-attention (MSCA) transition model trained on MSCA maps "
            f"{years[0]}-{years[-1]}\n") + ("Rivers & Roads via OpenStreetMap  |  " if (river_lines or road_lines) else "") + \
           "Coordinate System: WGS 84 (EPSG:4326)"
    for t in (targets if a.png_all else [t for t in targets if t == a.map_year]):
        P.fig_map(os.path.join(a.out_dir, f"lulc_msca_{t}_map.png"), proj_maps[t], profile, t, river_lines, road_lines, note)

    print(f"\nPredicted change relative to the {t_last} map (km2):")
    print("  " + " " * 20 + f"{t_last:>9}" + "".join(f"{t:>9}" for t in targets))
    for k in range(7):
        print(f"  {NAMES[k]:<20}{base_area[k]:9.0f}" + "".join(f"{final[k, i] - base_area[k]:+9.0f}" for i in range(len(targets))))
    print(f"\nDone. Files are in {a.out_dir}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
