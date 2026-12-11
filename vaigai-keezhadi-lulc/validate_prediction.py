"""Validate a predicted LULC map against the map actually classified for that year (e.g. predicted 2025 vs MSCA 2025).

Inputs
  --pred   predicted map            outputs\\projection_msca\\lulc_msca_2025.tif   (from PREDICTIONMSCAA.py)
  --obs    observed MSCA map        outputs\\map_2025_s8.tif                        (per-year MSCA run on the 2025 stack)
  --prev   last training-year map   outputs\\map28_2024_s8.tif                       (the map the prediction started from)
  --dw     (optional) Dynamic World 2025 labels, 7-class ids, as an independent reference   data\\dw_2025.tif
  --stack  (optional) 28-band 2025 raster, used only for the true-colour image in the local-area figure
  --bbox   (optional, repeatable) lon_min lat_min lon_max lat_max of a small window; without it the window with the most
           observed change is chosen automatically and its bbox is printed

Outputs (outputs\\validation_2025 by default)
  validation_summary.csv, per_class_accuracy.csv, area_comparison.csv, confusion_matrix.csv, change_analysis.csv
  fig_validation_maps.png      observed | predicted | agreement map
  fig_validation_classes.png   per-class producer's / user's accuracy and area, predicted vs observed
  fig_validation_confusion.png row-normalised confusion matrix
  fig_window_1.png ...         satellite | previous year | observed | predicted for a small window

Usage (from D:\\laptop_bundle):
  python validate_prediction.py --stack data\\rasters28\\vaigai_2025.tif --dw data\\dw_2025.tif
"""
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from scipy import ndimage as ndi

import project_lulc as P            # fonts, class names and colours

NAMES, COLS, BUILT, NODATA = P.NAMES, P.COLS, P.BUILT, P.NODATA
K = 7
CHG_COLS = ["#EDEDED", "#2E9E4F", "#F2A33A", "#8E44AD", "#D7263D"]
CHG_NAMES = ["Unchanged, predicted unchanged", "Change predicted correctly (hit)", "Change missed (predicted unchanged)",
             "Change predicted, wrong class", "False alarm (change predicted, none observed)"]


def smooth_map(m, size):
    """The same 3x3 majority filter used for every yearly map in the forecast."""
    if size <= 1:
        return m
    best = np.full(m.shape, -1.0, np.float32)
    arg = np.zeros(m.shape, np.uint8)
    for k in range(K):
        f = ndi.uniform_filter((m == k).astype(np.float32), size=size, mode="nearest") + 0.01 * (m == k)
        upd = f > best
        best[upd] = f[upd]
        arg[upd] = k
    arg[m == NODATA] = NODATA
    return arg


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def read_on_grid(path, shape, smooth):
    with rasterio.open(path) as s:
        m = s.read(1, out_shape=shape, resampling=Resampling.mode)
    return smooth_map(m, smooth)


def confusion(ref, mp, valid):
    ok = valid & (ref < K) & (mp < K)
    return np.bincount(ref[ok].astype(int) * K + mp[ok].astype(int), minlength=K * K).reshape(K, K)


def kappa(cm):
    n = cm.sum()
    po = np.trace(cm) / max(n, 1)
    pe = (cm.sum(0) * cm.sum(1)).sum() / max(n * n, 1)
    return (po - pe) / max(1 - pe, 1e-12)


def tolerant_accuracy(ref, mp, valid, size=3):
    """Share of cells where the mapped class occurs somewhere in the size x size neighbourhood of the reference."""
    hit = np.zeros(ref.shape, bool)
    for k in range(K):
        near = ndi.maximum_filter((ref == k).astype(np.uint8), size=size).astype(bool)
        hit |= (mp == k) & near
    return hit[valid].mean()


def pct(a, b):
    return 100.0 * a / b if b else float("nan")


def px_extent(tr, shape):
    H, W = shape
    return (tr.c, tr.c + tr.a * W, tr.f + tr.e * H, tr.f)         # lon0, lon1, lat0, lat1


def draw(ax, arr, cmap, vmax, ext, asp):
    ax.imshow(np.ma.masked_where(arr == NODATA, arr), cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest",
              extent=ext, aspect=asp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=os.path.join("outputs", "projection_msca", "lulc_msca_2025.tif"))
    ap.add_argument("--obs", default=os.path.join("outputs", "map_2025_s8.tif"))
    ap.add_argument("--prev", default=os.path.join("outputs", "map28_2024_s8.tif"))
    ap.add_argument("--dw", help="Dynamic World labels for the same year (7-class ids), independent reference")
    ap.add_argument("--stack", help="28-band raster of the validation year, for the true-colour window image")
    ap.add_argument("--confirm", help="observed map of the NEXT year (e.g. 2024 when validating 2023). Observed changes that this map does not "
                    "confirm are treated as classification flicker and left out of every statistic")
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--prev_year", type=int, default=2024)
    ap.add_argument("--smooth", type=int, default=3, help="majority filter applied to the observed and previous maps (same as the forecast)")
    ap.add_argument("--bbox", type=float, nargs=4, action="append", metavar=("LON0", "LAT0", "LON1", "LAT1"))
    ap.add_argument("--win_km", type=float, default=10.0, help="size of the automatically chosen window")
    ap.add_argument("--out_dir", default=os.path.join("outputs", "validation_2025"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    Y, Y0 = a.year, a.prev_year

    with rasterio.open(a.pred) as s:
        pred, tr, crs = s.read(1), s.transform, s.crs
        samp = P.pixel_km(s)
    H, W = pred.shape
    pix_km2 = samp[0] * samp[1]
    obs = read_on_grid(a.obs, (H, W), a.smooth)
    prev = read_on_grid(a.prev, (H, W), a.smooth)
    dw = read_on_grid(a.dw, (H, W), 1) if a.dw else None
    valid = (pred != NODATA) & (obs != NODATA) & (prev != NODATA)
    flicker = None
    if a.confirm:
        conf = read_on_grid(a.confirm, (H, W), a.smooth)
        flicker = valid & (obs != prev) & (conf != obs)
        print(f"--confirm {a.confirm}: {flicker.sum() * (samp[0] * samp[1]):.0f} km2 of observed change is not confirmed by the later map "
              f"(treated as classification flicker and excluded)")
        valid &= ~flicker
    n = int(valid.sum())
    print(f"grid {H} x {W}, pixel {samp[0] * 1000:.0f} m, {n:,} cells compared ({n * pix_km2:.0f} km2)")

    # ---------------------------------------------------------------- overall agreement
    cm = confusion(obs, pred, valid)                              # rows: observed, columns: predicted
    cm_p = confusion(obs, prev, valid)                            # persistence baseline
    acc, acc_p = np.trace(cm) / cm.sum(), np.trace(cm_p) / cm_p.sum()
    kap, kap_p = kappa(cm), kappa(cm_p)
    tol, tol_p = tolerant_accuracy(obs, pred, valid), tolerant_accuracy(obs, prev, valid)
    print(f"\nPredicted {Y} vs observed {Y} MSCA map")
    print(f"  overall agreement      {100 * acc:5.1f} %   kappa {kap:.3f}   (3x3 tolerant {100 * tol:5.1f} %)")
    print(f"  'no change' baseline   {100 * acc_p:5.1f} %   kappa {kap_p:.3f}   (3x3 tolerant {100 * tol_p:5.1f} %)   <- {Y0} map used as the {Y} map")

    # ---------------------------------------------------------------- per class and area
    pa = np.array([pct(cm[k, k], cm[k].sum()) for k in range(K)])     # producer's: observed cells found
    ua = np.array([pct(cm[k, k], cm[:, k].sum()) for k in range(K)])  # user's: predicted cells that are right
    f1 = np.array([2 * pa[k] * ua[k] / (pa[k] + ua[k]) if pa[k] + ua[k] > 0 else np.nan for k in range(K)])
    a_obs, a_pred, a_prev = cm.sum(1) * pix_km2, cm.sum(0) * pix_km2, cm_p.sum(0) * pix_km2
    write_csv(os.path.join(a.out_dir, "per_class_accuracy.csv"),
              ["class", "producers_accuracy_pct", "users_accuracy_pct", "f1_pct"],
              [[NAMES[k], f"{pa[k]:.1f}", f"{ua[k]:.1f}", f"{f1[k]:.1f}"] for k in range(K)])
    write_csv(os.path.join(a.out_dir, "area_comparison.csv"),
              ["class", f"observed_{Y}_km2", f"predicted_{Y}_km2", "difference_km2", "difference_pct", f"{Y0}_km2"],
              [[NAMES[k], f"{a_obs[k]:.1f}", f"{a_pred[k]:.1f}", f"{a_pred[k] - a_obs[k]:+.1f}",
                f"{pct(a_pred[k] - a_obs[k], a_obs[k]):+.1f}", f"{a_prev[k]:.1f}"] for k in range(K)])
    write_csv(os.path.join(a.out_dir, "confusion_matrix.csv"), ["observed \\ predicted (km2)"] + NAMES,
              [[NAMES[i]] + [f"{cm[i, j] * pix_km2:.2f}" for j in range(K)] for i in range(K)])
    print(f"\n  {'class':<20}{'obs km2':>9}{'pred km2':>10}{'prev km2':>10}{'|err| pred':>12}{'|err| prev':>12}{'prod.acc':>10}{'user acc':>10}")
    for k in range(K):
        print(f"  {NAMES[k]:<20}{a_obs[k]:9.0f}{a_pred[k]:10.0f}{a_prev[k]:10.0f}{abs(a_pred[k] - a_obs[k]):12.0f}{abs(a_prev[k] - a_obs[k]):12.0f}"
              f"{pa[k]:10.1f}{ua[k]:10.1f}")
    e_pred, e_prev = np.abs(a_pred - a_obs).sum() / 2, np.abs(a_prev - a_obs).sum() / 2
    print(f"  total area misallocated across classes: predicted {e_pred:.0f} km2, no-change {e_prev:.0f} km2 "
          f"({'prediction closer' if e_pred < e_prev else 'no-change closer'} to the observed class areas)")

    # ---------------------------------------------------------------- change analysis (the real test of a prediction)
    obs_chg, pred_chg = valid & (obs != prev), valid & (pred != prev)
    hit = obs_chg & (pred == obs)
    miss = obs_chg & (pred == prev)
    wrong = obs_chg & (pred != prev) & (pred != obs)
    false_alarm = pred_chg & ~obs_chg
    null_ok = valid & ~obs_chg & ~pred_chg
    nh, nm, nw, nf = (int(x.sum()) for x in (hit, miss, wrong, false_alarm))
    fom = pct(nh, nh + nm + nw + nf)
    chg_pa, chg_ua = pct(nh, int(obs_chg.sum())), pct(nh, int(pred_chg.sum()))
    new_b_obs = valid & (obs == BUILT) & (prev != BUILT)
    new_b_pred = valid & (pred == BUILT) & (prev != BUILT)
    b_hit = int((new_b_obs & new_b_pred).sum())
    b_tol = int((new_b_obs & ndi.maximum_filter(new_b_pred.astype(np.uint8), size=3).astype(bool)).sum())
    b_lost = int((valid & (prev == BUILT) & (obs != BUILT)).sum())
    rows = [["built area lost in the observed maps (km2)", f"{b_lost * pix_km2:.1f}"],
            ["observed change (km2)", f"{obs_chg.sum() * pix_km2:.1f}"], ["predicted change (km2)", f"{pred_chg.sum() * pix_km2:.1f}"],
            ["hits: change predicted with the right class (km2)", f"{nh * pix_km2:.1f}"],
            ["misses: observed change not predicted (km2)", f"{nm * pix_km2:.1f}"],
            ["wrong class: change predicted, wrong class (km2)", f"{nw * pix_km2:.1f}"],
            ["false alarms: change predicted, none observed (km2)", f"{nf * pix_km2:.1f}"],
            ["figure of merit (%)", f"{fom:.1f}"], ["producer's accuracy of change (%)", f"{chg_pa:.1f}"],
            ["user's accuracy of change (%)", f"{chg_ua:.1f}"],
            ["new built area observed (km2)", f"{new_b_obs.sum() * pix_km2:.1f}"],
            ["new built area predicted (km2)", f"{new_b_pred.sum() * pix_km2:.1f}"],
            ["new built area hit exactly (%)", f"{pct(b_hit, int(new_b_obs.sum())):.1f}"],
            ["new built area hit within 1 cell (%)", f"{pct(b_tol, int(new_b_obs.sum())):.1f}"]]
    write_csv(os.path.join(a.out_dir, "change_analysis.csv"), ["measure", "value"], rows)
    print(f"\nChange analysis ({Y0} -> {Y})")
    for r in rows:
        print(f"  {r[0]:<55}{r[1]:>9}")

    # ---------------------------------------------------------------- independent reference (Dynamic World)
    dw_rows = []
    if dw is not None:
        vd = valid & (dw < K)
        for label, m in [(f"observed {Y} MSCA", obs), (f"predicted {Y}", pred), (f"{Y0} map (no change)", prev)]:
            c = confusion(dw, m, vd)
            dw_rows.append([label, f"{100 * np.trace(c) / c.sum():.1f}", f"{kappa(c):.3f}"])
        print(f"\nAgreement with Dynamic World {Y} (independent reference)")
        for r in dw_rows:
            print(f"  {r[0]:<28}{r[1]:>7} %   kappa {r[2]}")
    summary = [["overall agreement predicted vs observed (%)", f"{100 * acc:.1f}"], ["kappa predicted vs observed", f"{kap:.3f}"],
               ["3x3 tolerant agreement (%)", f"{100 * tol:.1f}"], ["no-change baseline agreement (%)", f"{100 * acc_p:.1f}"],
               ["no-change baseline kappa", f"{kap_p:.3f}"], ["no-change baseline 3x3 tolerant (%)", f"{100 * tol_p:.1f}"],
               ["figure of merit of change (%)", f"{fom:.1f}"],
               ["class-area error, predicted (km2)", f"{e_pred:.1f}"], ["class-area error, no-change baseline (km2)", f"{e_prev:.1f}"]] + [[f"DW agreement: {r[0]} (%)", r[1]] for r in dw_rows]
    write_csv(os.path.join(a.out_dir, "validation_summary.csv"), ["measure", "value"], summary)

    # ---------------------------------------------------------------- figures
    lon0, lon1, lat0, lat1 = px_extent(tr, (H, W))
    asp = 1 / np.cos(np.deg2rad((lat0 + lat1) / 2))
    cmap = ListedColormap(COLS[:K])
    cat = np.full((H, W), NODATA, np.uint8)
    cat[valid] = 0
    cat[hit], cat[miss], cat[wrong], cat[false_alarm] = 1, 2, 3, 4
    chg_cols, chg_names = list(CHG_COLS), list(CHG_NAMES)
    if flicker is not None:
        cat[flicker & (pred != NODATA)] = 5
        chg_cols.append("#B0BEC5")
        chg_names.append("Excluded: observed change not confirmed next year")
    cat_cmap = ListedColormap(chg_cols)
    cls_handles = [Patch(facecolor=COLS[k], edgecolor="#555", label=NAMES[k]) for k in range(K)]
    chg_handles = [Patch(facecolor=c, edgecolor="#555", label=l) for c, l in zip(chg_cols, chg_names)]

    fig, axs = plt.subplots(1, 3, figsize=(20, 6.4), sharex=True, sharey=True)
    ext = (lon0, lon1, lat0, lat1)
    draw(axs[0], np.where(valid, obs, NODATA), cmap, K - 1, ext, asp)
    draw(axs[1], np.where(valid, pred, NODATA), cmap, K - 1, ext, asp)
    draw(axs[2], cat, cat_cmap, len(chg_cols) - 1, ext, asp)
    for ax, t in zip(axs, [f"(a) {Y} MSCA classification (observed)", f"(b) {Y} predicted by MSCA from 2020\u2013{Y0}",
                           f"(c) Agreement: predicted vs observed change ({Y0} \u2192 {Y})"]):
        ax.set_title(t, fontsize=12, fontweight="bold")
        ax.set_xlabel("Longitude (\u00b0E)", fontsize=10, fontweight="bold")
        ax.tick_params(labelsize=8)
    axs[0].set_ylabel("Latitude (\u00b0N)", fontsize=10, fontweight="bold")
    axs[1].legend(handles=cls_handles, loc="lower center", fontsize=8.5, frameon=True, edgecolor="#888", bbox_to_anchor=(0.5, 0.02))
    axs[2].legend(handles=chg_handles, loc="lower center", fontsize=8.5, frameon=True, edgecolor="#888", bbox_to_anchor=(0.5, 0.02))
    fig.suptitle(f"Validation of the {Y} prediction: overall agreement {100 * acc:.1f} % (no-change baseline {100 * acc_p:.1f} %), "
                 f"figure of merit of change {fom:.1f} %", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(a.out_dir, "fig_validation_maps.png"), dpi=250, bbox_inches="tight")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
    x, w = np.arange(K), 0.38
    axs[0].bar(x - w / 2, pa, w, color="#4C78A8", edgecolor="k", lw=0.5, label="Producer's accuracy (observed cells found)")
    axs[0].bar(x + w / 2, ua, w, color="#F58518", edgecolor="k", lw=0.5, label="User's accuracy (predicted cells correct)")
    axs[0].set_ylim(0, 105)
    axs[0].set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    axs[0].set_title(f"(a) Per-class agreement, predicted vs observed {Y}", fontsize=12, fontweight="bold")
    axs[0].legend(fontsize=9, loc="lower right")
    axs[1].bar(x - w / 2, a_obs, w, color="#54A24B", edgecolor="k", lw=0.5, label=f"Observed {Y}")
    axs[1].bar(x + w / 2, a_pred, w, color="#E45756", edgecolor="k", lw=0.5, label=f"Predicted {Y}")
    axs[1].set_ylabel("Area (km\u00b2)", fontsize=11, fontweight="bold")
    axs[1].set_title(f"(b) Class area, predicted vs observed {Y}", fontsize=12, fontweight="bold")
    axs[1].legend(fontsize=9)
    for ax in axs:
        ax.set_xticks(x)
        ax.set_xticklabels([nm.replace(" ", "\n") for nm in NAMES], fontsize=9)
        ax.grid(axis="y", color="#ddd", lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "fig_validation_classes.png"), dpi=250)
    plt.close(fig)

    rn = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    im = ax.imshow(rn, cmap="Blues", vmin=0, vmax=100)
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f"{rn[i, j]:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if rn[i, j] > 55 else "black", fontweight="bold" if i == j else None)
    ax.set_xticks(range(K))
    ax.set_yticks(range(K))
    ax.set_xticklabels([nm.replace(" ", "\n") for nm in NAMES], fontsize=8.5)
    ax.set_yticklabels(NAMES, fontsize=9)
    ax.set_xlabel(f"Predicted {Y}", fontsize=11, fontweight="bold")
    ax.set_ylabel(f"Observed {Y} (MSCA)", fontsize=11, fontweight="bold")
    ax.set_title("Confusion matrix (% of each observed class)", fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="%")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "fig_validation_confusion.png"), dpi=250)
    plt.close(fig)

    # ---------------------------------------------------------------- small windows with a satellite image
    windows = [tuple(b) for b in a.bbox] if a.bbox else []
    if not windows:
        blk = max(int(round(a.win_km / (samp[0] * 1.0))), 20)
        dens = ndi.uniform_filter((obs_chg & (obs == BUILT)).astype(np.float32) + 0.3 * obs_chg, size=blk, mode="constant")
        full = ndi.uniform_filter(valid.astype(np.float32), size=blk, mode="constant")
        dens[full < 0.85] = 0
        r, c = np.unravel_index(int(dens.argmax()), dens.shape)
        r0, c0 = max(r - blk // 2, 0), max(c - blk // 2, 0)
        x0, y1 = tr * (c0, r0)
        x1, y0 = tr * (min(c0 + blk, W), min(r0 + blk, H))
        windows = [(x0, y0, x1, y1)]
        print(f"\nautomatic window with the most observed change: --bbox {x0:.4f} {y0:.4f} {x1:.4f} {y1:.4f}")
    for wi, (bx0, by0, bx1, by1) in enumerate(windows, 1):
        r_a, c_a = rasterio.transform.rowcol(tr, bx0, by1)
        r_b, c_b = rasterio.transform.rowcol(tr, bx1, by0)
        r_a, r_b, c_a, c_b = max(r_a, 0), min(r_b, H), max(c_a, 0), min(c_b, W)
        if r_b - r_a < 5 or c_b - c_a < 5:
            print(f"  window {wi} falls outside the map, skipped")
            continue
        sl = (slice(r_a, r_b), slice(c_a, c_b))
        wv = valid[sl]
        wacc = pct(int(((pred[sl] == obs[sl]) & wv).sum()), int(wv.sum()))
        wacc_p = pct(int(((prev[sl] == obs[sl]) & wv).sum()), int(wv.sum()))
        wch = int(obs_chg[sl].sum())
        wh = int(hit[sl].sum())
        print(f"  window {wi}: agreement {wacc:.1f} % (no-change baseline {wacc_p:.1f} %), observed change {wch * pix_km2:.1f} km2, "
              f"hit {pct(wh, wch):.1f} %")
        ext_w = px_extent(tr * tr.translation(c_a, r_a), (r_b - r_a, c_b - c_a))
        asp_w = 1 / np.cos(np.deg2rad((ext_w[2] + ext_w[3]) / 2))
        panels = []
        rgb = None
        if a.stack and os.path.exists(a.stack):
            with rasterio.open(a.stack) as s:
                win = from_bounds(ext_w[0], ext_w[2], ext_w[1], ext_w[3], transform=s.transform)
                hh = int(min(1100, max(win.height, 50)))
                ww = int(min(1100, max(win.width, 50)))
                img = s.read([3, 2, 1], window=win, out_shape=(3, hh, ww), resampling=Resampling.average,
                             boundless=True, fill_value=0).astype(np.float32)
            rgb = np.moveaxis(img, 0, -1)
            pos = rgb[rgb.sum(-1) > 0]
            if pos.size:
                lo, hi = np.percentile(pos, [2, 98])
                rgb = np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.85
        npan = 4 if rgb is not None else 3
        fig, axs = plt.subplots(1, npan, figsize=(5.0 * npan, 5.6))
        axs = np.atleast_1d(axs)
        i = 0
        if rgb is not None:
            axs[0].imshow(rgb, extent=ext_w, aspect=asp_w)
            axs[0].set_title(f"(a) Sentinel-2 true colour {Y}", fontsize=11, fontweight="bold")
            i = 1
        for ax, m, t in zip(axs[i:], [prev, obs, pred],
                            [f"({'bcd'[0] if i else 'a'}) {Y0} MSCA classification", f"({'bcd'[1] if i else 'b'}) {Y} MSCA classification (observed)",
                             f"({'bcd'[2] if i else 'c'}) {Y} predicted"]):
            draw(ax, np.where(valid[sl], m[sl], NODATA), cmap, K - 1, ext_w, asp_w)
            ax.set_title(t, fontsize=11, fontweight="bold")
        for ax in axs:
            ax.tick_params(labelsize=8)
            ax.set_xlabel("Longitude (\u00b0E)", fontsize=9, fontweight="bold")
        axs[0].set_ylabel("Latitude (\u00b0N)", fontsize=9, fontweight="bold")
        fig.legend(handles=cls_handles, loc="lower center", ncol=7, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.0))
        fig.suptitle(f"Local-area validation: agreement {wacc:.1f} % (no-change baseline {wacc_p:.1f} %), "
                     f"{pct(wh, wch):.0f} % of observed change predicted correctly", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=(0, 0.11, 1, 0.93))
        fig.savefig(os.path.join(a.out_dir, f"fig_window_{wi}.png"), dpi=250)
        plt.close(fig)
    print(f"\nDone. Files are in {a.out_dir}")


if __name__ == "__main__":
    main()
