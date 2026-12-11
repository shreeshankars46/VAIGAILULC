"""Project the Vaigai Basin LULC to 2025-2050 from the MSCA maps and measure urban encroachment on the river.

What it does
  1. Reads the MSCA class maps of the historical years (outputs/map_Y_s8.tif, falls back to map28_Y_s8.tif).
  2. Class areas per year -> a robust (Theil-Sen) trend per class, extrapolated to the target years and then
     CONSTRAINED: Built Area never shrinks, all areas >= 0 and the total always equals the basin area (the
     imbalance is taken from Crops / Rangeland / Trees). This is the deterministic BASELINE (an "ideal" trend case).
  3. NOISE: 300 Monte-Carlo draws (trend-slope uncertainty + year-to-year scatter, each re-constrained) give a
     10-90 % range around the baseline.
  4. Maps: starts from a consensus (per-pixel mode) of the last 3 observed years and moves the projected net change
     in each class onto pixels, step by step (2025, 2030, ...). Built Area grows where a logistic suitability model
     (fitted on the 2020-2024 built-area change: distance to built, built density, distance to river, slope,
     elevation) says it is most likely, with a little random noise. Built Area is never converted back.
  5. Encroachment: built-area volume by distance from the Vaigai river for the observed baseline and every projected year.

Outputs (default folder outputs/projection)
  lulc_YEAR.tif                      projected class maps (0-6, 255 outside the basin)
  lulc_2035_map.png                  map in the style of your QGIS layout (add --png_all for every year)
  area_projection.png                historical + forecast areas per class, 10-90 % band
  encroachment_2035.png              built-area volume vs distance from the river
  areas_historical.csv, areas_projection.csv, map_areas.csv, encroachment_bins.csv, encroachment_summary.csv

Usage (from D:\\laptop_bundle):
  python project_lulc.py --river data\\vaigai_river.geojson
  python project_lulc.py --river data\\vaigai_river.geojson --roads data\\roads.geojson --stack data\\rasters28\\vaigai_2024.tif
  python project_lulc.py --years 2020 2021 2022 2023 --river data\\vaigai_river.geojson     (leave out a year you distrust)
"""
import argparse
import csv
import json
import os
import sys
import warnings

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio import features
from scipy import ndimage as ndi
from scipy.stats import theilslopes
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

NAMES = ["Water Bodies", "Trees", "Flooded Vegetation", "Crops", "Built Area", "Bare Ground", "Rangeland"]
COLS = ["#1A5BAB", "#358221", "#87D19E", "#FFDB5C", "#ED022A", "#EDE9E4", "#C6AD8D"]
LINE_COLS = ["#1A5BAB", "#358221", "#6CC38A", "#F2C230", "#ED022A", "#B9B2A8", "#B89A74"]
BUILT, NODATA = 4, 255
_WARNED = []

# which classes may give up pixels to a growing class (value = preference weight)
ALLOW = {
    4: {3: 1.0, 6: 0.6, 5: 0.3, 1: 0.15},          # Built   <- Crops, Rangeland, Bare, Trees
    3: {6: 1.0, 5: 0.6, 2: 0.5, 1: 0.3},           # Crops   <- Rangeland, Bare, Flooded, Trees
    1: {6: 1.0, 3: 0.4, 5: 0.3},                   # Trees   <- Rangeland, Crops, Bare
    6: {3: 1.0, 5: 0.8, 1: 0.5, 2: 0.5, 0: 0.3},   # Range   <- Crops, Bare, Trees, Flooded, Water
    5: {6: 0.8, 0: 0.5, 3: 0.5, 2: 0.3},           # Bare    <- Rangeland, Water, Crops, Flooded
    0: {2: 1.0, 5: 0.5, 3: 0.3},                   # Water   <- Flooded, Bare, Crops
    2: {3: 0.6, 0: 0.5, 6: 0.3},                   # Flooded <- Crops, Water, Rangeland
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Tinos", "DejaVu Serif"],
    "mathtext.fontset": "stix", "axes.edgecolor": "black", "axes.linewidth": 0.8,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


# ----------------------------------------------------------------------------- reading
def first_existing(cands):
    for c in cands:
        if os.path.exists(c):
            return c
    return None


def find_map(y, map_dir):
    return first_existing([os.path.join(map_dir, f"map_{y}_s8.tif"), os.path.join(map_dir, f"map28_{y}_s8.tif"),
                           os.path.join(map_dir, f"map_{y}.tif"), os.path.join(map_dir, f"map28_{y}.tif")])


def pixel_km(src):
    """(dx_km, dy_km) of one pixel."""
    a, e = abs(src.transform.a), abs(src.transform.e)
    if src.crs is not None and src.crs.is_geographic:
        lat = (src.bounds.top + src.bounds.bottom) / 2
        return a * 111.32 * np.cos(np.radians(lat)), e * 110.57
    return a / 1000.0, e / 1000.0


def load_geoms(path, dst_crs):
    """Line/polygon geometries as GeoJSON-like dicts in the map CRS. geopandas if present, else plain GeoJSON."""
    try:
        import geopandas as gpd
        gdf = gpd.read_file(path)
        if gdf.crs is not None and dst_crs is not None:
            gdf = gdf.to_crs(dst_crs)
        return [g.__geo_interface__ for g in gdf.geometry if g is not None and not g.is_empty]
    except ImportError:
        if os.path.splitext(path)[1].lower() not in (".geojson", ".json"):
            sys.exit(f"{path}: reading shapefile/gpkg needs geopandas (pip install geopandas), or export the layer "
                     "from QGIS as GeoJSON in EPSG:4326.")
    with open(path, encoding="utf-8") as f:
        gj = json.load(f)
    out = []

    def walk(o):
        t = o.get("type")
        if t == "FeatureCollection":
            for ft in o["features"]:
                walk(ft)
        elif t == "Feature":
            if o.get("geometry"):
                walk(o["geometry"])
        elif t == "GeometryCollection":
            for g in o["geometries"]:
                walk(g)
        elif t:
            out.append(o)
    walk(gj)
    return out


def geom_lines(geoms):
    """Coordinate arrays (lon, lat) for drawing."""
    lines = []
    for g in geoms:
        t, c = g["type"], g["coordinates"]
        if t == "LineString":
            lines.append(np.array(c)[:, :2])
        elif t == "MultiLineString":
            lines += [np.array(p)[:, :2] for p in c]
        elif t == "Polygon":
            lines += [np.array(p)[:, :2] for p in c]
        elif t == "MultiPolygon":
            lines += [np.array(p)[:, :2] for poly in c for p in poly]
    return lines


# ----------------------------------------------------------------------------- trends
def fit_trend(years, areas, t_last, n_anchor=3):
    y, a = np.asarray(years, float), np.asarray(areas, float)
    slope = theilslopes(a, y)[0] if len(y) >= 3 else (a[-1] - a[0]) / max(y[-1] - y[0], 1)
    res = a - (np.median(a - slope * y) + slope * y)
    n = min(n_anchor, len(y))
    anchor = np.mean(a[-n:] - slope * (y[-n:] - t_last))          # smoothed value at the last observed year
    sigma = max(res.std(ddof=1) if len(a) > 2 else 0.0, 0.01 * a.mean())
    sxx = max(((y - y.mean()) ** 2).sum(), 1.0)
    return dict(slope=slope, anchor=anchor, sigma=sigma, se=sigma / np.sqrt(sxx), n_anchor=n)


def distribute(vals, D, w, iters=20):
    """Add the imbalance D to the absorber classes by weight w, never below zero."""
    vals, w = vals.copy(), np.asarray(w, float)
    for _ in range(iters):
        if abs(D) < 1e-6:
            break
        ww = w * ((D > 0) | (vals > 1e-9))
        if ww.sum() <= 0:
            break
        new = np.maximum(vals + D * ww / ww.sum(), 0)
        D -= (new - vals).sum()
        vals = new
    return vals


def constrain(raw, total, obs_last, hist_max, absorb_w):
    """raw: (7, T) class areas km2 -> constrained copy (Built non-decreasing, >=0, sums to total)."""
    r = np.maximum(raw, 0).astype(float)
    r[BUILT] = np.maximum.accumulate(np.maximum(r[BUILT], obs_last[BUILT]))
    for k in (0, 2):                                              # water / flooded cannot explode
        r[k] = np.minimum(r[k], 1.5 * hist_max[k])
    idx = np.flatnonzero(absorb_w > 0)
    for t in range(r.shape[1]):
        D = total - r[:, t].sum()
        r[idx, t] = distribute(r[idx, t], D, absorb_w[idx])
        leftover = total - r[:, t].sum()                          # only if the absorbers hit zero
        if abs(leftover) > 1e-6:
            r[:, t] *= total / r[:, t].sum()                      # last resort: scale everything to the basin area
            if not _WARNED:
                _WARNED.append(1)
                print("  warning: the trend growth exceeds the basin area; classes were scaled down proportionally "
                      "(use --tau to damp the long-range trend)")
    return r


def project_areas(trends, targets, t_last, total, obs_last, hist_max, absorb_w, rng=None, noise=False, tau=0.0):
    T = np.asarray(targets, float) - t_last
    if tau > 0:                                                    # damped trend: change saturates for long horizons
        T = tau * (1 - np.exp(-T / tau))
    raw = np.zeros((7, len(T)))
    for k in range(7):
        tr = trends[k]
        slope, anchor = tr["slope"], tr["anchor"]
        if rng is not None:
            slope = slope + rng.normal(0, tr["se"])
            anchor = anchor + rng.normal(0, tr["sigma"] / np.sqrt(tr["n_anchor"]))
        if k == BUILT:
            slope = max(slope, 0.0)
        raw[k] = anchor + slope * T
        if tr.get("dev"):                                          # last observed deviation fades out (keeps the curve continuous)
            raw[k] = raw[k] + tr["dev"] * np.exp(-np.asarray(T, float) / tr.get("rev", 3.0))
        if noise:
            raw[k] += rng.normal(0, tr["sigma"], len(T))
    return constrain(raw, total, obs_last, hist_max, absorb_w)


# ----------------------------------------------------------------------------- spatial allocation
def mode_map(maps):
    """Per-pixel majority class of several maps (ties go to the latest map)."""
    st = np.stack(maps)
    counts = np.zeros((7,) + st.shape[1:], np.float32)
    for k in range(7):
        counts[k] = (st == k).sum(0) + 0.1 * (st[-1] == k)
    out = counts.argmax(0).astype(np.uint8)
    out[st[-1] == NODATA] = NODATA
    return out


class BuiltModel:
    """Suitability for new Built Area: logistic regression on historical built-area change."""

    def __init__(self, samp, river_km, slope, elev, rng, noise):
        self.samp, self.river, self.slope, self.elev = samp, river_km, slope, elev
        self.win = max(3, int(round(2.0 / min(samp))) | 1)        # ~2 km window
        self.rng, self.noise = rng, noise
        self.model = self.scaler = None
        self.names = ["dist to built", "built density"] + (["dist to river"] if river_km is not None else []) \
            + (["slope"] if slope is not None else []) + (["elevation"] if elev is not None else [])

    def features(self, built):
        d = np.minimum(ndi.distance_transform_edt(~built, sampling=self.samp), 25).astype(np.float32)
        F = [np.log1p(5 * d), ndi.uniform_filter(built.astype(np.float32), size=self.win)]
        if self.river is not None:
            F.append(np.log1p(5 * np.minimum(self.river, 40)).astype(np.float32))
        if self.slope is not None:
            F.append(self.slope.astype(np.float32))
        if self.elev is not None:
            F.append(self.elev.astype(np.float32))
        return np.stack(F, -1)

    def fit(self, early, late, basin, eligible):
        F = self.features(early)
        pos = late & ~early & basin & eligible
        neg = ~late & ~early & basin & eligible
        npos = int(pos.sum())
        print(f"  suitability model: {npos} new built pixels between the early and late consensus maps")
        if npos < 300:
            print("  too few changed pixels: using the default distance/density weights instead of a fitted model")
            return
        pi, ni = np.flatnonzero(pos.ravel()), np.flatnonzero(neg.ravel())
        pi = self.rng.choice(pi, min(len(pi), 30000), replace=False)
        ni = self.rng.choice(ni, min(len(ni), 5 * len(pi)), replace=False)
        idx = np.concatenate([pi, ni])
        y = np.concatenate([np.ones(len(pi)), np.zeros(len(ni))])
        X = F.reshape(-1, F.shape[-1])[idx]
        perm = self.rng.permutation(len(y))
        X, y = X[perm], y[perm]
        cut = int(0.7 * len(y))
        self.scaler = StandardScaler().fit(X[:cut])
        m = LogisticRegression(max_iter=500).fit(self.scaler.transform(X[:cut]), y[:cut])
        auc = roc_auc_score(y[cut:], m.predict_proba(self.scaler.transform(X[cut:]))[:, 1])
        self.model = m
        print(f"  suitability model hold-out AUC {auc:.3f}; standardised coefficients: " +
              ", ".join(f"{n} {c:+.2f}" for n, c in zip(self.names, m.coef_[0])))

    def score(self, built, cand):
        F = self.features(built)
        out = np.zeros(built.shape, np.float32)
        X = F[cand]
        if len(X) == 0:
            return out
        if self.model is not None:
            s = self.model.predict_proba(self.scaler.transform(X))[:, 1]
        else:
            d, dens = np.expm1(X[:, 0]) / 5, X[:, 1]
            s = 0.6 * np.exp(-d / 1.5) + 0.4 * dens / max(dens.max(), 1e-6)
            if self.river is not None:
                s = s + 0.15 * np.exp(-np.expm1(X[:, 2]) / 5 / 2.0)
        s = s + self.noise * s.std() * self.rng.standard_normal(s.shape)
        out[cand] = s
        return out


def contagion_score(cur, g, cand, rng, noise, win=9):
    f = ndi.uniform_filter((cur == g).astype(np.float32), size=win)
    out = np.zeros(cur.shape, np.float32)
    s = f[cand]
    out[cand] = s + noise * (s.std() + 1e-6) * rng.standard_normal(s.shape)
    return out


def split_need(need, caps, weights):
    """Split `need` pixels over donor classes by weight, never above each donor's capacity."""
    takes = {l: 0 for l in weights}
    remaining = min(need, sum(caps.values()))
    active = set(weights)
    while remaining > 0 and active:
        tw = sum(weights[l] for l in active)
        alloc = {l: remaining * weights[l] / tw for l in active}
        hit = [l for l in active if alloc[l] >= caps[l] - takes[l]]
        if hit:
            for l in hit:
                room = caps[l] - takes[l]
                takes[l] += room
                remaining -= room
                active.discard(l)
            continue
        fl = {l: int(np.floor(alloc[l])) for l in active}
        for l in active:
            takes[l] += fl[l]
        remaining -= sum(fl.values())
        for l in sorted(active, key=lambda x: -(alloc[x] - fl[x])):
            if remaining <= 0:
                break
            takes[l] += 1
            remaining -= 1
        break
    return takes


def allocate(cur, basin, target_counts, built_model, rng, noise):
    """Move pixels so class counts equal target_counts (net change only)."""
    cur = cur.copy()
    counts = np.bincount(cur[basin], minlength=7).astype(np.int64)
    delta = target_counts - counts
    budget = np.where(delta < 0, -delta, 0).astype(np.int64)
    budget[BUILT] = 0                                              # built area is never converted back
    gain = np.where(delta > 0, delta, 0).astype(np.int64)
    if gain.sum() > budget.sum():                                  # scale gains down if built cannot give back
        gain = np.floor(gain * budget.sum() / max(gain.sum(), 1)).astype(np.int64)
    start = cur.copy()
    built0 = start == BUILT
    for g in np.argsort(-gain):
        need = int(gain[g])
        if need <= 0:
            continue
        weights = {l: budget[l] * w for l, w in ALLOW[g].items() if budget[l] > 0}
        if not weights:
            weights = {l: float(budget[l]) for l in range(7) if budget[l] > 0 and l != BUILT}
            print(f"  note: no permitted donor left for {NAMES[g]}, relaxing the transition rules")
        takes = split_need(need, {l: int(budget[l]) for l in weights}, weights)
        short = need - sum(takes.values())
        if short > 0:                                              # permitted donors ran dry: relax the rules for the rest
            spare = {l: int(budget[l]) - takes.get(l, 0) for l in range(7)
                     if l not in (BUILT, g) and int(budget[l]) - takes.get(l, 0) > 0}
            if spare:
                extra = split_need(short, spare, {l: float(v) for l, v in spare.items()})
                for l, n in extra.items():
                    takes[l] = takes.get(l, 0) + n
                print(f"  note: {NAMES[g]} needed {short} more pixels than its permitted donors could give; relaxed the transition rules")
        cand_all = np.zeros(cur.shape, bool)
        for l, n in takes.items():
            if n > 0:
                cand_all |= (cur == l) & basin
        if not cand_all.any():
            continue
        if g == BUILT:
            score = built_model.score(built0, cand_all)
        else:
            score = contagion_score(start, g, cand_all, rng, noise)
        for l, n in takes.items():
            if n <= 0:
                continue
            cand = np.flatnonzero(((cur == l) & basin).ravel())
            sc = score.ravel()[cand]
            if n >= len(cand):
                pick = cand
            else:
                pick = cand[np.argpartition(-sc, n - 1)[:n]]
            cur.ravel()[pick] = g
            budget[l] -= len(pick)
    return cur


def target_counts_from_areas(base_counts, a_t, a_ref, pix_km2, n_basin):
    """Pixel counts that reproduce the projected class areas, so the maps match the area curves."""
    c = np.round(a_t / pix_km2).astype(np.int64)
    c = np.maximum(c, 0)
    c[BUILT] = max(c[BUILT], base_counts[BUILT])
    diff = int(n_basin - c.sum())
    order = [3, 6, 1, 5, 2, 0]
    i = 0
    while diff != 0 and i < 1000:
        k = order[i % len(order)]
        step = 1 if diff > 0 else -1
        if c[k] + step >= 0:
            c[k] += step
            diff -= step
        i += 1
    if diff != 0:
        c[3] += diff
    return c


# ----------------------------------------------------------------------------- encroachment
def encroachment(built, dist_river_km, pix_km2, bins):
    d = dist_river_km[built]
    n, _ = np.histogram(d, bins=bins)
    return n * pix_km2                                              # km2 per bin


# ----------------------------------------------------------------------------- figures
def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)


def fig_area_projection(path, years, hist, targets, base, p10, p90, t_last):
    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    for k in range(7):
        c = LINE_COLS[k]
        ax.plot(years, hist[k], "-o", color=c, lw=2.2, ms=6)
        xs = [t_last] + list(targets)
        ys = [hist[k][-1]] + list(base[k])
        ax.plot(xs, ys, "--s", color=c, lw=2.0, ms=6, mfc="white", markevery=list(range(1, len(xs))))
        ax.fill_between(xs, [hist[k][-1]] + list(p10[k]), [hist[k][-1]] + list(p90[k]), color=c, alpha=0.13, lw=0)
    ax.axvline(t_last, color="#777", lw=0.8, ls=":")
    ax.set_xlabel("Year", fontsize=12, fontweight="bold")
    ax.set_ylabel("Area (km\u00b2)", fontsize=12, fontweight="bold")
    ax.set_title(f"Constrained LULC Area Projection: Vaigai Basin ({years[0]} - {targets[-1]})", fontsize=13, fontweight="bold")
    start = int(np.ceil(years[0] / 5) * 5)
    ax.set_xticks(list(range(start, int(targets[-1]) + 1, 5)))
    ax.grid(True, color="#d9d9d9", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)
    ax.set_xlim(years[0] - 1, targets[-1] + 1)
    ax.tick_params(labelsize=10)
    h = [Line2D([0], [0], color=LINE_COLS[k], lw=3, label=NAMES[k]) for k in range(7)]
    h += [Line2D([0], [0], color="k", lw=2, marker="o", ms=6, label="Observed (MSCA maps)"),
          Line2D([0], [0], color="k", lw=2, ls="--", marker="s", ms=6, mfc="white", label="Forecast (baseline)"),
          Patch(facecolor="#999", alpha=0.3, label="10-90 % noise range")]
    ax.legend(handles=h, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=True, fontsize=10, edgecolor="#888")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_map(path, arr, profile, year, river_lines, road_lines, src_note):
    left, top = profile["transform"].c, profile["transform"].f
    right, bottom = left + profile["transform"].a * arr.shape[1], top + profile["transform"].e * arr.shape[0]
    fig, ax = plt.subplots(figsize=(10.5, 7.0))
    ax.imshow(np.ma.masked_equal(arr, NODATA), cmap=ListedColormap(COLS), vmin=0, vmax=6, interpolation="nearest",
              extent=(left, right, bottom, top), aspect="auto")
    for ln in road_lines or []:
        ax.plot(ln[:, 0], ln[:, 1], color="black", lw=0.25, alpha=0.55)
    for ln in river_lines or []:
        ax.plot(ln[:, 0], ln[:, 1], color="#6FB3E8", lw=0.9)
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_aspect(1 / np.cos(np.radians((top + bottom) / 2)))
    xt = np.arange(np.ceil(left * 5) / 5, right, 0.2)
    yt = np.arange(np.ceil(bottom * 5) / 5, top, 0.2)
    ax.set_xticks(xt)
    ax.set_yticks(yt)
    ax.set_xticklabels([f"{x:.3f}\u00b0E" for x in xt], fontsize=7)
    ax.set_yticklabels([f"{y:.3f}\u00b0N" for y in yt], fontsize=7)
    ax.tick_params(top=True, right=True, labeltop=True, labelright=True, labelbottom=True, labelleft=True, length=2)
    h = [Patch(facecolor=COLS[k], edgecolor="#555", lw=0.4, label=NAMES[k].upper()) for k in range(7)]
    if river_lines:
        h.append(Line2D([0], [0], color="#6FB3E8", lw=1.2, label="VAIGAI RIVER"))
    if road_lines:
        h.append(Line2D([0], [0], color="black", lw=0.8, label="ROAD NETWORK"))
    leg = ax.legend(handles=h, title=f"PREDICTED LULC {year}", loc="center", bbox_to_anchor=(0.50, 0.30), frameon=True,
                    fontsize=9, title_fontsize=12, edgecolor="black", fancybox=False, framealpha=1.0, borderpad=0.9)
    leg.get_title().set_fontweight("bold")
    leg.get_frame().set_linewidth(1.4)
    lat = (top + bottom) / 2
    deg10 = 10 / (111.32 * np.cos(np.radians(lat)))
    x0 = left + 0.46 * (right - left)
    y0 = bottom + 0.11 * (top - bottom)
    for i in range(2):
        ax.add_patch(plt.Rectangle((x0 + i * deg10, y0), deg10, 0.012 * (top - bottom), fc="k" if i == 0 else "w",
                                   ec="k", lw=0.8, zorder=5))
    for i, lab in enumerate(["0", "10", "20 km"]):
        ax.text(x0 + i * deg10, y0 - 0.012 * (top - bottom), lab, ha="center", va="top", fontsize=8, fontweight="bold")
    ax.annotate("N", xy=(0.955, 0.93), xytext=(0.955, 0.80), xycoords="axes fraction", ha="center", va="bottom",
                fontsize=13, fontweight="bold", arrowprops=dict(arrowstyle="-|>", color="black", lw=1.6, mutation_scale=22))
    fig.text(0.5, 0.012, src_note, ha="center", va="bottom", fontsize=8, fontweight="bold")
    fig.subplots_adjust(left=0.07, right=0.93, top=0.95, bottom=0.10)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_encroach(path, centers, vol_target, vol_base, year, base_label, zone_edges, px_equiv, bin_km):
    sm = lambda v: ndi.uniform_filter1d(v, size=3, mode="nearest")
    y = sm(vol_target) * px_equiv
    xs = np.r_[0.0, centers]                                       # start the curve at the river bank (x = 0)
    ext = lambda v: np.r_[v[0], v]
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    ax.fill_between(xs, ext(y), color="#E08A8A", alpha=0.95, lw=0)
    ax.plot(xs, ext(y), color="#B22222", lw=2.0, label=f"{year} (projected)")
    if vol_base is not None:
        ax.plot(xs, ext(sm(vol_base) * px_equiv), color="#333333", lw=1.6, ls="--", label=base_label)
        ax.legend(loc="center right", frameon=True, fontsize=10, edgecolor="#888")
    xmax = centers[-1] + (centers[1] - centers[0]) / 2
    ymax = max(y.max(), (sm(vol_base) * px_equiv).max() if vol_base is not None else 0) * 1.12
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    for e in zone_edges:
        ax.axvline(e, color="k", ls="--", lw=1.6)
    labels = ["Peak Saturation", "Critical Density", "Moderate Decline", "Exponential Drop-off"]
    mids = [(0 + zone_edges[0]) / 2] + [(zone_edges[i] + zone_edges[i + 1]) / 2 for i in range(len(zone_edges) - 1)] \
        + [(zone_edges[-1] + xmax) / 2]
    for m, lab in zip(mids, labels):
        ax.text(m, ymax * 0.985, lab, ha="center", va="top", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Distance from Vaigai River (Kilometers)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Urban Sprawl Volume (Number of 10m Pixels)", fontsize=12, fontweight="bold")
    ax.set_title(f"{year} Predicted Urban Encroachment along Vaigai River Corridor", fontsize=13, fontweight="bold")
    ax.text(0.995, 0.012, f"{bin_km:.2f} km distance bins, 3-bin smoothing", transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
    ax.grid(True, color="#999", ls=":", lw=0.7)
    ax.set_axisbelow(True)
    ax.ticklabel_format(axis="y", style="plain")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=[2020, 2021, 2022, 2023, 2024])
    ap.add_argument("--map_dir", default="outputs")
    ap.add_argument("--targets", type=int, nargs="+", default=[2025, 2030, 2035, 2040, 2045, 2050])
    ap.add_argument("--map_year", type=int, default=2035, help="year drawn as the main map PNG")
    ap.add_argument("--river", help="Vaigai river lines (GeoJSON, or shp/gpkg with geopandas)")
    ap.add_argument("--roads", help="optional road network, drawn on the map only")
    ap.add_argument("--stack", help="optional 28-band raster; its elevation and slope bands feed the suitability model")
    ap.add_argument("--elev_band", type=int, default=27)
    ap.add_argument("--slope_band", type=int, default=28)
    ap.add_argument("--absorb", default="3:0.6,6:0.3,1:0.1", help="class:weight list that absorbs the area balance")
    ap.add_argument("--tau", type=float, default=0.0, help="damping time in years (0 = plain linear trend)")
    ap.add_argument("--ensemble", type=int, default=300)
    ap.add_argument("--noise", type=float, default=0.05, help="random noise in the spatial suitability (0 = none)")
    ap.add_argument("--max_km", type=float, default=6.0)
    ap.add_argument("--bin_km", type=float, default=0.1, help="distance bin width (raised automatically to 2 pixels)")
    ap.add_argument("--zones", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default=os.path.join("outputs", "projection"))
    ap.add_argument("--png_all", action="store_true", help="draw a map PNG for every target year")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    years, targets = sorted(a.years), sorted(a.targets)
    t_last = years[-1]

    # ---- 1. observed maps
    print("== reading maps ==")
    maps, profile, samp = [], None, None
    for y in years:
        p = find_map(y, a.map_dir)
        if p is None:
            sys.exit(f"No MSCA map for {y} in {a.map_dir} (looked for map_{y}_s8.tif / map28_{y}_s8.tif)")
        with rasterio.open(p) as s:
            maps.append(s.read(1))
            if profile is None:
                profile, samp = s.profile, pixel_km(s)
                crs, bounds = s.crs, s.bounds
        print(f"  {y}: {p}")
    if len({m.shape for m in maps}) != 1:
        sys.exit("The maps have different sizes; they must come from the same raster grid.")
    basin = maps[-1] != NODATA
    n_basin = int(basin.sum())
    pix_km2 = samp[0] * samp[1]
    total = n_basin * pix_km2
    print(f"  pixel {samp[0] * 1000:.0f} x {samp[1] * 1000:.0f} m, basin {total:.0f} km2")
    if 2024 in years:
        print("  reminder: check that the 2024 map comes from the same per-year pipeline as 2020-2023")

    hist = np.array([[np.count_nonzero(m[basin] == k) * pix_km2 for m in maps] for k in range(7)])
    write_csv(os.path.join(a.out_dir, "areas_historical.csv"), ["class"] + years,
              [[NAMES[k]] + [f"{v:.1f}" for v in hist[k]] for k in range(7)])
    print("\nObserved class areas (km2):")
    for k in range(7):
        print(f"  {NAMES[k]:<20}" + "".join(f"{v:9.1f}" for v in hist[k]))

    # ---- 2. constrained trend baseline + noise ensemble
    absorb_w = np.zeros(7)
    for part in a.absorb.split(","):
        k, w = part.split(":")
        absorb_w[int(k)] = float(w)
    obs_last = hist[:, -1]
    hist_max = hist.max(1)
    trends = [fit_trend(years, hist[k], t_last) for k in range(7)]
    base = project_areas(trends, targets, t_last, total, obs_last, hist_max, absorb_w, tau=a.tau)
    draws = np.stack([project_areas(trends, targets, t_last, total, obs_last, hist_max, absorb_w, rng, True, a.tau)
                      for _ in range(a.ensemble)])
    p10, p90 = np.percentile(draws, 10, 0), np.percentile(draws, 90, 0)
    rows = []
    for k in range(7):
        for i, t in enumerate(targets):
            rows.append([t, NAMES[k], f"{base[k, i]:.1f}", f"{p10[k, i]:.1f}", f"{p90[k, i]:.1f}"])
    write_csv(os.path.join(a.out_dir, "areas_projection.csv"), ["year", "class", "baseline_km2", "p10_km2", "p90_km2"], rows)
    print("\nBaseline projection (km2) [10-90 % range]:")
    print("  " + " " * 20 + "".join(f"{t:>20}" for t in targets))
    for k in range(7):
        print(f"  {NAMES[k]:<20}" + "".join(f"{base[k, i]:9.0f} [{p10[k, i]:4.0f}-{p90[k, i]:4.0f}]" for i in range(len(targets))))
    fig_area_projection(os.path.join(a.out_dir, "area_projection.png"), years, hist, targets, base, p10, p90, t_last)

    # ---- 3. river distance, terrain
    river_geoms = river_lines = road_lines = None
    river_km = None
    if a.river:
        river_geoms = load_geoms(a.river, crs)
        river_lines = geom_lines(river_geoms)
        rm = features.rasterize([(g, 1) for g in river_geoms], out_shape=maps[0].shape, transform=profile["transform"],
                                all_touched=True, fill=0, dtype="uint8").astype(bool)
        if not rm.any():
            sys.exit("The river layer does not fall on the map (check its CRS: it must be EPSG:4326 or readable by geopandas).")
        river_km = ndi.distance_transform_edt(~rm, sampling=samp).astype(np.float32)
        print(f"\nriver: {len(river_geoms)} features, {int(rm.sum())} river pixels")
    else:
        print("\nNo --river given: map and area projection are made, the encroachment graph is skipped.")
    if a.roads:
        road_lines = geom_lines(load_geoms(a.roads, crs))
    slope = elev = None
    if a.stack:
        print("reading elevation / slope from the stack ...")
        with rasterio.open(a.stack) as s:
            elev = s.read(a.elev_band, out_shape=maps[0].shape, resampling=Resampling.average).astype(np.float32)
            slope = s.read(a.slope_band, out_shape=maps[0].shape, resampling=Resampling.average).astype(np.float32)

    # ---- 4. base map and suitability model
    m_late = min(3, len(maps))
    base_map = mode_map(maps[-m_late:])
    m_early = max(1, min(3, len(maps) // 2 + len(maps) % 2))
    early = mode_map(maps[:m_early])
    print(f"\nbase map = consensus of {years[-m_late:]}; change model uses early {years[:m_early]} vs late {years[-m_late:]}")
    bm = BuiltModel(samp, river_km, slope, elev, rng, a.noise)
    print("fitting the built-area suitability model ...")
    eligible = np.isin(early, [1, 3, 5, 6])
    bm.fit(early == BUILT, base_map == BUILT, basin, eligible)

    # ---- 5. step-by-step allocation
    base_counts = np.bincount(base_map[basin], minlength=7).astype(np.int64)
    cur, proj_maps, map_rows = base_map, {}, []
    prof = profile.copy()
    prof.update(dtype="uint8", count=1, nodata=NODATA, compress="lzw")
    for i, t in enumerate(targets):
        tc = target_counts_from_areas(base_counts, base[:, i], obs_last, pix_km2, n_basin)
        print(f"\nallocating {t} ...")
        cur = allocate(cur, basin, tc, bm, rng, a.noise)
        cur[~basin] = NODATA
        proj_maps[t] = cur.copy()
        with rasterio.open(os.path.join(a.out_dir, f"lulc_{t}.tif"), "w", **prof) as dst:
            dst.write(cur, 1)
        got = np.bincount(cur[basin], minlength=7) * pix_km2
        map_rows += [[t, NAMES[k], f"{got[k]:.1f}", f"{base[k, i]:.1f}"] for k in range(7)]
    write_csv(os.path.join(a.out_dir, "map_areas.csv"), ["year", "class", "map_km2", "baseline_curve_km2"], map_rows)

    # ---- 6. maps
    note = "Data Source: LULC projected from MSCA classification of Sentinel-1/2 (" + f"{years[0]}-{years[-1]}" + \
           "), constrained trend + suitability allocation"
    if river_lines or road_lines:
        note += "\nRivers & Roads via OpenStreetMap  |  Coordinate System: WGS 84 (EPSG:4326)"
    else:
        note += "\nCoordinate System: WGS 84 (EPSG:4326)"
    draw = targets if a.png_all else [t for t in targets if t == a.map_year]
    for t in draw:
        fig_map(os.path.join(a.out_dir, f"lulc_{t}_map.png"), proj_maps[t], profile, t, river_lines, road_lines, note)

    # ---- 7. encroachment
    if river_km is not None:
        bin_km = max(a.bin_km, 2.0 * max(samp))                    # a bin must span at least ~2 pixels
        bins = np.arange(0, a.max_km + bin_km / 2, bin_km)
        centers = (bins[:-1] + bins[1:]) / 2
        base_vol = encroachment(base_map == BUILT, river_km, pix_km2, bins)
        series = {f"{t_last} (consensus)": base_vol}
        for t in targets:
            series[str(t)] = encroachment(proj_maps[t] == BUILT, river_km, pix_km2, bins)
        write_csv(os.path.join(a.out_dir, "encroachment_bins.csv"), ["distance_km"] + list(series),
                  [[f"{c:.2f}"] + [f"{series[s][i]:.4f}" for s in series] for i, c in enumerate(centers)])
        srows, limits = [], [0.5, 1, 2, 3, 5]
        maps_by_label = {f"{t_last} (consensus)": base_map}
        maps_by_label.update({str(t): proj_maps[t] for t in targets})
        for s_, v in series.items():
            r = [s_, f"{np.count_nonzero(maps_by_label[s_] == BUILT) * pix_km2:.1f}"]
            r += [f"{v[centers < L].sum():.1f}" for L in limits]
            r += [f"{100 * v[centers < L].sum() / max(v.sum(), 1e-9):.1f}" for L in limits]
            srows.append(r)
        write_csv(os.path.join(a.out_dir, "encroachment_summary.csv"),
                  ["year", "built_km2_total"] + [f"km2_within_{L}km" for L in limits] + [f"pct_within_{L}km" for L in limits], srows)
        print("\nBuilt area near the river (km2 within 1 / 2 / 3 km, and % of all built area within the first 6 km):")
        for s, r in zip(series, srows):
            print(f"  {s:<18} total {r[1]:>7}   <1 km {r[3]:>7}   <2 km {r[4]:>7}   <3 km {r[5]:>7}")
        ty = a.map_year if a.map_year in proj_maps else targets[-1]
        fig_encroach(os.path.join(a.out_dir, f"encroachment_{ty}.png"), centers, series[str(ty)], base_vol, ty,
                     f"{t_last} (observed consensus)", a.zones, 1.0 / 1e-4, bin_km)
    print(f"\nDone. Files are in {a.out_dir}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
