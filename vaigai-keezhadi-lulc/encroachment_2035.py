"""Urban encroachment along the Vaigai river corridor for one predicted year (default 2035).

Reads the MSCA prediction written by PREDICTIONMSCAA.py (outputs/projection_msca/lulc_msca_2035.tif), measures the distance
of every Built Area cell from the river, and writes

  encroachment_2035.png        built-area volume vs distance from the river (the corridor graph, with 1/2/3 km zones)
  encroachment_map_2035.png    map of the built area coloured by distance zone, new growth since the base year in red
  encroachment_bins_2035.csv   km2 of built area per distance bin (prediction and base year)
  encroachment_summary_2035.csv  km2 and share of built area inside 0.5 / 1 / 2 / 3 / 5 km

Usage (from D:\\laptop_bundle, project_lulc.py and the other scripts in the same folder):
  python encroachment_2035.py --river data\\vaigai_river.geojson
Optional:
  --lulc outputs\\projection_msca\\lulc_msca_2035.tif   predicted map (default)
  --base_map outputs\\map28_2024_s8.tif                 observed map for the dashed comparison curve (default: 2024 map)
  --year 2035  --zones 1 2 3  --max_km 6  --bin_km 0.1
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
from rasterio import features
from rasterio.enums import Resampling
from scipy import ndimage as ndi

import project_lulc as P            # fonts, class names, GeoJSON reader, fig_encroach

NAMES, BUILT, NODATA = P.NAMES, P.BUILT, P.NODATA
ZONE_COLS = ["#6A0F1A", "#C9302C", "#F08A4B", "#F4D35E", "#C9C9C9"]   # inside zone 1 ... beyond the last zone


def smooth_map(m, size):
    """Same 3x3 majority filter the forecast script applies to every yearly map."""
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


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lulc", default=os.path.join("outputs", "projection_msca", "lulc_msca_2035.tif"))
    ap.add_argument("--year", type=int, default=2035)
    ap.add_argument("--base_map", default=os.path.join("outputs", "map28_2024_s8.tif"))
    ap.add_argument("--base_label", default="2024 (observed)")
    ap.add_argument("--river", required=True, help="Vaigai river lines, GeoJSON in EPSG:4326")
    ap.add_argument("--max_km", type=float, default=6.0)
    ap.add_argument("--bin_km", type=float, default=0.1)
    ap.add_argument("--zones", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    ap.add_argument("--out_dir", default=os.path.join("outputs", "projection_msca"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    with rasterio.open(a.lulc) as s:
        pred, tr, crs, bounds = s.read(1), s.transform, s.crs, s.bounds
        samp = P.pixel_km(s)
        H, W = pred.shape
    basin = pred != NODATA
    pix_km2 = samp[0] * samp[1]
    print(f"prediction {a.year}: {H} x {W} cells, pixel {samp[0] * 1000:.0f} x {samp[1] * 1000:.0f} m, "
          f"built {np.count_nonzero(pred == BUILT) * pix_km2:.0f} km2")

    base = None
    if a.base_map and os.path.exists(a.base_map):
        with rasterio.open(a.base_map) as s:                       # coarsen the observed map onto the same grid
            base = smooth_map(s.read(1, out_shape=(H, W), resampling=Resampling.mode), 3)
        base[~basin] = NODATA
        print(f"base map {a.base_map}: built {np.count_nonzero(base == BUILT) * pix_km2:.0f} km2")
    else:
        print(f"  (no base map at {a.base_map}: the comparison curve and the new-growth layer are skipped)")

    geoms = P.load_geoms(a.river, crs)
    rm = features.rasterize([(g, 1) for g in geoms], out_shape=(H, W), transform=tr, all_touched=True,
                            fill=0, dtype="uint8").astype(bool)
    if not rm.any():
        sys.exit("The river layer does not fall on the map (it must be EPSG:4326).")
    dist = ndi.distance_transform_edt(~rm, sampling=samp).astype(np.float32)
    print(f"river: {len(geoms)} features, {int(rm.sum())} river cells")

    bin_km = max(a.bin_km, 2.0 * max(samp))
    bins = np.arange(0, a.max_km + bin_km / 2, bin_km)
    centers = (bins[:-1] + bins[1:]) / 2
    hist = lambda m: np.histogram(dist[m == BUILT], bins=bins)[0] * pix_km2
    v_pred = hist(pred)
    v_base = hist(base) if base is not None else None

    # ---- tables
    cols = {f"{a.year}_km2": v_pred}
    if v_base is not None:
        cols[f"{a.base_label}_km2"] = v_base
    write_csv(os.path.join(a.out_dir, f"encroachment_bins_{a.year}.csv"), ["distance_km"] + list(cols),
              [[f"{c:.2f}"] + [f"{cols[k][i]:.4f}" for k in cols] for i, c in enumerate(centers)])
    limits = [0.5, 1, 2, 3, 5]
    rows = []
    for label, m in [(str(a.year), pred)] + ([(a.base_label, base)] if base is not None else []):
        v = hist(m)
        tot = np.count_nonzero(m == BUILT) * pix_km2
        rows.append([label, f"{tot:.1f}"] + [f"{np.count_nonzero((m == BUILT) & (dist < L)) * pix_km2:.1f}" for L in limits]
                    + [f"{100 * np.count_nonzero((m == BUILT) & (dist < L)) * pix_km2 / max(tot, 1e-9):.1f}" for L in limits])
    write_csv(os.path.join(a.out_dir, f"encroachment_summary_{a.year}.csv"),
              ["map", "built_km2_total"] + [f"km2_within_{L}km" for L in limits] + [f"pct_within_{L}km" for L in limits], rows)
    print("\nBuilt area near the river (km2 / % of that map's built area):")
    for r in rows:
        print(f"  {r[0]:<16} total {r[1]:>7}   <1 km {r[3]:>7} ({r[8]}%)   <2 km {r[4]:>7} ({r[9]}%)   <3 km {r[5]:>7} ({r[10]}%)")
    if base is not None:
        grow = (pred == BUILT) & (base != BUILT)
        print(f"\nnew built area {a.year} vs base: {np.count_nonzero(grow) * pix_km2:.0f} km2, "
              f"of which within 1 km of the river {np.count_nonzero(grow & (dist < 1)) * pix_km2:.0f} km2, "
              f"within 2 km {np.count_nonzero(grow & (dist < 2)) * pix_km2:.0f} km2")

    # ---- graph (same style as the earlier example)
    px_equiv = 1.0 / 1e-4                                          # km2 -> number of 10 m pixels
    P.fig_encroach(os.path.join(a.out_dir, f"encroachment_{a.year}.png"), centers, v_pred, v_base, a.year,
                   a.base_label, a.zones, px_equiv, bin_km)

    # ---- map: built area by distance zone, new growth since the base year
    edges = list(a.zones)
    zone = np.digitize(dist, edges)                                # 0 = inside first zone ... len(edges) = beyond the last
    img = np.full((H, W), np.nan, np.float32)
    img[basin] = 0                                                 # basin background
    built = pred == BUILT
    img[built] = 1 + zone[built]                                   # 1..len(edges)+1
    if base is not None:
        old = built & (base == BUILT)
        img[old] = 1 + len(edges) + 1                              # existing built area (base year)
    ncol = len(edges) + 1
    new_cols = ZONE_COLS[:len(edges)] + [ZONE_COLS[-1]]
    cmap = ListedColormap(["#F2F0EB"] + new_cols + (["#4D4D4D"] if base is not None else []))
    cmap.set_bad("white")
    lon0, lat0, lon1, lat1 = bounds.left, bounds.bottom, bounds.right, bounds.top
    fig, ax = plt.subplots(figsize=(11, 7.4))
    ax.imshow(np.ma.masked_invalid(img), cmap=cmap, vmin=0, vmax=len(cmap.colors) - 1, interpolation="nearest",
              extent=(lon0, lon1, lat0, lat1), aspect=1 / np.cos(np.deg2rad((lat0 + lat1) / 2)))
    rv = np.ma.masked_where(~rm, np.ones((H, W)))
    ax.imshow(rv, cmap=ListedColormap(["#4E9BD6"]), extent=(lon0, lon1, lat0, lat1),
              aspect=1 / np.cos(np.deg2rad((lat0 + lat1) / 2)), interpolation="nearest")
    ax.set_xlabel("Longitude (\u00b0E)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Latitude (\u00b0N)", fontsize=11, fontweight="bold")
    ax.set_title(f"{a.year} Predicted Urban Encroachment along the Vaigai River Corridor", fontsize=13, fontweight="bold")
    ax.tick_params(labelsize=9)
    zl = [f"New built area < {edges[0]:g} km from river"] + \
         [f"New built area {edges[i]:g}\u2013{edges[i + 1]:g} km" for i in range(len(edges) - 1)] + \
         [f"New built area > {edges[-1]:g} km"]
    if base is None:
        zl = [z.replace("New built", "Built") for z in zl]
    h = [Patch(facecolor=c, edgecolor="#555", label=l) for c, l in zip(new_cols, zl)]
    if base is not None:
        h.append(Patch(facecolor="#4D4D4D", edgecolor="#555", label=f"Existing built area in {a.base_label}"))
    h.append(Patch(facecolor="#4E9BD6", label="Vaigai river"))
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.06), fontsize=9, frameon=True, edgecolor="#888", title=None)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, f"encroachment_map_{a.year}.png"), dpi=300)
    plt.close(fig)
    print(f"\nDone. Files are in {a.out_dir}")


if __name__ == "__main__":
    main()
