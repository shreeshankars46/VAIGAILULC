"""Floodplain encroachment: how much built area lies inside the DEM-defined flood zone of the Vaigai, year by year.

  python floodplain_encroachment.py --river data\\vaigai_river.geojson --stack data\\rasters28\\vaigai_2025.tif ^
      --maps outputs\\map_{Y}_s8.tif --years 2020 2021 2022 2023 2024 2025 --out_dir outputs\\paper_figs
  optional: --extra "2035=outputs\\projection_msca\\lulc_msca_2035.tif"   (add a projected map to the table)
            --dem path\\dem.tif  (use another DEM instead of band 27 of the stack, e.g. FABDEM or SRTM exported from Earth Engine)

Method (HAND = Height Above Nearest Drainage):
  1. every cell is assigned to its nearest river cell; the river-bed elevation there is the median DEM value of river cells within --smooth_km
  2. HAND = DEM cell - river-bed elevation of its nearest river cell
  3. flood zones = cells with HAND <= h (default 2, 5, 10 m) within --max_km of the river AND connected to the river (4-neighbour region)
  4. built area (class 4) of every year is counted inside each zone (km2), the share of the zone that is built and the growth since the first year;
     the same is given for the rest of the basin for comparison.
Outputs: floodplain_hand_zones.tif, floodplain_built_by_year.csv, fig_floodplain_encroachment.png/.pdf, floodplain_numbers.txt
Limits: the zones are DEM-based flood-prone areas, not modelled flood extents (no discharge, no hydraulics).  The 30 m SRTM has a vertical error of several metres
on flat ground, so the 2 m zone is uncertain; read the zones as nested 'low, medium and high' flood-prone belts and, if possible, check them against a flood record.
"""
import argparse, json, os, sys
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from rasterio.enums import Resampling
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ap = argparse.ArgumentParser()
ap.add_argument("--river", required=True); ap.add_argument("--maps", required=True)
ap.add_argument("--years", type=int, nargs="+", default=[2020, 2021, 2022, 2023, 2024, 2025])
ap.add_argument("--extra", action="append", default=[], help='"2035=path" projected map(s)')
ap.add_argument("--stack", default=None); ap.add_argument("--elev_band", type=int, default=27); ap.add_argument("--elev_scale", type=float, default=1.0)
ap.add_argument("--dem", default=None)
ap.add_argument("--hand", type=float, nargs=3, default=[2.0, 5.0, 10.0]); ap.add_argument("--max_km", type=float, default=5.0)
ap.add_argument("--smooth_km", type=float, default=2.0)
ap.add_argument("--out_dir", default=os.path.join("outputs", "paper_figs")); ap.add_argument("--dpi", type=int, default=600)
A = ap.parse_args(); os.makedirs(A.out_dir, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "pdf.fonttype": 42})
if not (A.dem or A.stack):
    raise SystemExit("give --stack (elevation = band --elev_band) or --dem")

first = A.maps.replace("{Y}", str(A.years[0]))
with rasterio.open(first) as s:
    H, W, T, crs, prof = s.height, s.width, s.transform, s.crs, s.profile.copy()
    bnd = s.bounds
    lat0 = (bnd.top + bnd.bottom) / 2
    dx, dy = abs(T.a) * 111.32 * np.cos(np.deg2rad(lat0)), abs(T.e) * 111.32
    m0 = s.read(1)
gj = json.load(open(A.river, encoding="utf-8"))
geoms = [f["geometry"] for f in gj["features"]] if "features" in gj else [gj.get("geometry", gj)]
rm = features.rasterize([(g, 1) for g in geoms], out_shape=(H, W), transform=T, all_touched=True, fill=0, dtype="uint8").astype(bool)
if not rm.any():
    raise SystemExit("the river layer does not fall on the map (it must be EPSG:4326)")
src, band = (A.dem, 1) if A.dem else (A.stack, A.elev_band)
with rasterio.open(src) as s:
    nod = s.nodata
    dem = s.read(band, out_shape=(H, W), resampling=Resampling.average, window=rasterio.windows.from_bounds(*bnd, transform=s.transform), boundless=True, fill_value=np.nan).astype("float32") * (1.0 if A.dem else A.elev_scale)
if nod is not None:
    dem[dem == nod] = np.nan
valid_map = m0 <= 6
print(f"DEM on the map grid: min {np.nanmin(dem[valid_map]):.0f}, median {np.nanmedian(dem[valid_map]):.0f}, max {np.nanmax(dem[valid_map]):.0f} m  (check these are metres; if not use --elev_scale)")
dist, (ir, ic) = ndi.distance_transform_edt(~rm, sampling=(dy, dx), return_indices=True)
rr, cc = np.nonzero(rm)
pts = np.c_[rr * dy, cc * dx]
tree = cKDTree(pts)
bed = np.full((H, W), np.nan, "float32")
elev_r = dem[rr, cc]
for i, nb in enumerate(tree.query_ball_point(pts, A.smooth_km)):
    v = elev_r[nb]; v = v[np.isfinite(v)]
    bed[rr[i], cc[i]] = np.median(v) if v.size else np.nan
hand = dem - bed[ir, ic]
hs = sorted(A.hand)
zone = np.zeros((H, W), "uint8")
for k, h in reversed(list(enumerate(hs, 1))):                 # largest first, so smaller zones overwrite
    cand = ((hand <= h) & (dist <= A.max_km) & valid_map) | rm
    lab, n = ndi.label(cand)
    keep = np.unique(lab[rm]); keep = keep[keep > 0]
    comp = np.isin(lab, keep) & ~rm
    zone[comp] = k
zone[rm] = 1
prof.update(count=1, dtype="uint8", nodata=255, compress="lzw")
with rasterio.open(os.path.join(A.out_dir, "floodplain_hand_zones.tif"), "w", **prof) as o:
    o.write(np.where(valid_map, zone, 255).astype("uint8"), 1)
cum = {k: (zone >= 1) & (zone <= k) for k in (1, 2, 3)}       # zone<=k means HAND<=hs[k-1]
cell = dx * dy
labels = {k: f"HAND ≤ {hs[k - 1]:g} m" for k in (1, 2, 3)}
area = {k: float((cum[k] & valid_map).sum() * cell) for k in cum}; basin_area = float(valid_map.sum() * cell)
print("zone areas km2:", {labels[k]: round(v, 1) for k, v in area.items()})
maps = [(str(y), A.maps.replace("{Y}", str(y))) for y in A.years] + [tuple(e.split("=", 1)) for e in A.extra]
rows = []
for lab_y, path in maps:
    with rasterio.open(path) as s:
        m = s.read(1, out_shape=(H, W), resampling=Resampling.nearest)
    v = m <= 6; b = (m == 4) & v
    tot = float(b.sum() * cell)
    for k in (1, 2, 3):
        z = cum[k] & v
        rows.append(dict(year=lab_y, zone=labels[k], zone_km2=round(area[k], 1), built_km2=round(float((b & z).sum() * cell), 2), pct_of_zone_built=round(100 * float((b & z).sum()) / max(z.sum(), 1), 2)))
    out = v & ~cum[3]
    rows.append(dict(year=lab_y, zone="outside (rest of basin)", zone_km2=round(float(out.sum() * cell), 1), built_km2=round(float((b & out).sum() * cell), 2), pct_of_zone_built=round(100 * float((b & out).sum()) / max(out.sum(), 1), 2)))
    rows.append(dict(year=lab_y, zone="whole basin", zone_km2=round(basin_area, 1), built_km2=round(tot, 2), pct_of_zone_built=round(100 * tot / basin_area, 2)))
df = pd.DataFrame(rows); df.to_csv(os.path.join(A.out_dir, "floodplain_built_by_year.csv"), index=False)
yl = [m[0] for m in maps]; y0, y1 = A.years[0], A.years[-1]
lines = []
for zname in list(labels.values()) + ["outside (rest of basin)", "whole basin"]:
    a0 = df[(df.year == str(y0)) & (df.zone == zname)].iloc[0]; a1 = df[(df.year == str(y1)) & (df.zone == zname)].iloc[0]
    g = 100 * (a1.built_km2 - a0.built_km2) / max(a0.built_km2, 1e-9)
    lines.append(f"{zname:26s} zone {a1.zone_km2:8.1f} km2 | built {y0}: {a0.built_km2:7.2f} km2 ({a0.pct_of_zone_built:4.1f} %)  {y1}: {a1.built_km2:7.2f} km2 ({a1.pct_of_zone_built:4.1f} %)  growth {a1.built_km2 - a0.built_km2:+7.2f} km2 ({g:+5.1f} %)")
for lab_y, _ in maps[len(A.years):]:
    for zname in labels.values():
        a = df[(df.year == lab_y) & (df.zone == zname)].iloc[0]
        lines.append(f"projected {lab_y}: {zname} built {a.built_km2:.2f} km2 ({a.pct_of_zone_built:.1f} % of the zone)")
open(os.path.join(A.out_dir, "floodplain_numbers.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n"); print("\n".join(lines))
# ------------------------------------------------------------------ figure
step = max(1, W // 1100)
last = A.maps.replace("{Y}", str(y1))
with rasterio.open(last) as s:
    mlast = s.read(1)
bl = (mlast == 4) & (mlast <= 6)
base = np.where(valid_map, 0.93, np.nan)
img = np.dstack([base, base, base])
for k, col in ((1, (0.20, 0.45, 0.75)), (2, (0.55, 0.74, 0.90)), (3, (0.80, 0.88, 0.96))):
    img[(zone == k) & valid_map] = col
img[rm] = (0.05, 0.20, 0.50)
img[bl & (zone == 0)] = (0.75, 0.75, 0.75)
img[bl & (zone >= 1)] = (0.93, 0.01, 0.16)
img[~valid_map] = 1
EXT = (bnd.left, bnd.right, bnd.bottom, bnd.top)
fig = plt.figure(figsize=(7.2, 3.5))
ax = fig.add_axes([0.01, 0.17, 0.46, 0.72]); ax.imshow(img[::step, ::step], extent=EXT, aspect=1 / np.cos(np.deg2rad(lat0)), interpolation="nearest")
ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"(a) DEM flood zones and built area {y1}", fontsize=7.5, fontweight="bold")
fig.legend(handles=[Patch(fc=(0.05, 0.20, 0.50), label="river"), Patch(fc=(0.20, 0.45, 0.75), label=labels[1]), Patch(fc=(0.55, 0.74, 0.90), label=labels[2]), Patch(fc=(0.80, 0.88, 0.96), label=labels[3]),
                    Patch(fc=(0.93, 0.01, 0.16), label="built area inside the zones"), Patch(fc=(0.75, 0.75, 0.75), label="built area outside")], loc="lower left", ncol=3, fontsize=5.8, frameon=False, bbox_to_anchor=(0.01, 0.0), handlelength=1.0)
a2 = fig.add_axes([0.55, 0.17, 0.20, 0.70]); a3 = fig.add_axes([0.80, 0.17, 0.19, 0.70])
cols = ["#1F5FA8", "#6FA8DC", "#B7D3EC"]
for k, (zname, c) in enumerate(zip(labels.values(), cols)):
    d = df[df.zone == zname]; a2.plot(range(len(yl)), d.built_km2.values, "-o", color=c, ms=3, lw=1.3, label=zname)
    a3.plot(range(len(yl)), d.pct_of_zone_built.values, "-o", color=c, ms=3, lw=1.3)
d = df[df.zone == "outside (rest of basin)"]; a3.plot(range(len(yl)), d.pct_of_zone_built.values, "--s", color="#888888", ms=2.5, lw=1.0, label="rest of basin")
for a, t, yl_ in ((a2, "(b) Built area in the zone (km²)", "km²"), (a3, "(c) Share of zone built (%)", "%")):
    a.set_xticks(range(len(yl))); a.set_xticklabels(yl, fontsize=5.5, rotation=60); a.tick_params(labelsize=6); a.set_title(t, fontsize=7, fontweight="bold")
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
a2.legend(fontsize=5.5, frameon=False, loc="best"); a3.legend(fontsize=5.5, frameon=False, loc="best")
fig.savefig(os.path.join(A.out_dir, "fig_floodplain_encroachment.png"), dpi=A.dpi, facecolor="white"); fig.savefig(os.path.join(A.out_dir, "fig_floodplain_encroachment.pdf"), facecolor="white")
print("saved fig_floodplain_encroachment.png/.pdf, floodplain_built_by_year.csv, floodplain_hand_zones.tif, floodplain_numbers.txt")
