"""Sanity-check one year's sample CSVs against that year's 28-band raster and Dynamic World labels.

  python check_samples.py --year 2023 --train_csv data/samples/train_2023.csv --val_csv data/samples/val_2023.csv ^
         --raster data/rasters28/vaigai_2023.tif --dw data/dw_2023.tif
Prints PASS / WARN lines. Reads only the pixels at the points (never the whole raster)."""
import argparse
import numpy as np
import pandas as pd
import rasterio
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("--year", type=int, required=True)
ap.add_argument("--train_csv", required=True)
ap.add_argument("--val_csv", required=True)
ap.add_argument("--raster", required=True)
ap.add_argument("--dw", required=True)
a = ap.parse_args()
NAMES = ["Water", "Trees", "Flooded", "Crops", "Built", "Bare", "Rangeland"]
bad = 0

def flag(ok, msg, warn=False):
    global bad
    print(("PASS  " if ok else ("WARN  " if warn else "FAIL  ")) + msg)
    if not ok and not warn:
        bad += 1

def sample(path, xy, bands):
    with rasterio.open(path) as r:
        inside = np.array([r.bounds.left <= x <= r.bounds.right and r.bounds.bottom <= y <= r.bounds.top for x, y in xy])
        out = np.zeros((len(xy), len(bands)), dtype=float)
        if inside.any():
            vals = np.array(list(r.sample([tuple(p) for p in np.asarray(xy)[inside]], indexes=bands)), dtype=float)
            out[inside] = vals
        return inside, out

for name, f in (("train", a.train_csv), ("val", a.val_csv)):
    d = pd.read_csv(f)
    print(f"\n== {name}: {len(d)} rows ==")
    flag(list(d.columns[:4]) == ["year", "lon", "lat", "class_id"], f"columns {list(d.columns)}")
    flag((d["year"] == a.year).all(), f"all rows are year {a.year}")
    flag(d["class_id"].between(0, 6).all(), "class_id within 0-6")
    cnt = d["class_id"].value_counts().reindex(range(7), fill_value=0)
    print("      per class:", {NAMES[i]: int(cnt[i]) for i in range(7)})
    flag(cnt.min() > 0 and cnt.min() >= 0.8 * cnt.max(), "classes roughly balanced (min >= 80% of max)", warn=True)
    flag(not d.duplicated(["lon", "lat"]).any(), "no duplicate coordinates", warn=True)
    xy = d[["lon", "lat"]].values
    ins, v = sample(a.raster, xy, [1, 2, 3])
    flag(ins.all(), f"all points inside the raster extent ({int((~ins).sum())} outside)")
    empty = (v == 0).all(axis=1) & ins
    flag(empty.mean() < 0.02, f"points on empty (all-zero) pixels: {empty.mean()*100:.1f}% (<2% ok)", warn=True)
    ins2, dw = sample(a.dw, xy, [1])
    dwl = dw[:, 0]
    valid = ins2 & (dwl != 255)
    flag(valid.mean() > 0.98, f"points on valid Dynamic World pixels: {valid.mean()*100:.1f}%", warn=True)
    agree = (dwl[valid] == d["class_id"].values[valid]).mean()
    flag(agree > 0.90, f"label == Dynamic World label at the point: {agree*100:.1f}% (expect >90%; DW tif is 20 m)", warn=True)

tr, va = pd.read_csv(a.train_csv), pd.read_csv(a.val_csv)
dmin, _ = cKDTree(tr[["lon", "lat"]].values).query(va[["lon", "lat"]].values)
flag(dmin.min() >= 0.0032, f"nearest val-train distance {dmin.min()*111:.2f} km (>= 0.35 km needed; 0 = leakage)")
blk = lambda d: set(zip(np.floor(d.lon / 0.05).astype(int), np.floor(d.lat / 0.05).astype(int)))
shared = blk(tr) & blk(va)
flag(len(shared) == 0, f"train and val share {len(shared)} 0.05-degree blocks (0 = clean spatial split)")
print("\n" + ("ALL HARD CHECKS PASSED" if bad == 0 else f"{bad} HARD CHECK(S) FAILED - fix before training"))
