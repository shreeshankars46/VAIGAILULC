"""Stratified random reference points for an INDEPENDENT accuracy assessment (labelled by you from high-resolution imagery).

  python make_reference_points.py --map outputs\\map_mscaf_2025.tif --n_per_class 100 --train_csv data\\samples\\train_2025.csv ^
      --out_dir outputs\\reference
Writes
  reference_points_blind.csv   id, lon, lat, label      <- fill 'label' (0-6 or the class name); leave blank / 'unsure' if you cannot tell
  reference_points.kml         open in Google Earth Pro (ids only, so you are not biased by the map class)
  reference_points_key.csv     id, map_class, stratum weight   (keep it away while labelling; score_reference.py uses it)
Points are random inside each mapped class, >= --min_dist_m apart and farther than --buffer_deg from every training point.
Label the pixel at the point at the image date of --year (Google Earth historical imagery slider); classes: 0 Water, 1 Trees,
2 Flooded vegetation, 3 Crops, 4 Built area, 5 Bare ground, 6 Rangeland.
"""
import argparse
import json
import math
import os

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from scipy.spatial import cKDTree

import project_lulc as P

NAMES = ["Water", "Trees", "Flooded vegetation", "Crops", "Built area", "Bare ground", "Rangeland"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--n_per_class", type=int, default=100)
    ap.add_argument("--min_dist_m", type=float, default=300.0)
    ap.add_argument("--train_csv", default=None)
    ap.add_argument("--buffer_deg", type=float, default=0.0032)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--out_dir", default=os.path.join("outputs", "reference"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    with rasterio.open(a.map) as s:
        d = max(1, math.ceil(max(s.height, s.width) / 4000))
        arr = s.read(1, out_shape=(s.height // d, s.width // d), resampling=Resampling.nearest)
        tr = s.transform
        dx, dy = P.pixel_km(s)
        px_km2 = dx * dy
    valid = arr <= 6
    counts = np.array([(arr == k).sum() for k in range(7)], float)
    area = counts * d * d * px_km2
    weights = area / area.sum()
    tree = cKDTree(pd.read_csv(a.train_csv)[["lon", "lat"]].values) if a.train_csv else None
    km_per_deg = 111.0 * math.cos(math.radians(10))
    rows = []
    for k in range(7):
        rr, cc = np.nonzero(arr == k)
        if len(rr) == 0:
            print(f"class {k} {NAMES[k]}: not in the map, skipped")
            continue
        order = rng.permutation(len(rr))
        got = []
        for j in order:
            lon, lat = tr * ((cc[j] + 0.5) * d, (rr[j] + 0.5) * d)
            if tree is not None and tree.query([lon, lat])[0] < a.buffer_deg:
                continue
            if got and (np.hypot((np.array([g[0] for g in got]) - lon) * km_per_deg, (np.array([g[1] for g in got]) - lat) * 111.0).min()
                        < a.min_dist_m / 1000.0):
                continue
            got.append((lon, lat))
            if len(got) >= a.n_per_class:
                break
        if len(got) < a.n_per_class:
            print(f"class {k} {NAMES[k]}: only {len(got)} points found (class is rare or the distance rules are strict)")
        rows += [(k, lon, lat) for lon, lat in got]
    rng.shuffle(rows)
    df = pd.DataFrame(rows, columns=["map_class", "lon", "lat"])
    df.insert(0, "id", [f"P{i + 1:04d}" for i in range(len(df))])
    df[["id", "lon", "lat"]].assign(label="").to_csv(os.path.join(a.out_dir, "reference_points_blind.csv"), index=False)
    key = df[["id", "map_class"]].copy()
    key["stratum_weight"] = key["map_class"].map(lambda k: weights[k])
    key["stratum_n"] = key["map_class"].map(df["map_class"].value_counts())
    key.to_csv(os.path.join(a.out_dir, "reference_points_key.csv"), index=False)
    json.dump({"area_km2": dict(zip(NAMES, area.round(1))), "weights": dict(zip(NAMES, weights.round(5)))},
              open(os.path.join(a.out_dir, "strata_weights.json"), "w"), indent=2)
    with open(os.path.join(a.out_dir, "reference_points.kml"), "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
                '<Style id="p"><IconStyle><scale>0.6</scale></IconStyle><LabelStyle><scale>0.7</scale></LabelStyle></Style>')
        for _, r in df.iterrows():
            f.write(f'<Placemark><name>{r.id}</name><styleUrl>#p</styleUrl><Point><coordinates>{r.lon:.6f},{r.lat:.6f},0</coordinates></Point></Placemark>')
        f.write("</Document></kml>")
    print(f"{len(df)} points; strata areas (km2): {dict(zip(NAMES, area.round(0)))}")
    print("fill the 'label' column in reference_points_blind.csv, then run score_reference.py")


if __name__ == "__main__":
    main()
