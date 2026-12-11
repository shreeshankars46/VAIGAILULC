"""2021 train/val CSVs (same as make_year_csv.py with 2021 as the default). Keeps one year's rows; drops val points whose 32x32 window could overlap a
training window (buffer ~350 m). Generalises make_2024_csv.py.

  python make_year_csv.py --year 2023 --train_csv data/samples/train_raw_2023.csv --val_csv data/samples/val_samples.csv
Writes data/samples/train_<year>.csv and val_<year>.csv (columns: year,lon,lat,class_id)."""
import argparse
import pandas as pd
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("--year", type=int, default=2021)
ap.add_argument("--train_csv", default="data/samples/train_raw_2021.csv")
ap.add_argument("--val_csv", default="data/samples/val_raw_2021.csv")
ap.add_argument("--out_dir", default="data/samples")
ap.add_argument("--buffer_deg", type=float, default=0.0032)
a = ap.parse_args()

tr, va = pd.read_csv(a.train_csv), pd.read_csv(a.val_csv)
for n, x in (("train", tr), ("val", va)):
    if "year" not in x.columns:
        raise SystemExit(f"{n} CSV has no 'year' column - export it from Earth Engine with year added")
tr, va = tr[tr["year"] == a.year], va[va["year"] == a.year]
if len(tr) == 0 or len(va) == 0:
    raise SystemExit(f"no rows for year {a.year}: train {len(tr)}, val {len(va)}")
d, _ = cKDTree(tr[["lon", "lat"]].values).query(va[["lon", "lat"]].values)
dropped = int((d < a.buffer_deg).sum())
va = va[d >= a.buffer_deg]
tr.to_csv(f"{a.out_dir}/train_{a.year}.csv", index=False)
va.to_csv(f"{a.out_dir}/val_{a.year}.csv", index=False)
print(f"year {a.year}: dropped {dropped} val points too close to training points")
for n, x in (("train", tr), ("val", va)):
    print(n, len(x), x["class_id"].value_counts().sort_index().to_dict())
