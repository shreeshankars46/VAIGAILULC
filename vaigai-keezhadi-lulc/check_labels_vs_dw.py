"""Cross-tab: class_id in a samples CSV vs the Dynamic World raster value at the same point.
Usage: python check_labels_vs_dw.py --csv data/samples/val_2024.csv --dw data/dw_2024.tif
Rows = label in CSV, columns = DW class at the point. A clean file is almost purely diagonal."""
import argparse
import numpy as np
import pandas as pd
import rasterio

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--dw", required=True)
a = ap.parse_args()
df = pd.read_csv(a.csv)
with rasterio.open(a.dw) as s:
    vals = np.array([v[0] for v in s.sample(zip(df.lon, df.lat))])
names = ["Water", "Trees", "Flooded", "Crops", "Built", "Bare", "Range"]
tab = np.zeros((7, 8), int)
for lab, v in zip(df.class_id, vals):
    tab[int(lab), min(int(v), 7)] += 1
print("columns 0-6 = DW class at point, column 7 = outside/nodata")
print(pd.DataFrame(tab, index=names, columns=names + ["out"]))
d = np.trace(tab[:, :7]) / max(1, tab.sum())
print(f"agreement {d*100:.1f}%")
print("per-class agreement:", {n: float(round(100 * tab[i, i] / max(1, tab[i].sum()), 1)) for i, n in enumerate(names)})
