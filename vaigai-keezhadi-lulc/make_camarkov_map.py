"""CA-Markov prediction on exactly the same grid and with the same input preparation as hindcast_suite.py
(3x3 majority-filtered yearly maps), saved as a GeoTIFF so the window tools can compare it with MSCA.

  python make_camarkov_map.py --pred outputs\\suite_2025\\built_only\\lulc_msca_2025.tif --years 2020 2021 2022 2023 2024 ^
      --map_dir outputs --out outputs\\suite_2025\\camarkov_2025.tif
Then add  --camarkov outputs\\suite_2025\\camarkov_2025.tif  to class_window.py / batch_windows.py."""
import argparse
import os

import numpy as np
import rasterio

import camarkov
import project_lulc as P
import validate_prediction as V

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True, help="any MSCA prediction map (defines the grid)")
ap.add_argument("--years", type=int, nargs="+", required=True)
ap.add_argument("--map_dir", default="outputs")
ap.add_argument("--steps", type=int, default=1)
ap.add_argument("--smooth", type=int, default=3)
ap.add_argument("--out", required=True)
a = ap.parse_args()
paths = [P.find_map(y, a.map_dir) for y in a.years]
if None in paths:
    raise SystemExit("map missing for " + str([y for y, p in zip(a.years, paths) if p is None]))
with rasterio.open(a.pred) as s:
    shape, prof, ref = s.shape, s.profile.copy(), s.read(1)
maps = [V.read_on_grid(p, shape, a.smooth) for p in paths]
out = camarkov.predict(maps, steps=a.steps)
out[ref == P.NODATA] = P.NODATA
prof.update(count=1, dtype="uint8", nodata=P.NODATA, compress="lzw")
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with rasterio.open(a.out, "w", **prof) as d:
    d.write(out.astype("uint8"), 1)
print("written", a.out, " built cells:", int((out == P.BUILT).sum()))
