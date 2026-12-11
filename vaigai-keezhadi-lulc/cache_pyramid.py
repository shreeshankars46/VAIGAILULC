"""Cache the 3-scale patches for the SAME samples (same order, same labels) as an existing cache.

For each sample: scale 0 = 32x32 window at full 10 m (the usual patch), scale 1 = 32x32 window from the 2x pyramid (640 m field of view),
scale 2 = 32x32 window from the 4x pyramid (1.28 km).  Stored as int16 (exact, half the size of float32): (N, 3, 28, 32, 32).

  python cache_pyramid.py --csv data\\samples\\train_2025.csv --raster_dir data\\rasters28 --pyr_dir data\\rasters28\\pyramid ^
      --out data\\cache_pyr_2025\\train_patches.npz --check data\\cache_2025\\train_patches.npz
Run once for the train CSV and once for the val CSV (and for every extra year you want to train on; the year column of the CSV picks
vaigai_<year>.tif and <pyr_dir>\\vaigai_<year>_p2.tif / _p4.tif).  --check verifies labels and scale-0 patches equal your old cache.
"""
import argparse
import os

import numpy as np
import rasterio
from tqdm import tqdm

from dataset import PatchDataset
from utils_geo import read_patch

FACTORS = (1, 2, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--raster_dir", required=True)
    ap.add_argument("--pyr_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--patch_size", type=int, default=32)
    ap.add_argument("--check", default=None, help="existing 28-band cache of the same CSV, to verify order/labels/scale 0")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    ds = PatchDataset(a.csv, a.raster_dir, a.patch_size)
    P = a.patch_size
    srcs = {}

    def src(year, f):
        k = (year, f)
        if k not in srcs:
            path = ds.paths[year] if f == 1 else os.path.join(a.pyr_dir, f"vaigai_{year}_p{f}.tif")
            if not os.path.exists(path):
                raise FileNotFoundError(f"{path}  (run make_pyramid.py for year {year})")
            srcs[k] = rasterio.open(path)
        return srcs[k]

    n = len(ds)
    X = None
    for i in tqdm(range(n), desc=os.path.basename(a.out)):
        yr, r, c = int(ds.years[i]), int(ds.rows[i]), int(ds.cols[i])
        for s, f in enumerate(FACTORS):
            p = read_patch(src(yr, f), r // f, c // f, P)
            if X is None:
                X = np.zeros((n, len(FACTORS), *p.shape), dtype=np.int16)
            X[i, s] = np.clip(np.rint(p), -32768, 32767).astype(np.int16)
    y = ds.labels.astype(np.int64)
    if a.check:
        old = np.load(a.check)
        assert len(old["y"]) == n and np.array_equal(old["y"], y), "labels/order differ from the --check cache"
        assert np.allclose(old["X"][:64], X[:64, 0].astype(np.float32)), "scale-0 patches differ from the --check cache"
        print("check passed: same samples, same order, scale 0 identical to", a.check)
    np.savez(a.out, X=X, y=y)
    print(f"saved {a.out}: X {X.shape} int16 ({X.nbytes / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
