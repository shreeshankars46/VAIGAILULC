"""RF + SVM maps on EXACTLY the same grid/centre pixels as predict_msca.py (same --stride).
Trains on the centre pixel of the cached training patches (same points as MSCA), predicts the
centre pixel of every stride block. Usage:
  python predict_baselines.py --train_cache data/cache28_raw/train_patches.npz --raster data/rasters28/vaigai_2024.tif --out_prefix outputs/base28_2024_s16 --stride 16
Writes <prefix>_rf.tif and <prefix>_svm.tif (uint8, 255 = outside basin)."""
import argparse
import numpy as np
import rasterio
from rasterio.windows import Window
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_cache", required=True)
    ap.add_argument("--raster", required=True)
    ap.add_argument("--out_prefix", required=True)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--bands", type=int, nargs="+", default=None)
    a = ap.parse_args()

    tr = np.load(a.train_cache)
    X, y = tr["X"], tr["y"]
    sel = [b - 1 for b in a.bands] if a.bands else list(range(X.shape[1]))
    c = X.shape[-1] // 2
    F = X[:, sel, c, c].astype(np.float64)
    print(f"training on {len(y)} points, {len(sel)} bands")
    rf = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=0).fit(F, y)
    sc = StandardScaler().fit(F)
    svm = SVC(kernel="rbf", C=10, gamma="scale").fit(sc.transform(F), y)

    with rasterio.open(a.raster) as src:
        H, W, stride = src.height, src.width, a.stride
        n_rows, n_cols = -(-H // stride), -(-W // stride)
        cols = np.minimum(np.arange(n_cols) * stride + stride // 2, W - 1)
        profile = src.profile.copy()
        profile.update(count=1, dtype="uint8", nodata=255, compress="lzw",
                       tiled=True, blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
        counts = {"rf": np.zeros(config.N_CLASSES, np.int64), "svm": np.zeros(config.N_CLASSES, np.int64)}
        with rasterio.open(a.out_prefix + "_rf.tif", "w", **profile) as d_rf, \
             rasterio.open(a.out_prefix + "_svm.tif", "w", **profile) as d_svm:
            for i in tqdm(range(n_rows), desc="Rows"):
                r0, r1 = i * stride, min(H, (i + 1) * stride)
                rc = min(i * stride + stride // 2, H - 1)
                row = src.read(window=Window(0, rc, W, 1))[:, 0, :].astype(np.float64)   # (C, W)
                feat = row[:, cols][sel].T                                                # (n_cols, bands)
                valid = np.nonzero((row[:, cols] != 0).any(0))[0]
                out_rf = np.full(n_cols, 255, np.uint8)
                out_svm = np.full(n_cols, 255, np.uint8)
                if len(valid):
                    f = np.nan_to_num(feat[valid])
                    out_rf[valid] = rf.predict(f).astype(np.uint8)
                    out_svm[valid] = svm.predict(sc.transform(f)).astype(np.uint8)
                for name, out, dst in (("rf", out_rf, d_rf), ("svm", out_svm, d_svm)):
                    counts[name] += np.bincount(out[out != 255], minlength=config.N_CLASSES)
                    block = np.repeat(out, stride)[:W]
                    dst.write(np.tile(block, (r1 - r0, 1)), 1, window=Window(0, r0, W, r1 - r0))
    for name in ("rf", "svm"):
        tot = counts[name].sum()
        print(f"\n{name.upper()} class shares of mapped area:")
        for k, n in enumerate(config.CLASS_NAMES):
            print(f"  {n:20s}{counts[name][k] / tot * 100:6.1f}%")


if __name__ == "__main__":
    main()
