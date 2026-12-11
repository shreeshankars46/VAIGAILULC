"""Per-band sanity statistics of a patch cache (train_patches.npz), so two years can be compared.
Usage: python check_cache_bands.py data/cache_2024/train_patches.npz [data/cache_2022/train_patches.npz ...]
Prints, per band, mean / std / % exact zeros / % NaN, using the centre pixel of up to 1500 patches.
Look for: bands that are all zero or constant, NaNs, and bands whose mean differs wildly between years."""
import sys
import numpy as np

NAMES = (["S2 Jan-Apr " + b for b in ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")]
         + [f"{i} {p}" for p in ("Jan-Apr", "Jun-Sep", "Oct-Dec") for i in ("NDVI", "NDBI", "NDWI")]
         + ["NDVI p5", "NDVI p95", "NDVI amp", "S1 VV JanApr", "S1 VH JanApr", "S1 VV OctDec", "S1 VH OctDec",
            "elevation", "slope"])
res = {}
for p in sys.argv[1:]:
    z = np.load(p)
    X = z["X"] if "X" in z.files else z[z.files[0]]
    idx = np.linspace(0, len(X) - 1, min(1500, len(X))).astype(int)
    c = X[idx][:, :, X.shape[2] // 2, X.shape[3] // 2].astype("float64")
    res[p] = (np.nanmean(c, 0), np.nanstd(c, 0), (c == 0).mean(0) * 100, np.isnan(c).mean(0) * 100)
    print(p, X.shape)
keys = list(res)
hdr = "band".ljust(16) + "".join(f"| mean  std  %0  %nan  [{i}] " for i in range(len(keys)))
print(hdr)
for b in range(len(NAMES)):
    row = NAMES[b].ljust(16)
    for k in keys:
        m, s, z0, nn = res[k]
        row += f"| {m[b]:7.3f} {s[b]:6.3f} {z0[b]:4.0f} {nn[b]:4.0f}      "
    print(row)
