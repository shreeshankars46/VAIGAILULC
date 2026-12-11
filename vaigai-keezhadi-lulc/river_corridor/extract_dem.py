"""Pulls the elevation band (27) out of the 28-band stack into a small GeoTIFF so it can be shared/staged.
  python extract_dem.py --stack data\\rasters28\\vaigai_2025.tif --band 27 --out data\\vaigai_dem.tif
Reads block by block, so the 5 GB file is not loaded in memory.  Needs rasterio (already used by the other scripts)."""
import argparse, rasterio, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--stack", required=True); ap.add_argument("--band", type=int, default=27); ap.add_argument("--out", required=True)
A = ap.parse_args()
with rasterio.open(A.stack) as s:
    p = s.profile.copy(); p.update(count=1, dtype="float32", compress="deflate", tiled=True, blockxsize=256, blockysize=256, predictor=3, nodata=np.nan, BIGTIFF="IF_SAFER")
    with rasterio.open(A.out, "w", **p) as o:
        for _, w in s.block_windows(1):
            o.write(s.read(A.band, window=w).astype("float32"), 1, window=w)
print("wrote", A.out)
