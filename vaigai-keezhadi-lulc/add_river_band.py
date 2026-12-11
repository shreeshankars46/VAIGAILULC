"""Distance-to-river layer for the ablation: builds a distance raster (km) on the 28-band stack grid from the river lines, and
appends it as band 29 to the cached train/val patches, so 'with / without river distance' can be tested on the SAME samples.

The 28-band stacks are left untouched (they never contained river distance).  Cached patches keep their order, so row i of the new
cache is the same sample as row i of the old one.

  python add_river_band.py --river data\\vaigai_river.geojson --template data\\rasters28\\vaigai_2025.tif ^
      --dist_tif data\\rasters28\\river_dist_km.tif ^
      --train_csv data\\samples\\train_2025.csv --val_csv data\\samples\\val_2025.csv --raster_dir data\\rasters28 ^
      --train_cache data\\cache_2025\\train_patches.npz --val_cache data\\cache_2025\\val_patches.npz ^
      --out_dir data\\cache_2025_river
Writes <out_dir>\\train_patches.npz / val_patches.npz (29 bands; band 29 = km to the nearest river line).
Use them with:  python ablation_classifier.py --train_cache data\\cache_2025_river\\train_patches.npz ...   (RIVER variants then run).
--factor 2 computes the distance on a 2x coarser grid (less RAM); the layer is smooth, so the error is below one coarse pixel.
"""
import argparse
import os
import sys

import numpy as np
import rasterio
from rasterio import features
from rasterio.transform import Affine
from scipy import ndimage as ndi

import project_lulc as P
from dataset import PatchDataset
from utils_geo import read_patch


def build_distance(template, river, out_tif, factor):
    with rasterio.open(template) as s:
        H, W, tr, crs = s.height, s.width, s.transform, s.crs
        dx, dy = P.pixel_km(s)
        prof = s.profile.copy()
    geoms = P.load_geoms(river, crs)
    h, w = -(-H // factor), -(-W // factor)
    tr_c = tr * Affine.scale(factor, factor)
    rm = features.rasterize([(g, 1) for g in geoms], out_shape=(h, w), transform=tr_c, all_touched=True,
                            fill=0, dtype="uint8").astype(bool)
    if not rm.any():
        sys.exit("The river layer does not fall on the raster (it must be EPSG:4326 / the raster CRS).")
    d = ndi.distance_transform_edt(~rm, sampling=(dy * factor, dx * factor)).astype(np.float32)
    if factor > 1:
        d = np.repeat(np.repeat(d, factor, 0), factor, 1)[:H, :W]
    prof.update(count=1, dtype="float32", nodata=None, compress="lzw", tiled=True, blockxsize=256, blockysize=256,
                BIGTIFF="IF_SAFER")
    with rasterio.open(out_tif, "w", **prof) as dst:
        dst.write(d, 1)
    print(f"river: {len(geoms)} features, {int(rm.sum())} river cells; distance km: median {np.median(d):.1f}, max {d.max():.1f} -> {out_tif}")


def extend_cache(csv_path, raster_dir, cache, dist_tif, out):
    ds = PatchDataset(csv_path, raster_dir, 32)
    old = np.load(cache)
    X, y = old["X"], old["y"]
    if len(ds) != len(X) or not np.array_equal(ds.labels, y):
        sys.exit(f"{csv_path} does not match {cache} ({len(ds)} vs {len(X)} samples, or labels differ) - "
                 "use the CSV/raster dir the cache was built from.")
    with rasterio.open(dist_tif) as d:
        for yr in np.unique(ds.years):
            with rasterio.open(os.path.join(raster_dir, f"vaigai_{int(yr)}.tif")) as s:
                if (s.height, s.width) != (d.height, d.width) or s.transform != d.transform:
                    sys.exit(f"vaigai_{yr}.tif is not on the same grid as {dist_tif}")
        R = np.stack([read_patch(d, int(r), int(c), X.shape[-1])[0] for r, c in zip(ds.rows, ds.cols)])
    np.savez(out, X=np.concatenate([X, R[:, None]], 1).astype(np.float32), y=y)
    print(f"saved {out}: X {X.shape[0]} x {X.shape[1] + 1} bands; river distance in patches: "
          f"mean {R.mean():.2f} km, 5-95% {np.percentile(R, 5):.2f}-{np.percentile(R, 95):.2f} km")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--river", required=True)
    ap.add_argument("--template", required=True, help="any 28-band stack of the study area (defines the grid)")
    ap.add_argument("--dist_tif", default=os.path.join("data", "rasters28", "river_dist_km.tif"))
    ap.add_argument("--factor", type=int, default=1)
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--val_csv", required=True)
    ap.add_argument("--raster_dir", required=True)
    ap.add_argument("--train_cache", required=True)
    ap.add_argument("--val_cache", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    if not os.path.exists(a.dist_tif):
        build_distance(a.template, a.river, a.dist_tif, a.factor)
    extend_cache(a.train_csv, a.raster_dir, a.train_cache, a.dist_tif, os.path.join(a.out_dir, "train_patches.npz"))
    extend_cache(a.val_csv, a.raster_dir, a.val_cache, a.dist_tif, os.path.join(a.out_dir, "val_patches.npz"))


if __name__ == "__main__":
    main()
