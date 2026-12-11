"""Context pyramid for MSCA-F: block-averaged copies of a 28-band stack at 2x and 4x coarser resolution.

A 32 x 32 window cut from the 2x copy covers 64 x 64 original pixels (640 m); from the 4x copy, 128 x 128 pixels (1.28 km).
So every scale has the same token grid but a wider field of view: the coarse scales add NEW context, not a blurred copy of the same pixels.

  python make_pyramid.py --stack data\\rasters28\\vaigai_2025.tif --out_dir data\\rasters28\\pyramid
  (repeat for every year you train on)  ->  <out_dir>\\vaigai_2025_p2.tif, vaigai_2025_p4.tif   (~1/4 and 1/16 of the size)
"""
import argparse
import os

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window


def build(stack, out_dir, f, rows_per_chunk=256):
    base = os.path.splitext(os.path.basename(stack))[0]
    out = os.path.join(out_dir, f"{base}_p{f}.tif")
    if os.path.exists(out):
        print("exists, skipped:", out)
        return out
    with rasterio.open(stack) as s:
        H2, W2 = s.height // f, s.width // f
        prof = s.profile.copy()
        prof.update(height=H2, width=W2, transform=s.transform * Affine.scale(f, f), dtype="int16", compress="lzw",
                    tiled=True, blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
        prof.pop("nodata", None)
        step = max(1, rows_per_chunk // f)                       # coarse rows per chunk
        with rasterio.open(out, "w", **prof) as d:
            for r0 in range(0, H2, step):
                h = min(step, H2 - r0)
                a = s.read(window=Window(0, r0 * f, W2 * f, h * f)).astype(np.float32)
                m = a.reshape(a.shape[0], h, f, W2, f).mean(axis=(2, 4))
                d.write(np.rint(m).astype(np.int16), window=Window(0, r0, W2, h))
    print(f"wrote {out}  ({H2} x {W2})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--factors", type=int, nargs="+", default=[2, 4])
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    for f in a.factors:
        build(a.stack, a.out_dir, f)


if __name__ == "__main__":
    main()
