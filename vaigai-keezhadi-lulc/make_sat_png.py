"""True-colour picture of a small window cut from the 28-band stack (bands 3,2,1 = B4,B3,B2, Jan-Apr median).
Writes a PNG that covers EXACTLY the bbox, ready for grid_compare.py --image.
The brightness stretch is chosen automatically from the window itself (2nd-98th percentile), so it works whatever
scale the stack uses; --lo/--hi override it.

  python make_sat_png.py --stack data\\rasters28\\vaigai_2025.tif --bbox 78.0522 9.8645 78.0978 9.9095 --out win.png
"""
import argparse
import numpy as np
import rasterio
from rasterio.windows import from_bounds
import matplotlib.image as mpimg

ap = argparse.ArgumentParser()
ap.add_argument("--stack", required=True)
ap.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("LON0", "LAT0", "LON1", "LAT1"))
ap.add_argument("--out", required=True)
ap.add_argument("--lo", type=float, help="value mapped to black (default: automatic)")
ap.add_argument("--hi", type=float, help="value mapped to white (default: automatic)")
ap.add_argument("--gamma", type=float, default=1.1)
ap.add_argument("--max_px", type=int, default=2400, help="longest side of the PNG")
a = ap.parse_args()

with rasterio.open(a.stack) as s:
    print(f"stack: {s.width} x {s.height}, {s.count} bands, dtype {s.dtypes[0]}, nodata {s.nodata}")
    print(f"stack bounds: {tuple(round(v, 4) for v in s.bounds)}")
    b = s.bounds
    if not (b.left <= a.bbox[0] < a.bbox[2] <= b.right and b.bottom <= a.bbox[1] < a.bbox[3] <= b.top):
        print("WARNING: the bbox is not fully inside the stack - part of the picture will be empty")
    w = from_bounds(*a.bbox, transform=s.transform).round_offsets().round_lengths()
    big = max(w.width, w.height)
    scale = (big // a.max_px + 1) if big > a.max_px else 1
    shape = (3, max(1, int(w.height // scale)), max(1, int(w.width // scale)))
    img = s.read([3, 2, 1], window=w, out_shape=shape, boundless=True, fill_value=0).astype("float32")
    if s.nodata is not None:
        img[img == s.nodata] = 0

valid = (img > 0).all(0) & np.isfinite(img).all(0)
print(f"window {shape[2]} x {shape[1]} px, valid {valid.mean() * 100:.0f} %")
if valid.sum() == 0:
    raise SystemExit("no valid pixels in this window: check the bbox is inside the stack and in lon/lat order (lon_min lat_min lon_max lat_max)")
for n, c in zip(("red B4", "green B3", "blue B2"), img):
    v = c[valid]
    print(f"  {n}: min {v.min():.0f}  p2 {np.percentile(v, 2):.0f}  median {np.median(v):.0f}  p98 {np.percentile(v, 98):.0f}  max {v.max():.0f}")
vals = img[:, valid]
lo = a.lo if a.lo is not None else float(np.percentile(vals, 2))
hi = a.hi if a.hi is not None else float(np.percentile(vals, 98))
if hi <= lo:
    hi = lo + 1
print(f"stretch: {lo:.0f} -> black, {hi:.0f} -> white")
out = np.clip((img - lo) / (hi - lo), 0, 1) ** (1.0 / a.gamma)
rgb = np.moveaxis(out, 0, -1)
rgb[~valid] = 1.0
mpimg.imsave(a.out, rgb)
print("saved", a.out)
