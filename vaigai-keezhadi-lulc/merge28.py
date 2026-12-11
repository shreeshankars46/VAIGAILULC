"""Merge downloaded Earth Engine tiles into one raster.
Original use (28-band stack):  edit TILE_DIR below, then:  python merge28.py
Any other export (e.g. Dynamic World labels):
  python merge28.py <tile_folder> <file_prefix> <output.tif>
  e.g.  python merge28.py D:\\tiles dw_2024_labels data/dw_2024.tif"""
import glob
import os
import sys

import rasterio
from rasterio.merge import merge

TILE_DIR = r"C:\path\to\downloaded\tiles"   # <-- EDIT THIS (only for the default 28-band use)
YEAR = 2024
PREFIX = f"vaigai28_{YEAR}"
OUT = os.path.join("data", "rasters28", f"vaigai_{YEAR}.tif")

if len(sys.argv) == 4:
    TILE_DIR, PREFIX, OUT = sys.argv[1], sys.argv[2], sys.argv[3]

files = sorted(glob.glob(os.path.join(TILE_DIR, "**", f"{PREFIX}*.tif"), recursive=True))
print(len(files), "tiles found")
if not files:
    raise SystemExit("No tiles found - check the folder and prefix")
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
srcs = [rasterio.open(f) for f in files]
merge(srcs, dst_path=OUT, dst_kwds=dict(compress="LZW", tiled=True, blockxsize=256, blockysize=256, BIGTIFF="YES"))
for s in srcs:
    s.close()
print("Wrote", OUT)
