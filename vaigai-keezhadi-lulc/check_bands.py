"""Sanity-check a stacked raster. Usage: python check_bands.py data/rasters28/vaigai_2024.tif"""
import sys
import numpy as np
import rasterio

NAMES = (
    [f"S2 {b} Jan-Apr" for b in "B2 B3 B4 B5 B6 B7 B8 B8A B11 B12".split()]
    + ["NDVI JanApr", "NDBI JanApr", "NDWI JanApr"]
    + ["NDVI JunSep", "NDBI JunSep", "NDWI JunSep"]
    + ["NDVI OctDec", "NDBI OctDec", "NDWI OctDec"]
    + ["NDVI p5", "NDVI p95", "NDVI amplitude"]
    + ["S1 VV dry", "S1 VH dry", "S1 VV OctDec", "S1 VH OctDec"]
    + ["Elevation m", "Slope degx100"]
)

path = sys.argv[1]
with rasterio.open(path) as src:
    print(f"bands={src.count} size={src.width}x{src.height} dtype={src.dtypes[0]} crs={src.crs}")
    step = 20
    prev = src.read(out_shape=(src.count, src.height // step, src.width // step))
for i in range(prev.shape[0]):
    b = prev[i].astype(np.float64)
    inside = b[prev[0] != 0] if (prev[0] != 0).any() else b.ravel()
    name = NAMES[i] if i < len(NAMES) else f"band {i+1}"
    flag = "  <-- ALL ZERO inside basin?" if inside.size and not inside.any() else ""
    print(f"{i+1:2d} {name:18s} min={inside.min():9.0f} max={inside.max():9.0f} mean={inside.mean():9.1f} zeros={(inside==0).mean()*100:5.1f}%{flag}")
if src.count != 28:
    print("WARNING: expected 28 bands")
