"""Share of each candidate window that lies inside the basin (non-zero pixels of the 28-band stack).
  python check_windows.py --stack data\\rasters28\\vaigai_2025.tif
Add your own windows with --bbox LON0 LAT0 LON1 LAT1 (repeatable)."""
import argparse
import numpy as np
import rasterio
from rasterio.windows import from_bounds

CAND = {
    "Thiruparankundram (your screenshot)": (78.0522, 9.8645, 78.0978, 9.9095),
    "Madurai core + Vaigai": (78.0970, 9.9027, 78.1426, 9.9477),
    "Madurai north-west (Sellur-Vaigai)": (78.0700, 9.9300, 78.1156, 9.9750),
    "Madurai north-east": (78.1300, 9.9400, 78.1756, 9.9850),
    "Theni-Allinagaram": (77.4540, 9.9879, 77.4996, 10.0329),
    "Vaigai Dam": (77.5598, 10.0311, 77.6054, 10.0761),
    "Ramanathapuram": (78.8072, 9.3491, 78.8528, 9.3941),
}
ap = argparse.ArgumentParser()
ap.add_argument("--stack", required=True)
ap.add_argument("--bbox", type=float, nargs=4, action="append", metavar=("LON0", "LAT0", "LON1", "LAT1"))
a = ap.parse_args()
cand = dict(CAND)
for i, b in enumerate(a.bbox or [], 1):
    cand[f"your window {i}"] = tuple(b)
with rasterio.open(a.stack) as s:
    for name, b in cand.items():
        w = from_bounds(*b, transform=s.transform).round_offsets().round_lengths()
        k = max(1, int(max(w.width, w.height) // 200))
        x = s.read(3, window=w, out_shape=(max(1, int(w.height // k)), max(1, int(w.width // k))), boundless=True, fill_value=0)
        print(f"{100 * (x > 0).mean():5.0f} % inside the basin   {name:<40} {b[0]:.4f} {b[1]:.4f} {b[2]:.4f} {b[3]:.4f}")
