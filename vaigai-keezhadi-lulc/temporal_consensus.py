"""Temporal consensus of the yearly LULC maps (removes year-to-year classification flicker before the transition model is trained).

Each year's map is replaced by the per-pixel majority class of a 3-year window:
    middle years   : year-1, year, year+1
    last year      : year-2, year-1, year      (no future map exists)
    first year     : year, year+1, year+2
Ties go to the year's own class, so a real, persistent change is kept and a one-year flip is removed.

Use --upto to build the maps for a hindcast WITHOUT leaking the year you want to predict:
    hindcast of 2025 :  python temporal_consensus.py --upto 2024 --out_dir outputs_tc24
    hindcast of 2024 :  python temporal_consensus.py --upto 2023 --out_dir outputs_tc23
Final forecast (all years up to 2025 once you have it):  python temporal_consensus.py --upto 2025 --out_dir outputs_tc25

Maps are read and written in row strips, so the full-resolution 10 m rasters fit in memory.
Output files keep the names map_<year>_s8.tif, so every other script can use them with --map_dir <out_dir>.
"""
import argparse
import os

import numpy as np
import rasterio
from rasterio.windows import Window

import project_lulc as P

NODATA = P.NODATA


def window_years(y, years):
    s = sorted(years)
    i = s.index(y)
    if 0 < i < len(s) - 1:
        return [s[i - 1], y, s[i + 1]]
    if i == len(s) - 1:
        return s[max(0, i - 2):]
    return s[:3]


def consensus(stack, own):
    """stack: (n, h, w) uint8 maps of the window, own: index of the year being filtered. Majority, ties -> own class."""
    counts = np.zeros((7,) + stack.shape[1:], np.float32)
    for k in range(7):
        counts[k] = (stack == k).sum(0) + 0.5 * (stack[own] == k)
    out = counts.argmax(0).astype(np.uint8)
    out[stack[own] == NODATA] = NODATA
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map_dir", default="outputs")
    ap.add_argument("--first", type=int, default=2020)
    ap.add_argument("--upto", type=int, required=True, help="last year that may be used (never use the year you are predicting)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--strip", type=int, default=1024, help="rows per strip")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    years = list(range(a.first, a.upto + 1))
    paths = {y: P.find_map(y, a.map_dir) for y in years}
    missing = [y for y, p in paths.items() if p is None]
    if missing:
        raise SystemExit(f"No map for {missing} in {a.map_dir}")
    with rasterio.open(paths[years[0]]) as s:
        prof, (H, W) = s.profile.copy(), s.shape
    for y in years:
        with rasterio.open(paths[y]) as s:
            if s.shape != (H, W):
                raise SystemExit(f"{paths[y]} is {s.shape}, the others are {(H, W)}: all maps must share one grid")
    prof.update(count=1, dtype="uint8", nodata=NODATA, compress="lzw", tiled=True, blockxsize=256, blockysize=256)

    srcs = {y: rasterio.open(paths[y]) for y in years}
    dsts = {y: rasterio.open(os.path.join(a.out_dir, f"map_{y}_s8.tif"), "w", **prof) for y in years}
    changed = {y: 0 for y in years}
    tot = {y: 0 for y in years}
    try:
        for r0 in range(0, H, a.strip):
            win = Window(0, r0, W, min(a.strip, H - r0))
            cache = {y: srcs[y].read(1, window=win) for y in years}
            for y in years:
                wy = window_years(y, years)
                out = consensus(np.stack([cache[v] for v in wy]), wy.index(y))
                dsts[y].write(out, 1, window=win)
                ok = cache[y] != NODATA
                changed[y] += int((out[ok] != cache[y][ok]).sum())
                tot[y] += int(ok.sum())
            print(f"  rows {r0}-{r0 + win.height} of {H}", end="\r", flush=True)
    finally:
        for d in list(srcs.values()) + list(dsts.values()):
            d.close()
    print("\nShare of pixels whose class was changed by the temporal consensus:")
    for y in years:
        print(f"  {y}: {100 * changed[y] / max(tot[y], 1):5.1f} %   window {window_years(y, years)}")
    print(f"\nWritten to {a.out_dir}. Use it with --map_dir {a.out_dir}")


if __name__ == "__main__":
    main()
