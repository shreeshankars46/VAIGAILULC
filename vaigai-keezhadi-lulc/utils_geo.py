"""Windowed raster helpers: never load a whole raster into RAM."""
import numpy as np
from rasterio.windows import Window


def read_patch(src, row, col, patch_size):
    half = patch_size // 2
    r0, c0 = row - half, col - half
    r1, c1 = r0 + patch_size, c0 + patch_size
    rr0, rr1 = max(0, r0), min(src.height, r1)
    cc0, cc1 = max(0, c0), min(src.width, c1)
    patch = src.read(window=Window(cc0, rr0, cc1 - cc0, rr1 - rr0)).astype(np.float32)
    pad = ((0, 0), (rr0 - r0, r1 - rr1), (cc0 - c0, c1 - cc1))
    if any(p for pair in pad for p in pair):
        patch = np.pad(patch, pad, mode="edge")
    return np.nan_to_num(patch)


def read_rows_padded(src, r0, n_rows):
    rr0, rr1 = max(0, r0), min(src.height, r0 + n_rows)
    strip = src.read(window=Window(0, rr0, src.width, rr1 - rr0)).astype(np.float32)
    pad = ((0, 0), (rr0 - r0, r0 + n_rows - rr1), (0, 0))
    if any(p for pair in pad for p in pair):
        strip = np.pad(strip, pad, mode="edge")
    return np.nan_to_num(strip)
