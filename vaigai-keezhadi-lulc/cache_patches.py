"""
One-time step: read every sample patch from the rasters and save to .npz,
so training never touches the big GeoTIFFs again.

Usage:
  python cache_patches.py
"""
import argparse
import os

import numpy as np
from tqdm import tqdm

from dataset import PatchDataset


def build(csv_path, raster_dir, patch_size, out_path):
    ds = PatchDataset(csv_path, raster_dir, patch_size, band_stats=None, augment=False)
    first, _ = ds[0]
    X = np.zeros((len(ds), *first.shape), dtype=np.float32)
    y = np.zeros(len(ds), dtype=np.int64)
    for i in tqdm(range(len(ds)), desc=os.path.basename(out_path)):
        x, label = ds[i]
        X[i] = x.numpy()
        y[i] = label
    np.savez(out_path, X=X, y=y)
    print(f"saved {out_path}: X {X.shape}, {X.nbytes / 1e9:.2f} GB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_csv", default="data/samples/train_samples.csv")
    p.add_argument("--val_csv", default="data/samples/val_samples.csv")
    p.add_argument("--raster_dir", default="data/rasters")
    p.add_argument("--patch_size", type=int, default=32)
    p.add_argument("--out_dir", default="data/cache")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    build(a.train_csv, a.raster_dir, a.patch_size, os.path.join(a.out_dir, "train_patches.npz"))
    build(a.val_csv, a.raster_dir, a.patch_size, os.path.join(a.out_dir, "val_patches.npz"))


if __name__ == "__main__":
    main()
