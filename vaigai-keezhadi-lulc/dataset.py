"""PatchDataset: reads patches straight from disk with windowed reads."""
import json
import os

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset

from utils_geo import read_patch


class PatchDataset(Dataset):
    def __init__(self, csv_path, raster_dir, patch_size, band_stats=None, augment=False):
        df = pd.read_csv(csv_path)
        missing = {"year", "lon", "lat", "class_id"} - set(df.columns)
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {missing}")

        self.patch_size = patch_size
        self.augment = augment
        self.band_stats = band_stats
        self.paths = {}
        self._srcs = {}

        years, rows, cols, labels = [], [], [], []
        dropped = 0
        for year in sorted(df["year"].unique()):
            year = int(year)
            path = os.path.join(raster_dir, f"vaigai_{year}.tif")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Expected raster not found: {path}")
            self.paths[year] = path
            sub = df[df["year"] == year]
            with rasterio.open(path) as src:
                c, r = ~src.transform * (sub["lon"].values, sub["lat"].values)
                r = np.round(r).astype(int)
                c = np.round(c).astype(int)
                inside = (r >= 0) & (r < src.height) & (c >= 0) & (c < src.width)
            dropped += int((~inside).sum())
            years += [year] * int(inside.sum())
            rows += r[inside].tolist()
            cols += c[inside].tolist()
            labels += sub["class_id"].values[inside].astype(int).tolist()

        self.years = np.array(years)
        self.rows = np.array(rows)
        self.cols = np.array(cols)
        self.labels = np.array(labels)
        print(f"{os.path.basename(csv_path)}: {len(self.labels)} samples ({dropped} outside raster dropped)")

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_srcs"] = {}
        return state

    def _src(self, year):
        if year not in self._srcs:
            self._srcs[year] = rasterio.open(self.paths[year])
        return self._srcs[year]

    def compute_band_stats(self, max_samples=3000, save_path=None):
        rng = np.random.default_rng(0)
        idx = rng.choice(len(self), size=min(max_samples, len(self)), replace=False)
        sums = sq = None
        n = 0
        for i in idx:
            p = read_patch(self._src(int(self.years[i])), self.rows[i], self.cols[i], self.patch_size)
            flat = p.reshape(p.shape[0], -1).astype(np.float64)
            if sums is None:
                sums = np.zeros(flat.shape[0])
                sq = np.zeros(flat.shape[0])
            sums += flat.sum(axis=1)
            sq += (flat ** 2).sum(axis=1)
            n += flat.shape[1]
        mean = sums / n
        std = np.sqrt(np.clip(sq / n - mean ** 2, 1e-8, None))
        self.band_stats = {"mean": mean.tolist(), "std": std.tolist()}
        if save_path:
            with open(save_path, "w") as f:
                json.dump(self.band_stats, f)
        return self.band_stats

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        patch = read_patch(self._src(int(self.years[i])), self.rows[i], self.cols[i], self.patch_size)
        if self.band_stats is not None:
            mean = np.array(self.band_stats["mean"], dtype=np.float32).reshape(-1, 1, 1)
            std = np.array(self.band_stats["std"], dtype=np.float32).reshape(-1, 1, 1)
            patch = (patch - mean) / std
        if self.augment:
            if np.random.rand() < 0.5:
                patch = patch[:, :, ::-1]
            if np.random.rand() < 0.5:
                patch = patch[:, ::-1, :]
            patch = np.rot90(patch, np.random.randint(0, 4), axes=(1, 2))
        return torch.from_numpy(np.ascontiguousarray(patch, dtype=np.float32)), int(self.labels[i])
