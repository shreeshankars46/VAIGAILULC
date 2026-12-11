"""CA-Markov baseline (the standard comparison model in LULC prediction papers).

  Markov chain : class-transition probabilities are estimated from the observed yearly maps (mean of the annual matrices) and give
                 how much area every class has at the target year (quantity).
  Cellular automaton : where the change goes (location). The suitability of a cell for class k is the share of class-k cells in its
                 5x5 neighbourhood (the usual CA-Markov contiguity filter); the most suitable cells of the classes that lose area are
                 converted to the class that gains it, until the Markov quantities are met.
It has no driver layers (river distance, slope, ...), so it is the textbook CA-Markov, not PLUS/FLUS.

Standalone forecast from the observed maps (also usable for 2035):
  python camarkov.py --years 2020 2021 2022 2023 2024 --steps 11 --out outputs\\camarkov_2035.tif
"""
import argparse
import os

import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy import ndimage as ndi

import project_lulc as P

K, NODATA = 7, P.NODATA


def transition_matrix(maps):
    """Mean annual transition matrix (rows = from, columns = to) from consecutive maps."""
    mats = []
    for a, b in zip(maps[:-1], maps[1:]):
        ok = (a < K) & (b < K)
        cm = np.bincount(a[ok].astype(int) * K + b[ok].astype(int), minlength=K * K).reshape(K, K).astype(np.float64)
        rs = cm.sum(1, keepdims=True)
        mats.append(np.where(rs > 0, cm / np.maximum(rs, 1), np.eye(K)))
    return np.mean(mats, axis=0)


def predict(maps, steps=1, size=5, seed=0):
    """maps: observed maps in time order (same grid). Returns the CA-Markov map `steps` years after the last one."""
    rng = np.random.default_rng(seed)
    cur = maps[-1].copy()
    Pm = np.linalg.matrix_power(transition_matrix(maps), steps)
    valid = cur < K
    counts = np.bincount(cur[valid], minlength=K).astype(np.float64)
    target = counts @ Pm
    delta = np.rint(target - counts).astype(np.int64)
    gain, loss = np.clip(delta, 0, None), np.clip(-delta, 0, None)
    flat = cur.ravel()
    free = valid.ravel().copy()                                   # cells not changed yet
    for g in np.argsort(-gain):
        need = int(gain[g])
        if need <= 0 or loss.sum() == 0:
            continue
        need = min(need, int(loss.sum()))
        suit = (ndi.uniform_filter((cur == g).astype(np.float32), size=size, mode="nearest")
                + 1e-4 * rng.random(cur.shape, dtype=np.float32)).ravel()
        share = loss / loss.sum()
        for l in np.argsort(-loss):
            take = min(int(round(need * share[l])), int(loss[l]))
            if take <= 0:
                continue
            idx = np.flatnonzero(free & (flat == l))
            if idx.size == 0:
                continue
            take = min(take, idx.size)
            pick = idx[np.argpartition(-suit[idx], take - 1)[:take]] if take < idx.size else idx
            flat[pick] = g
            free[pick] = False
            loss[l] -= take
    out = flat.reshape(cur.shape)
    out[~valid] = NODATA
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", required=True)
    ap.add_argument("--map_dir", default="outputs")
    ap.add_argument("--steps", type=int, default=1, help="years ahead of the last map")
    ap.add_argument("--factor", type=int, default=8, help="coarsen the 10 m maps by this factor (majority)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    paths = [P.find_map(y, a.map_dir) for y in a.years]
    if None in paths:
        raise SystemExit("map missing for " + str([y for y, p in zip(a.years, paths) if p is None]))
    with rasterio.open(paths[-1]) as s:
        H, W = -(-s.height // a.factor), -(-s.width // a.factor)
        prof, tr = s.profile.copy(), s.transform * s.transform.scale(a.factor, a.factor)
    maps = []
    for p in paths:
        with rasterio.open(p) as s:
            maps.append(s.read(1, out_shape=(H, W), resampling=Resampling.mode))
    out = predict(maps, a.steps)
    prof.update(height=H, width=W, transform=tr, count=1, dtype="uint8", nodata=NODATA, compress="lzw")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with rasterio.open(a.out, "w", **prof) as d:
        d.write(out, 1)
    print("written", a.out, "  built area cells:", int((out == P.BUILT).sum()))


if __name__ == "__main__":
    main()
