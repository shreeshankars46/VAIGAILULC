"""Pick local-validation windows BEFORE looking at any prediction result: one window per land-cover type, chosen only from the
composition of the previous-year map (so the choice cannot be tuned to how well the model does).

  python pick_archetypes.py --map outputs\\map_2024_s8.tif --win_km 5 ^
      --exclude 78.1300 9.9400 78.1756 9.9850 --exclude 77.4540 9.9879 77.4996 10.0329 --exclude 77.5598 10.0311 77.6054 10.0761
Writes outputs\\windows\\archetype_windows.csv (name, bbox, class shares). Types: Urban core, Peri-urban, Cropland, Forest,
Water/reservoir, Rangeland/scrub, Mixed. A window must be >= 95 % inside the basin and may not overlap another pick or an --exclude."""
import argparse
import csv
import os

import numpy as np
import rasterio

import project_lulc as P
import validate_prediction as V

K = 7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True, help="previous-year class map, e.g. outputs\\map_2024_s8.tif")
    ap.add_argument("--win_km", type=float, default=5.0)
    ap.add_argument("--min_valid", type=float, default=0.95)
    ap.add_argument("--exclude", type=float, nargs=4, action="append", metavar=("LON0", "LAT0", "LON1", "LAT1"), default=[])
    ap.add_argument("--smooth", type=int, default=3)
    ap.add_argument("--out_dir", default=os.path.join("outputs", "windows"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    with rasterio.open(a.map) as s:
        m, tr = s.read(1), s.transform
    m = V.smooth_map(m, a.smooth)
    H, W = m.shape
    lat_c = tr.f + tr.e * H / 2
    mx, my = 111320 * np.cos(np.radians(lat_c)), 110570.0
    wc = int(round(a.win_km * 1000 / (abs(tr.a) * mx)))
    hc = int(round(a.win_km * 1000 / (abs(tr.e) * my)))
    step_c, step_r = max(1, wc // 2), max(1, hc // 2)

    def integral(mask):
        c = np.zeros((H + 1, W + 1), np.float64)
        c[1:, 1:] = mask.astype(np.float64).cumsum(0).cumsum(1)
        return c
    valid = m < K
    I_v = integral(valid)
    I_k = [integral(m == k) for k in range(K)]
    box = lambda I, r, c: I[r + hc, c + wc] - I[r, c + wc] - I[r + hc, c] + I[r, c]
    rows = []
    for r in range(0, H - hc, step_r):
        for c in range(0, W - wc, step_c):
            nv = box(I_v, r, c)
            if nv / (wc * hc) < a.min_valid:
                continue
            sh = np.array([box(I_k[k], r, c) / nv for k in range(K)])
            west, north = tr * (c, r)
            east, south = tr * (c + wc, r + hc)
            ent = -(sh[sh > 0] * np.log(sh[sh > 0])).sum()
            rows.append((west, south, east, north, sh, ent))
    if not rows:
        raise SystemExit("no window is >= --min_valid inside the basin: lower --min_valid or --win_km")

    def overlaps(b1, b2):
        return not (b1[2] <= b2[0] or b2[2] <= b1[0] or b1[3] <= b2[1] or b2[3] <= b1[1])
    taken = [tuple(e) for e in a.exclude]
    scores = [("Urban core", lambda r: r[4][P.BUILT]), ("Peri-urban", lambda r: -abs(r[4][P.BUILT] - 0.25) + 0.001 * r[4][P.BUILT]),
              ("Cropland", lambda r: r[4][3]), ("Forest", lambda r: r[4][1]), ("Water / reservoir", lambda r: r[4][0]),
              ("Rangeland / scrub", lambda r: r[4][6]), ("Mixed", lambda r: r[5])]
    picks = []
    for name, f in scores:
        for r in sorted(rows, key=f, reverse=True):
            b = r[:4]
            if all(not overlaps(b, t) for t in taken):
                picks.append((name, r))
                taken.append(b)
                break
    out = os.path.join(a.out_dir, "archetype_windows.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "lon_min", "lat_min", "lon_max", "lat_max"] + [f"share_{n.replace(' ', '_')}_pct" for n in P.NAMES])
        for name, r in picks:
            w.writerow([name] + [f"{v:.4f}" for v in r[:4]] + [f"{100 * v:.0f}" for v in r[4]])
    print(f"{len(rows)} candidate windows of {a.win_km:g} km; picked {len(picks)} by land-cover type (previous-year map only):\n")
    for name, r in picks:
        print(f"  {name:<20}{r[0]:.4f} {r[1]:.4f} {r[2]:.4f} {r[3]:.4f}   " + " ".join(f"{n[:5]} {100 * v:3.0f}" for n, v in zip(P.NAMES, r[4])))
    print(f"\nwritten {out}\nNext: python class_batch.py --windows {out} ...")


if __name__ == "__main__":
    main()
